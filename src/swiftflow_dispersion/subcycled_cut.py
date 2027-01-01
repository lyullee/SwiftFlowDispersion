"""Conservative time stepping on a two-level cut mesh with scheduled winds."""

from dataclasses import dataclass
from functools import partial

import numpy as np
from scipy import sparse

from .cut_plume import _cut_time_bounds, _vertical_exchange
from .cut_transport import _cut_face_rates, _diffusion_conductance
from .plume import (
    CP_H2, GRAVITY, MINIMUM_FEEDBACK_KG_M3, PlumeResult, VerticalImpulse,
    _mixture_momentum_step, source_cold_enthalpy,
)
from .refined_cut import RefinedCutNetwork
from .source_geometry import VaporSourceBox


@dataclass(frozen=True)
class SubcycledPlume:
    plume: PlumeResult
    coarse_steps: int
    fine_steps: int
    max_coarse_step_s: float
    max_fine_step_s: float
    fine_budget_residual: np.ndarray
    fine_interface_transfer: np.ndarray
    monitored_hydrogen_kg: np.ndarray
    monitored_frames_kg: np.ndarray


def _carrier_operator(size, ends, forward, reverse, loss, compile_flux, parallel=False):
    left, right = ends.T
    outward = (np.bincount(left, weights=forward, minlength=size)
               + np.bincount(right, weights=reverse, minlength=size) + loss)
    matrix = sparse.csr_matrix((np.r_[forward, reverse], (np.r_[left, right], np.r_[right, left])),
                               shape=(size, size))
    matrix.eliminate_zeros()
    if parallel:
        from .fast_flux import gather_cut_exchange_parallel

        influx = matrix.T.tocsr()
        # The retained mass is the receiver's contribution at its donor index.
        influx.setdiag(1.)
        # Inserting a diagonal can leave the sparse matrix sort flag cached.
        influx.has_sorted_indices = False
        influx.sort_indices()
        exits = np.flatnonzero(loss)
        del matrix

        def advance(state, dt, target):
            return gather_cut_exchange_parallel(state, dt, outward, loss, influx.indices, influx.indptr,
                                                influx.data, exits, target)
    elif compile_flux:
        from .fast_flux import advance_cut_exchange_into

        def advance(state, dt, target):
            return advance_cut_exchange_into(state, dt, outward, loss, matrix.indices, matrix.indptr,
                                             matrix.data, target)
    else:
        influx = matrix.T.tocsr()

        def advance(state, dt, target):
            target[:] = (1. - dt * outward[:, None]) * state + dt * (influx @ state)
            return dt * (loss @ state)
    return advance


def _face_adjacency(nodes, size):
    order = np.argsort(nodes, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(nodes, minlength=size))]
    return order, offsets


class _VerticalWorkspace:
    """Scratch for one cut level, shared by all its vertical substeps."""

    def __init__(self, faces, nodes, channels, *, audit):
        self.moving = np.empty(faces, dtype=np.int64)
        self.forward = np.empty(faces)
        self.reverse = np.empty(faces)
        self.touched = np.empty(nodes, dtype=np.int64)
        self.seen = np.zeros(nodes, dtype=bool)
        self.outgoing_rate = np.zeros(nodes)
        self.incoming_rate = np.zeros(nodes)
        self.incoming = np.empty((nodes, channels))
        self.outgoing = np.empty((nodes, channels))
        self.transfer = np.empty((faces, channels)) if audit else None


class _ParallelVerticalWorkspace(_VerticalWorkspace):
    def __init__(self, left, right, nodes):
        super().__init__(len(left), nodes, 3, audit=True)
        self.positions = np.full(len(left), -1, dtype=np.int64)
        self.face_slots = np.arange(len(left))
        self.adjacency = (*_face_adjacency(right, nodes), *_face_adjacency(left, nodes))


def _compiled_vertical_exchange(state, slip, left, right, area, volume, dt, budget=None, left_weight=None,
                                *, workspace=None):
    from .fast_flux import apply_cut_vertical_step_into, apply_cut_vertical_step_parallel, cut_vertical_faces_into

    if workspace is None:
        workspace = _VerticalWorkspace(len(left), *state.shape, audit=budget is not None)
    count, node_count, peak = cut_vertical_faces_into(
        slip, left, right, area, volume, left_weight, workspace.moving, workspace.forward, workspace.reverse,
        workspace.touched, workspace.seen, workspace.outgoing_rate, workspace.incoming_rate,
    )
    if not count:
        return
    nsteps = max(1, int(np.ceil(dt * peak / .8)))
    step = dt / nsteps
    moving = workspace.moving[:count]
    forward, reverse = workspace.forward[:count], workspace.reverse[:count]
    touched = workspace.touched[:node_count]
    if isinstance(workspace, _ParallelVerticalWorkspace):
        transfer = workspace.transfer[:count]
        workspace.positions[moving] = workspace.face_slots[:count]
        try:
            for _ in range(nsteps):
                apply_cut_vertical_step_parallel(state, left, right, moving, forward, reverse, touched, step,
                                                 transfer, workspace.positions, *workspace.adjacency)
                if budget is not None:
                    budget.vertical_sparse(moving, transfer)
        finally:
            workspace.positions[moving] = -1
    else:
        transfer = workspace.transfer[:count] if budget is not None else None
        for _ in range(nsteps):
            apply_cut_vertical_step_into(state, left, right, moving, forward, reverse, touched, step,
                                         workspace.incoming, workspace.outgoing, transfer)
            if budget is not None:
                budget.vertical_sparse(moving, transfer)


def _numpy_bridge_transfer(state, left, right, positive, negative, step, transfer):
    transfer[:] = step * (positive * state[left] - negative * state[right])


def _numpy_apply_bridge_transfer(state, left, right, transfer):
    np.add.at(state, left, -transfer)
    np.add.at(state, right, transfer)


def _compiled_mixture_momentum_step(stored, occupied, density, valid, ambient_density, volume, length_m, dt, limit):
    from .fast_flux import cut_momentum_cells

    slip, inertia, acceleration, damping, capped = cut_momentum_cells(
        stored, occupied, density, valid, ambient_density, volume, length_m, dt, limit, GRAVITY,
    )
    return (slip, dt * float(np.dot(inertia, acceleration)), float(np.dot(inertia, damping)),
            float(np.dot(inertia, capped)))


def _numpy_integrate(integral, before, after, dt):
    integral += .5 * dt * (before[:, :2] + after[:, :2])


def _step_limit(outward, maximum):
    peak = outward.max(initial=0.)
    return min(maximum, .8 / peak) if peak else maximum


def run_subcycled_cut_plume(flow, sources, *, diagnose, ambient_density_kg_m3, ambient_temperature_k,
                            coupling, duration_s, output_interval_s, max_step_s,
                            diffusivity_xyz_m2_s=(0., 0., 0.), monitored_fine_links=(),
                            compile_flux=False, parallel_flux=False, carrier_schedule=(), frame_observer=None):
    """Apply one coarse update and multiple fine updates per synchronization.

    This first-order split uses the same upwind, diffusion, thermodynamics,
    mixture-inertia and implicit drag as the shared-clock cut solver. The
    coarse interior advances before the fine substeps. Only the coarse
    cells adjacent to the interface participate in those substeps. Each
    carrier and buoyant interface transfer changes both sides by the same
    amount with opposite signs. Coarse CFL includes interface outflow.
    Schedule entries (start seconds, CutFlow) replace the carrier on the same
    network. Both levels synchronize at every such boundary. The optional
    observer receives the complete extensive state at each output time.
    Compiled parallel flux owns disjoint receiving cells and preserves the
    serial donor and face order within each cell.
    """
    parallel = False
    if type(parallel_flux) is not bool or (parallel_flux and not compile_flux):
        raise ValueError("parallel_flux requires compile_flux and must be Boolean")
    if parallel_flux:
        from numba import get_num_threads

        parallel = get_num_threads() > 1
    net = flow.network
    if not isinstance(net, RefinedCutNetwork):
        raise ValueError("Local time stepping requires a two-level cut network")
    settings = (duration_s, output_interval_s, max_step_s, ambient_density_kg_m3, ambient_temperature_k)
    if not np.isfinite(settings).all() or min(settings) <= 0.:
        raise ValueError("Local time stepping requires positive finite time and ambient settings")
    if coupling.buoyancy_model != "mixture_inertia" or coupling.momentum_decay_s:
        raise ValueError("Local time stepping requires vertical mixture inertia without horizontal slip")
    if not sources:
        raise ValueError("Local time stepping requires a source history")
    edges = sources[0][1].edges_s
    if edges[-1] > duration_s or any(history.edges_s != edges for _, history, _ in sources):
        raise ValueError("Sources must share a clock within the run")

    carrier_schedule = tuple(carrier_schedule)
    weather_times = tuple(time for time, _ in carrier_schedule)
    if (not np.isfinite(weather_times).all() or
            any(not 0. <= time < duration_s or candidate.network is not net
                for time, candidate in carrier_schedule)
            or np.any(np.diff(weather_times) <= 0.)):
        raise ValueError("Carrier schedule requires increasing times on the same network")
    carriers = (flow,) + tuple(candidate for _, candidate in carrier_schedule)

    n = len(net.parent)
    nf0 = net.fine_offset
    cut = net.interface_start
    volume = net.volume_m3
    left, right = net.link_ends.T
    fine_internal = (left[:cut] >= nf0)
    coarse_internal = ~fine_internal
    internal = net.link_ends[:cut]
    conductance = _diffusion_conductance(net, diffusivity_xyz_m2_s)
    coarse_interface = np.minimum(left[cut:], right[cut:])
    border, border_id = np.unique(coarse_interface, return_inverse=True)
    bridge = np.concatenate((np.arange(nf0, n), border))
    fine_on_right = right[cut:] >= nf0
    interface_sign = np.where(fine_on_right, 1., -1.)
    fine_id = np.maximum(left[cut:], right[cut:]) - nf0
    border_id += n - nf0
    lface = np.where(fine_on_right, border_id, fine_id)
    rface = np.where(fine_on_right, fine_id, border_id)
    bridge_volume = volume[bridge]

    vertical = net.link_axes == 2
    coarse_z = np.flatnonzero(vertical[:cut] & coarse_internal)
    fine_z = np.flatnonzero(vertical[:cut] & fine_internal)
    interface_z = np.flatnonzero(vertical[cut:])
    zleft = np.r_[left[fine_z] - nf0, lface[interface_z]]
    zright = np.r_[right[fine_z] - nf0, rface[interface_z]]
    zarea = net.link_area_m2[np.r_[fine_z, interface_z + cut]]
    zweight = net.link_left_weight[np.r_[fine_z, interface_z + cut]]
    coarse_zleft, coarse_zright = left[coarse_z], right[coarse_z]
    coarse_zarea = net.link_area_m2[coarse_z]

    groups = tuple(np.asarray(ids, dtype=int) for ids in monitored_fine_links)
    if any(np.any((ids < 0) | (ids >= cut)) or not np.all(fine_internal[ids]) for ids in groups):
        raise ValueError("Monitored carrier links must be internal to the fine block")
    monitored = np.zeros(len(groups))
    monitored_frames = []

    def prepare_carrier(carrier):
        forward, reverse, loss = _cut_face_rates(carrier, conductance)
        outward = (np.bincount(left, weights=forward, minlength=n)
                   + np.bincount(right, weights=reverse, minlength=n) + loss)
        limits = (_step_limit(outward[:nf0], max_step_s), _step_limit(outward[nf0:], max_step_s))
        operators = (
            _carrier_operator(nf0, internal[coarse_internal], forward[:cut][coarse_internal],
                              reverse[:cut][coarse_internal], loss[:nf0], compile_flux, parallel),
            _carrier_operator(n - nf0, internal[fine_internal] - nf0, forward[:cut][fine_internal],
                              reverse[:cut][fine_internal], loss[nf0:], compile_flux, parallel),
        )
        probes = [(left[ids] - nf0, right[ids] - nf0, forward[ids], reverse[ids]) for ids in groups]
        return (*limits, *operators, forward[cut:, None], reverse[cut:, None], probes)

    allocations = []
    for location, history, thermal in sources:
        weights = (net.box_source_weights(location) if isinstance(location, VaporSourceBox)
                   else [(net.node_at(location), 1.)])
        cold = source_cold_enthalpy(thermal, ambient_temperature_k)
        for node, fraction in weights:
            rate = fraction * np.asarray(history.rates_kg_s)
            allocations.append((node, np.column_stack((rate, rate * cold))))
    nodes = np.array([i for i, _ in allocations], dtype=int)
    schedule = np.stack([rate for _, rate in allocations], axis=1)
    masks = (nodes < nf0, nodes >= nf0)
    feed_nodes = (nodes[masks[0]], nodes[masks[1]] - nf0)

    radius = coupling.buoyancy_length_m
    slip_limit = np.sqrt(GRAVITY * radius)
    target_k = min(ambient_temperature_k, coupling.ground_temperature_k)
    heat = drive = drag = limiter = rise = sink = 0.
    invalid = 0
    momentum_step = _compiled_mixture_momentum_step if compile_flux else _mixture_momentum_step

    feedback_threshold = MINIMUM_FEEDBACK_KG_M3 * volume

    def feedback(state, cells, dt):
        nonlocal heat, drive, drag, limiter, rise, sink, invalid
        local_volume = volume[cells]
        occupied = state[:, 0] > feedback_threshold[cells]
        temperature, density = diagnose(*(state[occupied, :2] / local_volume[occupied, None]).T)[1:3]
        valid = np.isfinite(temperature) & np.isfinite(density)
        invalid += np.count_nonzero(~valid)
        removed = 0.
        if coupling.ground_heat_w_m2_k:
            delta = np.where(valid, np.maximum(target_k - temperature, 0.), 0.)
            q = coupling.ground_heat_w_m2_k * dt * net.floor_area_m2[cells][occupied] * delta
            q = np.minimum(np.minimum(q, CP_H2 * state[occupied, 0] * delta), state[occupied, 1])
            state[occupied, 1] -= q
            removed = float(q.sum())
            heat += removed
        slip, buoyancy, damping, capped = momentum_step(
            state[:, 2], occupied, density, valid, ambient_density_kg_m3, local_volume, radius, dt, slip_limit,
        )
        drive += buoyancy
        drag += damping
        limiter += capped
        rise, sink = max(rise, slip.max()), min(sink, slip.min())
        return slip, removed

    def feed(state, interval, level, dt):
        if 0 < interval < len(edges):
            contribution = schedule[interval - 1, masks[level]] * dt
            np.add.at(state[:, :2], feed_nodes[level], contribution)
            return contribution.sum(axis=0)
        return np.zeros(2)

    class VerticalLedger:
        amount = np.zeros(2)

        def vertical_sparse(self, moving, transfer):
            on_interface = moving >= len(fine_z)
            self.amount += interface_sign[interface_z[moving[on_interface] - len(fine_z)]] @ transfer[on_interface, :2]

    if compile_flux:
        from .fast_flux import apply_cut_bridge_transfer, cut_bridge_transfer, integrate_cut_step

        if parallel:
            coarse_workspace = _ParallelVerticalWorkspace(coarse_zleft, coarse_zright, nf0)
            fine_workspace = _ParallelVerticalWorkspace(zleft, zright, len(bridge))
        else:
            coarse_workspace = _VerticalWorkspace(len(coarse_zleft), nf0, 3, audit=False)
            fine_workspace = _VerticalWorkspace(len(zleft), len(bridge), 3, audit=True)
        coarse_vertical = partial(_compiled_vertical_exchange, workspace=coarse_workspace)
        fine_vertical = partial(_compiled_vertical_exchange, workspace=fine_workspace)
        bridge_transfer, apply_bridge_transfer = cut_bridge_transfer, apply_cut_bridge_transfer
        integrate = integrate_cut_step
    else:
        coarse_vertical = fine_vertical = _vertical_exchange
        bridge_transfer, apply_bridge_transfer = _numpy_bridge_transfer, _numpy_apply_bridge_transfer
        integrate = _numpy_integrate

    fine_count = n - nf0
    coarse = np.zeros((nf0, 3))
    coarse_after = np.empty_like(coarse)
    bridge_state = np.zeros((len(bridge), 3))
    next_bridge = np.empty_like(bridge_state)
    transfer = np.empty((len(lface), 3))
    fine = bridge_state[:fine_count]
    emitted = np.zeros(3)
    exited = np.zeros(3)
    fine_exchange = np.zeros(2)
    residuals = []
    coarse_steps = fine_steps = 0
    max_coarse_dt = max_fine_dt = 0.
    bounds = _cut_time_bounds(duration_s, output_interval_s)
    frames = np.empty((len(bounds), *net.field_shape, 2), dtype=np.float32)
    coarse_cells, fine_cells = slice(None, nf0), slice(nf0, None)
    ledger = VerticalLedger()

    active_carrier = -1
    for frame, (start, end) in enumerate(bounds):
        time = start
        integral = np.zeros((n, 2))
        initial_fine = fine[:, :2].sum(axis=0)
        fine_emitted, fine_exited, exchanged = np.zeros(2), np.zeros(2), np.zeros(2)
        fine_heat = 0.
        while time < end:
            index = int(np.searchsorted(edges, time, side="right"))
            period = int(np.searchsorted(weather_times, time, side="right")) if weather_times else 0
            if period != active_carrier:
                coarse_limit, fine_limit, advance_coarse, advance_fine, positive, negative, probes = (
                    prepare_carrier(carriers[period])
                )
                active_carrier = period
            next_weather = weather_times[period] if period < len(weather_times) else end
            stop = min(end, time + coarse_limit, edges[index] if index < len(edges) else end, next_weather)
            dt = stop - time
            if dt <= 0.:
                raise RuntimeError("Local time step is below clock precision")
            steps = max(1, int(np.ceil(dt / fine_limit)))
            small_dt = dt / steps
            max_coarse_dt, max_fine_dt = max(max_coarse_dt, dt), max(max_fine_dt, small_dt)
            coarse_steps += 1
            fine_steps += steps

            exited += advance_coarse(coarse, dt, coarse_after)
            coarse_slip, _ = feedback(coarse_after, coarse_cells, dt)
            if np.any(coarse_slip):
                coarse_vertical(coarse_after, coarse_slip, coarse_zleft, coarse_zright,
                                coarse_zarea, volume[:nf0], dt)
            emitted[:2] += feed(coarse_after, index, 0, dt)
            bridge_state[fine_count:] = coarse_after[border]
            ledger.amount = np.zeros(2)

            for _ in range(steps):
                for i, (l, r, a, b) in enumerate(probes):
                    monitored[i] += small_dt * np.sum(a * fine[l, 0] - b * fine[r, 0])
                after = next_bridge[:fine_count]
                escaped = advance_fine(fine, small_dt, after)
                fine_exited += escaped[:2]
                exited += escaped
                bridge_transfer(bridge_state, lface, rface, positive, negative, small_dt, transfer)
                exchanged += interface_sign @ transfer[:, :2]
                next_bridge[fine_count:] = bridge_state[fine_count:]
                apply_bridge_transfer(next_bridge, lface, rface, transfer)
                local_slip, cooling = feedback(after, fine_cells, small_dt)
                fine_heat += cooling
                slip = np.r_[local_slip, coarse_slip[border]]
                if np.any(slip):
                    fine_vertical(next_bridge, slip, zleft, zright, zarea, bridge_volume,
                                  small_dt, ledger, left_weight=zweight)
                added = feed(after, index, 1, small_dt)
                fine_emitted += added
                emitted[:2] += added
                integrate(integral[nf0:], fine, after, small_dt)
                bridge_state, next_bridge = next_bridge, bridge_state
                fine = after

            coarse_after[border] = bridge_state[fine_count:]
            exchanged += ledger.amount
            integrate(integral[:nf0], coarse, coarse_after, dt)
            coarse, coarse_after = coarse_after, coarse
            time = stop
        fine_exchange += exchanged
        residuals.append(fine[:, :2].sum(axis=0) - initial_fine - fine_emitted + fine_exited
                         - exchanged + np.array([0., fine_heat]))
        for channel in range(2):
            frames[frame, ..., channel] = net.cell_means(integral[:, channel] / ((end - start) * volume))

        monitored_frames.append(monitored.copy())
        if frame_observer is not None:
            frame_observer(end, np.concatenate((coarse, fine)))

    retained = coarse.sum(axis=0) + fine.sum(axis=0)
    impulse = VerticalImpulse(drive, drag, retained[2], exited[2], limiter)
    result = PlumeResult(frames, bounds, emitted, retained, exited, float(heat), float(rise), float(sink),
                         int(invalid), np.zeros(3), 0., impulse, fine_steps)
    return SubcycledPlume(result, coarse_steps, fine_steps, max_coarse_dt, max_fine_dt,
                         np.asarray(residuals), fine_exchange, monitored, np.asarray(monitored_frames))
