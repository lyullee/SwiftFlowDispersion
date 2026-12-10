"""Conservative hydrogen and cold-enthalpy tracers with diagnostic slip."""

from collections import defaultdict
from dataclasses import dataclass
from functools import partial

import numpy as np

from .moisture import CP_H2
from .transport import face_transport_operator

GRAVITY = 9.80665
MINIMUM_FEEDBACK_KG_M3 = 1e-12


@dataclass(frozen=True)
class SpecificColdEnthalpy:
    """Cold content of the hydrogen-air mixture per kg of hydrogen vapor."""

    joules_per_kg: float


def source_cold_enthalpy(thermal, ambient_temperature_k):
    if isinstance(thermal, SpecificColdEnthalpy):
        if not np.isfinite(thermal.joules_per_kg) or thermal.joules_per_kg < 0.:
            raise ValueError("Source cold enthalpy must be finite and nonnegative")
        return thermal.joules_per_kg
    if not np.isfinite(thermal) or not 0. < thermal <= ambient_temperature_k:
        raise ValueError("Invalid cryogenic vapor temperature")
    return CP_H2 * (ambient_temperature_k - thermal)


@dataclass(frozen=True)
class PlumeCoupling:
    ground_heat_w_m2_k: float = 0.
    ground_temperature_k: float = 293.15
    buoyancy_length_m: float = 0.
    momentum_decay_s: float = 0.
    momentum_speed_limit_m_s: float = 12.
    buoyancy_model: str = "terminal"
    time_average_momentum_drift: bool = False

    def __post_init__(self):
        parameters = (self.ground_heat_w_m2_k, self.ground_temperature_k, self.buoyancy_length_m,
                      self.momentum_decay_s, self.momentum_speed_limit_m_s)
        if (not np.isfinite(parameters).all() or self.ground_temperature_k <= 0
                or self.momentum_speed_limit_m_s <= 0 or min(parameters[0], parameters[2], parameters[3]) < 0):
            raise ValueError("Invalid ground heat or buoyancy settings")
        if self.buoyancy_model not in ("terminal", "transient", "mixture_inertia"):
            raise ValueError("Unknown buoyancy model")
        if self.buoyancy_model != "terminal" and not self.buoyancy_length_m:
            raise ValueError("Time-integrated buoyancy requires a positive buoyancy length")
        if self.time_average_momentum_drift and not self.momentum_decay_s:
            raise ValueError("Time-averaged momentum drift needs a positive momentum decay time")


@dataclass(frozen=True)
class VerticalImpulse:
    """Ledger for the transported vertical momentum correction."""

    buoyancy_ns: float
    drag_ns: float
    retained_ns: float
    exited_ns: float
    limiter_ns: float = 0.

    @property
    def balance_error_ns(self):
        return self.buoyancy_ns - self.drag_ns - self.retained_ns - self.exited_ns - self.limiter_ns


@dataclass(frozen=True)
class PlumeResult:
    means: np.ndarray
    time_bounds_s: np.ndarray
    emitted: np.ndarray
    retained: np.ndarray
    exited: np.ndarray
    ground_heat_j: float
    max_rise_m_s: float
    max_sink_m_s: float
    invalid_feedback_cells: int
    damped_momentum_ns: np.ndarray
    peak_momentum_drift_m_s: float
    vertical_impulse: VerticalImpulse | None = None
    step_count: int = 0


def _reduced_gravity(density, ambient_density):
    return GRAVITY * (ambient_density - density) / np.maximum(ambient_density, density)


def _slip_velocity(density, ambient_density, length_m):
    reduced_gravity = _reduced_gravity(density, ambient_density)
    return np.sign(reduced_gravity) * np.sqrt(np.abs(reduced_gravity) * length_m)


def _implicit_drag_step(velocity, acceleration, length_m, dt):
    """Integrate constant buoyancy with an implicit quadratic drag term."""
    accelerated = velocity + dt * acceleration
    # The rationalized solution of w + (dt/length) * w|w| = accelerated.
    updated = 2 * accelerated / (1 + np.sqrt(1 + (4 * dt / length_m) * np.abs(accelerated)))
    return updated, accelerated - updated


def _mixture_momentum_step(stored, occupied, density, valid, ambient_density, volume, length_m, dt, limit):
    """Advance excess momentum carried by a cell's effective mixture mass."""
    active = occupied | (stored != 0.)
    occupied_active = occupied[active]
    safe_density = np.where(valid & (density > 0), density, ambient_density)
    inertia = np.full(np.count_nonzero(active), ambient_density * volume)
    inertia[occupied_active] = np.maximum(safe_density, ambient_density) * volume
    # The force is the buoyant weight difference over a control volume.
    acceleration = np.zeros_like(inertia)
    acceleration[occupied_active] = _reduced_gravity(safe_density, ambient_density)
    updated, drag = _implicit_drag_step(stored[active] / inertia, acceleration, length_m, dt)
    slip = np.zeros_like(stored)
    slip[active] = np.clip(updated, -limit, limit)
    stored[active] = inertia * slip[active]
    return (slip, dt * float(np.dot(inertia, acceleration)),
            float(np.dot(inertia, drag)), float(np.dot(inertia, updated - slip[active])))


def _drift(state, slip, solid, dt_over_dz):
    return _internal_drift(state, slip, solid, dt_over_dz, axis=0)


def _internal_drift(state, speed, solid, dt_over_width, axis):
    """Conservative internal scalar and momentum transfer along one axis."""
    flow = np.moveaxis(speed, axis, 0)
    obstacle = np.moveaxis(solid, axis, 0)
    scalar = np.moveaxis(state, axis, 0)
    scales = (flow[:-1] + flow[1:]) * (0.5 * dt_over_width)
    scales = np.where(obstacle[:-1] | obstacle[1:], 0., scales)
    flux = (np.maximum(scales, 0.)[..., None] * scalar[:-1]
            + np.minimum(scales, 0.)[..., None] * scalar[1:])
    result = state.copy()
    moved = np.moveaxis(result, axis, 0)
    moved[:-1] -= flux
    moved[1:] += flux
    return result


def run_plume(grid, wind, solid, sources, *, diagnose, ambient_density_kg_m3,
              ambient_temperature_k, coupling, duration_s, output_interval_s, max_step_s,
              diffusivity_xyz_m2_s=None, compile_flux=False, wind_periods=None, observe_step=None,
              advection="upwind", omit_inactive_source_edges=False, parallel_flux=False,
              courant_limit=0.8, tight_drift_courant=False, implicit_vertical_diffusion=False,
              implicit_diffusion_axes="", subcycle_buoyancy=False, subcycle_background=False,
              center_source_in_step=False):
    """Transport mass and cold enthalpy jointly with a split drift operator.

    A source is (cell xyz, ReleaseHistory, vapor temperature K or SpecificColdEnthalpy) with an
    optional fourth entry: specific excess momentum xyz, constant or one
    vector per rate interval, in N s per kg of hydrogen.
    diagnose receives mass and cold deficit per volume and returns temperature
    and density as its second and third fields.
    An optional observer receives the end time, step length and a read-only
    view of the updated cell mass and cold deficit, in kg and J per cell.

    omit_inactive_source_edges allows the CFL limit to determine step sizes
    across clock edges from sources that emit zero mass throughout the run.
    parallel_flux uses the configured Numba thread pool for face transport.
    courant_limit bounds the fraction leaving a cell in each split operator.
    implicit_vertical_diffusion applies the same vertical face conductances
    through a backward Euler solve outside the explicit Courant limit.
    implicit_diffusion_axes uses that solve on the selected grid axes.
    subcycle_buoyancy uses the diagnosed vertical speeds to limit the
    individual buoyancy transport steps, independently of the wind step.
    subcycle_background applies the explicit face exchange in stable substeps
    within each feedback interval, then solves any implicit diffusion once.
    center_source_in_step applies half the available source on each side of
    transport so that material released in this interval has time to disperse.
    """
    settings = duration_s, output_interval_s, max_step_s, ambient_density_kg_m3, ambient_temperature_k
    if not np.isfinite(settings).all() or min(settings) <= 0:
        raise ValueError("Invalid duration, step or ambient state")
    if not 0 < courant_limit <= 1.:
        raise ValueError("Courant limit must be in (0, 1]")
    if subcycle_background and not compile_flux:
        raise ValueError("Background subcycling requires compiled transport")
    use_momentum = coupling.momentum_decay_s > 0
    transient_slip = coupling.buoyancy_model != "terminal"
    mixture_inertia = coupling.buoyancy_model == "mixture_inertia"
    compiled_feedback = compile_flux and not mixture_inertia
    if compile_flux:
        from numba import get_num_threads

        from .fast_flux import accumulate_trapezoid, inject_sources

        parallel_workers = get_num_threads() if parallel_flux else 1
        parallel_flux = parallel_workers > 1 and solid.size >= 32768
    if compiled_feedback:
        from .fast_flux import apply_feedback, collect_feedback, terminal_vertical_exchange
    if compile_flux and use_momentum:
        from .fast_flux import (
            damp_and_accumulate, damp_and_accumulate_parallel, momentum_velocity,
            momentum_velocity_parallel,
        )

        compiled_finish_step = damp_and_accumulate_parallel if parallel_flux else damp_and_accumulate
        compiled_momentum = (partial(momentum_velocity_parallel, band_count=parallel_workers)
                             if parallel_flux else momentum_velocity)
    if compile_flux and (use_momentum or transient_slip):
        from .fast_flux import internal_exchange, internal_exchange_parallel

        compiled_drift = internal_exchange
    momentum_end = 5 if use_momentum else 2
    slip_channel = momentum_end
    channels = momentum_end + int(transient_slip)
    prepared = []
    for cell, history, temperature, *momentum in sources:
        if (len(cell) != 3 or any(not 0 <= i < n for i, n in zip(cell, grid.cells))
                or history.edges_s[-1] > duration_s):
            raise ValueError("Invalid source cell or clock")
        specific_cold = source_cold_enthalpy(temperature, ambient_temperature_k)
        index = tuple(reversed(cell))
        if solid[index]:
            raise ValueError("Source cell is solid")
        if len(momentum) > 1 or (momentum and not use_momentum):
            raise ValueError("Specific momentum requires an enabled momentum decay model")
        impulses = np.asarray(momentum[0] if momentum else np.zeros(3), dtype=float)
        if impulses.shape not in ((3,), (len(history.rates_kg_s), 3)) or not np.isfinite(impulses).all():
            raise ValueError("Specific momentum shape must be xyz or [source interval,xyz]")
        tracer_rates = np.zeros((len(history.rates_kg_s), channels))
        tracer_rates[:, 0] = history.rates_kg_s
        tracer_rates[:, 1] = (tracer_rates[:, 0] * specific_cold if isinstance(temperature, SpecificColdEnthalpy)
                              else tracer_rates[:, 0] * CP_H2 * (ambient_temperature_k - temperature))
        if use_momentum:
            tracer_rates[:, 2:momentum_end] = tracer_rates[:, :1] * impulses
        if omit_inactive_source_edges and not np.any(tracer_rates):
            continue
        prepared.append((index, np.asarray(history.edges_s), tracer_rates))
    # Merge the retained clocks and preserve source order at shared cells.
    updates = defaultdict(list)
    for source_index, (_, edges, rates) in enumerate(prepared):
        for interval, edge in enumerate(edges):
            updates[edge].append((source_index, rates[interval] if interval < len(rates) else None))
    events = sorted(updates.items())
    event_index = 0
    active_sources = {}
    active_rates = ()
    if compile_flux:
        active_indices = np.empty((0, 3), dtype=np.int64)
        rates_array = np.empty((0, channels))
    periods = [(duration_s, wind, diffusivity_xyz_m2_s)] if wind_periods is None else list(wind_periods)
    wind_ends = np.asarray([end for end, _, _ in periods], dtype=float)
    if (not len(wind_ends) or not np.isfinite(wind_ends).all() or wind_ends[0] <= 0
            or np.any(np.diff(wind_ends) <= 0) or wind_ends[-1] < duration_s):
        raise ValueError("Wind periods must be increasing and cover the run")
    dx, dy, dz = grid.spacing_m
    volume = dx * dy * dz
    max_slip = np.sqrt(GRAVITY * coupling.buoyancy_length_m)
    # If both arithmetic-mean face speeds point outward, their magnitudes
    # sum to half the difference between neighboring cell speeds. This
    # cannot exceed the maximum cell speed; solid faces only reduce outflow.
    drift_bound = 1 if tight_drift_courant else 2
    kinematic_rate = 0. if subcycle_buoyancy else drift_bound * max_slip / dz

    def buoyancy_steps(rise, sink, step_s):
        return (max(1, int(np.ceil(drift_bound * max(rise, -sink) * step_s / (courant_limit * dz))))
                if subcycle_buoyancy else 1)
    ends = np.append(np.arange(output_interval_s, duration_s, output_interval_s), duration_s)
    starts = np.insert(ends[:-1], 0, 0.)
    state = np.zeros((*solid.shape, channels))
    if compile_flux and parallel_flux and (use_momentum or transient_slip):
        drift_buffers = tuple(np.empty_like(state) for _ in range(3))

        def compiled_drift(source, velocity, solid_mask, scale, axis):
            # Preserve the current inputs and the old time level for averaging.
            out = next(buffer for buffer in drift_buffers if buffer is not source and buffer is not state)
            return internal_exchange_parallel(source, velocity, solid_mask, scale, axis,
                                              band_count=parallel_workers, out=out)

    frames = np.empty((len(ends), *solid.shape, 2), dtype=np.float32)
    emitted, exited = np.zeros(channels), np.zeros(channels)
    damped = np.zeros(3)
    peak_momentum_speed = 0.
    received_heat = max_rise = max_sink = 0.
    driven_impulse = drag_impulse = limited_impulse = 0.
    invalid_feedback_cells = 0
    ground_target = min(ambient_temperature_k, coupling.ground_temperature_k)
    ground_cells = grid.cells[0] * grid.cells[1]
    feedback_limit = solid.size if max_slip else ground_cells
    if compiled_feedback and (coupling.ground_heat_w_m2_k or max_slip):
        indices = np.empty(feedback_limit, dtype=np.int64)
        samples = np.empty((2, feedback_limit))
        feedback_solid = solid.ravel()
    period = 0
    active_period = -1
    step_count = 0
    for frame, (start, end) in enumerate(zip(starts, ends, strict=True)):
        average = np.zeros((*solid.shape, 2))
        time = start
        while time < end:
            while wind_ends[period] <= time:
                period += 1
            if period != active_period:
                _, field, diffusion = periods[period]
                advance, outward_rate = face_transport_operator(grid, field, solid, diffusion,
                                                                 compile_flux=compile_flux, advection=advection,
                                                                 parallel_flux=parallel_flux,
                                                                 implicit_vertical_diffusion=implicit_vertical_diffusion,
                                                                 implicit_diffusion_axes=implicit_diffusion_axes)
                maximum_rate = kinematic_rate if subcycle_background else max(outward_rate, kinematic_rate)
                step_limit = min(max_step_s, courant_limit / maximum_rate) if maximum_rate else max_step_s
                active_period = period
            next_time = min(end, wind_ends[period], time + step_limit)
            if event_index < len(events) and events[event_index][0] <= time:
                while event_index < len(events) and events[event_index][0] <= time:
                    for source_index, rate in events[event_index][1]:
                        if rate is None:
                            active_sources.pop(source_index, None)
                        else:
                            active_sources[source_index] = rate
                    event_index += 1
                active_rates = tuple((prepared[i][0], active_sources[i]) for i in sorted(active_sources))
                if compile_flux:
                    active_indices = np.asarray([index for index, _ in active_rates], dtype=np.int64).reshape(-1, 3)
                    rates_array = np.asarray([rate for _, rate in active_rates]).reshape(-1, channels)
            if event_index < len(events):
                next_time = min(next_time, events[event_index][0])
            dt = next_time - time
            if dt <= 0:
                raise ValueError("Time step is below clock precision")
            step_count += 1
            input_state = state
            injection_dt = dt
            if center_source_in_step and active_rates:
                # Keep the unmodified old time level for the trapezoidal mean.
                input_state = state.copy()
                injection_dt = .5 * dt
                if compile_flux:
                    inject_sources(input_state, emitted, active_indices, rates_array, injection_dt)
                else:
                    for index, rate in active_rates:
                        contribution = rate * injection_dt
                        input_state[index] += contribution
                        emitted += contribution
            if subcycle_background:
                background_steps = max(1, int(np.ceil(outward_rate * dt / courant_limit)))
                after, lost = advance(input_state, dt, background_steps)
            else:
                after, lost = advance(input_state, dt)
            exited += lost
            if compiled_feedback and (coupling.ground_heat_w_m2_k or max_slip):
                flat = after.reshape(-1, channels)
                count = collect_feedback(flat, feedback_solid, volume, MINIMUM_FEEDBACK_KG_M3 * volume,
                                         indices, samples, feedback_limit)
                mass, cold = samples[:, :count]
                temperature, density = diagnose(mass, cold)[1:3]
                flat_slip = np.zeros(solid.size if max_slip else 0)
                heat_scale = coupling.ground_heat_w_m2_k * dx * dy * dt
                heat, drive, drag, rise, sink, invalid = apply_feedback(
                    flat, indices[:count], temperature, density, flat_slip, ambient_density_kg_m3,
                    ground_cells, ground_target, heat_scale, CP_H2, GRAVITY, coupling.buoyancy_length_m,
                    dt, slip_channel, transient_slip,
                )
                received_heat += heat
                driven_impulse += drive
                drag_impulse += drag
                max_rise = max(max_rise, rise)
                max_sink = min(max_sink, sink)
                invalid_feedback_cells += invalid
                if max_slip:
                    slip = flat_slip.reshape(solid.shape)
                    count = buoyancy_steps(rise, sink, dt)
                    scale = dt / (count * dz)
                    for _ in range(count):
                        if transient_slip:
                            after = compiled_drift(after, slip, solid, scale, 0)
                        else:
                            after = terminal_vertical_exchange(after, slip, solid, scale)
            elif coupling.ground_heat_w_m2_k or max_slip:
                # Keep every transported tracer value. Near-zero relative
                # density changes do not warrant an equilibrium solve.
                occupied = (after[..., 0] > MINIMUM_FEEDBACK_KG_M3 * volume) & ~solid
                if not max_slip:
                    occupied[1:] = False
                mass, cold = after[..., :2][occupied].T / volume
                temperature, density = diagnose(mass, cold)[1:3]
                valid = np.isfinite(temperature) & np.isfinite(density)
                invalid_feedback_cells += int(np.count_nonzero(~valid))
                if coupling.ground_heat_w_m2_k and occupied[0].any():
                    mask = occupied[0]
                    ground_sample_count = np.count_nonzero(mask)
                    delta = np.where(valid[:ground_sample_count],
                                     np.maximum(ground_target - temperature[:ground_sample_count], 0.), 0.)
                    q = coupling.ground_heat_w_m2_k * dx * dy * dt * delta
                    q = np.minimum(q, CP_H2 * after[0, ..., 0][mask] * delta)
                    q = np.minimum(q, after[0, ..., 1][mask])
                    after[0, ..., 1][mask] -= q
                    received_heat += q.sum()
                if max_slip:
                    slip = np.zeros_like(solid, dtype=float)
                    if mixture_inertia:
                        slip, buoyancy_delta, drag_delta, limited_delta = _mixture_momentum_step(
                            after[..., slip_channel], occupied, density, valid, ambient_density_kg_m3,
                            volume, coupling.buoyancy_length_m, dt, max_slip,
                        )
                        driven_impulse += buoyancy_delta
                        drag_impulse += drag_delta
                        limited_impulse += limited_delta
                    elif transient_slip:
                        cell_mass = after[..., 0][occupied]
                        stored = after[..., slip_channel]
                        acceleration = np.where(valid, _reduced_gravity(density, ambient_density_kg_m3), 0.)
                        updated, drag = _implicit_drag_step(
                            stored[occupied] / cell_mass, acceleration, coupling.buoyancy_length_m, dt,
                        )
                        driven_impulse += dt * float(np.dot(cell_mass, acceleration))
                        drag_impulse += float(np.dot(cell_mass, drag))
                        slip[occupied] = updated
                        stored[occupied] = cell_mass * updated
                    else:
                        slip[occupied] = np.where(valid, _slip_velocity(
                            density, ambient_density_kg_m3, coupling.buoyancy_length_m), 0.)
                    rise, sink = float(slip.max()), float(slip.min())
                    max_rise = max(max_rise, rise)
                    max_sink = min(max_sink, sink)
                    count = buoyancy_steps(rise, sink, dt)
                    scale = dt / (count * dz)
                    for _ in range(count):
                        if compile_flux and transient_slip:
                            after = compiled_drift(after, slip, solid, scale, 0)
                        else:
                            after = _drift(after, slip, solid, scale)
            if use_momentum:
                # Momentum is an excess relative to the ambient wind, mixed
                # over one control volume of air plus the hydrogen tracer.
                cap = coupling.momentum_speed_limit_m_s
                decay_steps = dt / coupling.momentum_decay_s
                fraction = -np.expm1(-decay_steps)
                # Integrate the exponential decay of the diagnosed slip over
                # this interval, with the local effective mass held fixed.
                time_weight = fraction / decay_steps if coupling.time_average_momentum_drift and decay_steps else 1.
                if compile_flux:
                    drift, peak, active_drift = compiled_momentum(after, ambient_density_kg_m3 * volume, cap,
                                                                  time_weight=time_weight)
                    exchange_drift = compiled_drift
                else:
                    drift = after[..., 2:momentum_end] / (ambient_density_kg_m3 * volume + after[..., :1])
                    norm = np.linalg.norm(drift, axis=-1)
                    drift *= (cap / np.maximum(norm, cap) * time_weight)[..., None]
                    peak = float(min(norm.max(), cap)) * time_weight
                    drift = np.moveaxis(drift, -1, 0)
                    active_drift = np.any(drift, axis=(1, 2, 3))
                    exchange_drift = _internal_drift
                peak_momentum_speed = max(peak_momentum_speed, peak)
                if peak:
                    substeps = max(1, int(np.ceil(drift_bound * peak * dt /
                                                  (courant_limit * min(grid.spacing_m)))))
                    for _ in range(substeps):
                        for component, axis in enumerate((2, 1, 0)):
                            if active_drift[component]:
                                after = exchange_drift(after, drift[component], solid,
                                                        dt / (substeps * grid.spacing_m[component]), axis)
                if not compile_flux:
                    removed = after[..., 2:momentum_end] * fraction
                    after[..., 2:momentum_end] -= removed
                    damped += removed.sum(axis=(0, 1, 2))
            if compile_flux and use_momentum:
                # Average the injected scalars now, then apply the new
                # impulse after damping the already transported momentum.
                inject_sources(after, emitted, active_indices, rates_array, injection_dt, 0, 2)
                damped += compiled_finish_step(average, state, after, 0.5 * dt, fraction)
                inject_sources(after, emitted, active_indices, rates_array, injection_dt, 2)
            elif compile_flux:
                inject_sources(after, emitted, active_indices, rates_array, injection_dt)
                accumulate_trapezoid(average, state, after, 0.5 * dt)
            else:
                for index, rate in active_rates:
                    contribution = rate * injection_dt
                    after[index] += contribution
                    emitted += contribution
                average += 0.5 * dt * (state[..., :2] + after[..., :2])
            if observe_step is not None:
                tracers = after[..., :2].view()
                tracers.flags.writeable = False
                observe_step(next_time, dt, tracers)
            state, time = after, next_time
        frames[frame] = average / (volume * (end - start))
    frames[:, solid] = np.nan
    retained = state.sum(axis=(0, 1, 2))
    impulse = (VerticalImpulse(driven_impulse, drag_impulse, float(retained[slip_channel]),
                               float(exited[slip_channel]), limited_impulse)
               if transient_slip else None)
    return PlumeResult(frames, np.column_stack((starts, ends)), emitted,
                       retained, exited, float(received_heat),
                       max_rise, max_sink, invalid_feedback_cells, damped, peak_momentum_speed, impulse, step_count)
