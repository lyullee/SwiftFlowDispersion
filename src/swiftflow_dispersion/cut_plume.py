"""Conservative hydrogen feedback on connected cut-cell volumes."""

import numpy as np

from .cut_transport import (
    CutFlow, _diffusion_conductance, _exponential_conductance, cut_exchange_operator, prepare_cut_source_expansion,
    project_cut_vertical_drift,
)
from .moisture import CP_AIR, M_AIR, M_H2, R
from .source_geometry import VaporSourceBox
from .plume import (
    BuoyancyPressureDiagnostics, CP_H2, GRAVITY, MINIMUM_FEEDBACK_KG_M3, PlumeResult,
    ThermalExpansionBudget, VerticalImpulse,
    _mixture_momentum_step, source_cold_enthalpy,
)


def _cut_time_bounds(duration_s, output_interval_s):
    """Return nonempty output intervals with the final endpoint included once."""
    candidates = np.arange(output_interval_s, duration_s, output_interval_s)
    # arange can include the stop, or represent the same endpoint one ulp below it.
    interior = candidates[candidates < np.nextafter(duration_s, -np.inf)]
    ends = np.r_[interior, duration_s]
    return np.column_stack((np.r_[0., ends[:-1]], ends))


def _ground_contact_area(network, geometry):
    """Open area at the domain floor for each connected fluid volume."""
    dx, dy, _ = network.grid.spacing_m
    area = np.zeros(len(network.parent))
    for (k, j, i), nodes in network.by_cell.items():
        if k != 0:
            continue
        for node, pieces in nodes:
            area[node] = (dx * dy * geometry.open_xyz[2][0, j, i] if pieces is None else
                          sum(piece.area for lo, _, piece in pieces if lo == 0.))
        expected = dx * dy * geometry.open_xyz[2][0, j, i]
        if abs(sum(area[node] for node, _ in nodes) - expected) > 1e-10 * dx * dy:
            raise ValueError("Cut network and floor aperture do not agree")
    return area


def _vertical_exchange(state, slip, left, right, area, volume, dt, budget=None, left_weight=.5):
    """Advect all extensive variables with equal and opposite internal fluxes."""
    a, b = slip[left], slip[right]
    velocity = left_weight * a + (1. - left_weight) * b if np.ndim(left_weight) else .5 * (a + b)
    flux = velocity * area
    sparse_audit = getattr(budget, "vertical_sparse", None)
    if budget is None or sparse_audit is not None:
        # Compact silent faces. Sparse observers also receive original indices.
        moving = np.flatnonzero(flux != 0.)
        left, right, flux = left[moving], right[moving], flux[moving]
    forward = np.maximum(flux, 0.) / volume[left]
    reverse = np.maximum(-flux, 0.) / volume[right]
    count = len(volume)
    outward = (np.bincount(left, weights=forward, minlength=count)
               + np.bincount(right, weights=reverse, minlength=count))
    nsteps = max(1, int(np.ceil(dt * outward.max() / .8)))
    step = dt / nsteps
    for _ in range(nsteps):
        transfer = step * (forward[:, None] * state[left] - reverse[:, None] * state[right])
        if sparse_audit is not None:
            sparse_audit(moving, transfer)
        elif budget is not None:
            budget.vertical(transfer)
        for channel in range(state.shape[1]):
            state[:, channel] += (np.bincount(right, weights=transfer[:, channel], minlength=count)
                                  - np.bincount(left, weights=transfer[:, channel], minlength=count))
    return state


def run_cut_plume(flow, geometry, sources, *, diagnose, ambient_density_kg_m3, ambient_temperature_k,
                  coupling, duration_s, output_interval_s, max_step_s,
                  diffusivity_xyz_m2_s=(0., 0., 0.), source_volume_m3_kg=0.,
                  thermal_expansion_pressure_pa=None, thermal_expansion_interval_s=1.,
                  expansion_outlet_axis=0, expansion_outlet_side=1, buoyancy_pressure_interval_s=None,
                   carrier_schedule=(), regional_budget=None, transport_flux="upwind",
                   structured_pressure_preconditioner=False, carrier_update=None,
                   carrier_update_interval_s=1., compile_flux=False):
    """Use the same buoyancy/drag closure as the regular grid on a steady cut flow.

    Sources are (point xyz or VaporSourceBox, ReleaseHistory, temperature or SpecificColdEnthalpy).
    All sources in a run share one clock. The feedback boundaries are sealed
    for vertical slip. Ground heating acts on the exposed domain floor.
    A positive source volume adds potential displacement through the
    downstream boundary. The source pressure correction follows changes in
    the spatial release rates at their common time boundaries.
    With a thermal pressure, sensible ground heat generates additional
    volume at fixed composition in the same pressure problem. The mean
    from each completed refresh interval is used on the next interval.
    With a buoyancy pressure interval, the mean diagnostic slip is projected
    before being added to the carrier flow on the next interval. The projected
    field replaces the direct vertical drift, keeping the local force closure.
    Scheduled (start time, CutFlow) entries replace the ambient flow on the
    same network. An optional regional budget records exact solver exchanges.
    As an alternative to a schedule, carrier_update(time, mass_density,
    cold_enthalpy_density) may replace the divergence-free carrier at a
    fixed interval. It receives cut-node densities from the completed step.
    The exponential carrier flux fits the steady local advection-diffusion
    problem on open faces. It applies the same exchange to all state channels.
    A structured pressure preconditioner can accelerate repeated outlet
    projections with the same cut-network geometry. With the optional fast
    dependency, compile_flux applies an equivalent conservative exchange
    stencil and skips donors with an exactly zero transported state.
    """
    settings = (duration_s, output_interval_s, max_step_s, ambient_density_kg_m3, ambient_temperature_k)
    if min(settings) <= 0. or not np.isfinite(settings).all():
        raise ValueError("Cut plume requires positive finite time and ambient settings")
    if coupling.buoyancy_model != "mixture_inertia" or coupling.momentum_decay_s:
        raise ValueError("Cut plume requires vertical mixture inertia without horizontal slip")
    if not np.isfinite(source_volume_m3_kg) or source_volume_m3_kg < 0.:
        raise ValueError("Vapor source specific volume must be finite and nonnegative")
    thermal = thermal_expansion_pressure_pa is not None
    buoyancy_pressure = buoyancy_pressure_interval_s is not None
    if buoyancy_pressure and (not np.isfinite(buoyancy_pressure_interval_s) or buoyancy_pressure_interval_s <= 0.):
        raise ValueError("Buoyancy pressure requires a positive finite interval")
    if thermal and (not np.isfinite((thermal_expansion_pressure_pa, thermal_expansion_interval_s)).all()
                    or min(thermal_expansion_pressure_pa, thermal_expansion_interval_s) <= 0.):
        raise ValueError("Thermal expansion requires positive finite pressure and interval")
    if not sources:
        raise ValueError("A cut plume requires source histories")
    edges = sources[0][1].edges_s
    if edges[-1] > duration_s or any(history.edges_s != edges for _, history, _ in sources):
        raise ValueError("Cut plume sources must use one clock within the run")
    net = flow.network
    if (source_volume_m3_kg or thermal or buoyancy_pressure) and not hasattr(net, "grid"):
        raise ValueError("Additional pressure feedback is not implemented for a refined cut network")
    weather_times = tuple(time for time, _ in carrier_schedule)
    if (not np.isfinite(weather_times).all() or
            any(not 0. <= time < duration_s or candidate.network is not net for time, candidate in carrier_schedule) or
            np.any(np.diff(weather_times) <= 0.)):
        raise ValueError("Carrier schedule requires increasing start times and one unchanged network")
    if carrier_update is not None and (
            not callable(carrier_update) or weather_times
            or not np.isfinite(carrier_update_interval_s) or carrier_update_interval_s <= 0.):
        raise ValueError("Carrier update requires a positive interval and no scheduled carrier")
    if regional_budget is not None and regional_budget.network is not net:
        raise ValueError("Regional budget and ambient flow must use one network")
    if transport_flux not in ("upwind", "exponential"):
        raise ValueError("Unknown cut-plume transport flux")
    physical_conductance = _diffusion_conductance(net, diffusivity_xyz_m2_s)

    def operator(carrier):
        exchange = physical_conductance
        if transport_flux == "exponential":
            exchange = _exponential_conductance(carrier.interior_m3_s, exchange)
        advance, rate = cut_exchange_operator(carrier, face_conductance=exchange, compile_flux=compile_flux)
        return advance, rate, exchange
    allocations = []
    for location, history, source_thermal in sources:
        weights = (net.box_source_weights(location) if isinstance(location, VaporSourceBox)
                   else [(net.node_at(location), 1.)])
        enthalpy = source_cold_enthalpy(source_thermal, ambient_temperature_k)
        for node, fraction in weights:
            allocations.append((node, np.asarray(history.rates_kg_s) * fraction, enthalpy))
    nodes, rates, cold = map(np.asarray, zip(*allocations, strict=True))
    rates = rates.T
    volume = net.volume_m3
    floor = getattr(net, "floor_area_m2", None)
    if floor is None:
        floor = _ground_contact_area(net, geometry)
    vertical = net.link_axes == 2
    lower, upper = net.link_ends[vertical].T
    openings = net.link_area_m2[vertical]
    left_weight = net.link_left_weight
    if np.ndim(left_weight):
        left_weight = left_weight[vertical]
    base = operator(flow)
    advance, rate, conductance = base
    ambient_flow = wind = flow
    weather_index = 0
    total_rate = rates.sum(axis=1)
    displacement = None
    moving_source = False
    expansion = (prepare_cut_source_expansion(net, outlet_axis=expansion_outlet_axis,
                                              outlet_side=expansion_outlet_side, allow_signed=buoyancy_pressure,
                                              structured_preconditioner=structured_pressure_preconditioner)
                 if source_volume_m3_kg or thermal or buoyancy_pressure else None)
    if source_volume_m3_kg and np.any(total_rate):
        weights = rates.sum(axis=0) / total_rate.sum()
        moving_source = not np.allclose(rates, total_rate[:, None] * weights, rtol=1e-12, atol=1e-14)
        if not moving_source:
            volume_rate = np.bincount(nodes, weights=weights*source_volume_m3_kg, minlength=len(volume))
            displacement = expansion(volume_rate)
    active_rate = 0.
    active_source_index = -1
    active_source_volume = None
    next_thermal = float(thermal_expansion_interval_s) if thermal else np.inf
    thermal_volume = np.zeros_like(volume) if thermal else None
    thermal_flow = None
    thermal_rate = outlet_rate = generated = exhausted = 0.
    thermal_solves = 0
    next_pressure = float(buoyancy_pressure_interval_s) if buoyancy_pressure else np.inf
    next_carrier = float(carrier_update_interval_s) if carrier_update is not None else np.inf
    accumulated_slip = np.zeros(len(volume)) if buoyancy_pressure else None
    pressure_flow = None
    pressure_solves = 0
    pressure_error = horizontal_peak = vertical_peak = 0.
    radius = coupling.buoyancy_length_m
    limit = np.sqrt(GRAVITY * radius)
    ground_target = min(ambient_temperature_k, coupling.ground_temperature_k)
    state = np.zeros((len(volume), 3))
    emitted, exited = np.zeros(3), np.zeros(3)
    heat = drive = drag = limiter = rise = sink = 0.
    invalid = steps = 0
    bounds = _cut_time_bounds(duration_s, output_interval_s)
    frames = np.empty((len(bounds), *net.field_shape, 2), dtype=np.float32)
    for frame, (start, end) in enumerate(bounds):
        time = start
        integral = np.zeros_like(state[:, :2])
        if regional_budget is not None:
            regional_budget.begin(state)
        while time < end:
            index = int(np.searchsorted(edges, time, side="right"))
            release_rate = float(total_rate[index - 1]) if 0 < index < len(edges) else 0.
            refresh_source = False
            if moving_source and index != active_source_index:
                active_source_index = index
                if release_rate:
                    next_volume = np.bincount(nodes, weights=rates[index - 1]*source_volume_m3_kg,
                                              minlength=len(volume))
                    if not np.array_equal(next_volume, active_source_volume):
                        displacement = expansion(next_volume)
                        active_source_volume = next_volume
                        refresh_source = True
                elif displacement is not None:
                    displacement = active_source_volume = None
                    refresh_source = True
            refresh_weather = weather_index < len(weather_times) and time >= weather_times[weather_index]
            if refresh_weather:
                ambient_flow = carrier_schedule[weather_index][1]
                base = operator(ambient_flow)
                weather_index += 1
            next_weather = weather_times[weather_index] if weather_index < len(weather_times) else np.inf
            if time >= next_carrier:
                candidate = carrier_update(time, state[:, 0] / volume, state[:, 1] / volume)
                if (not isinstance(candidate, CutFlow) or candidate.network is not net
                        or not np.isfinite(candidate.interior_m3_s).all()
                        or not np.isfinite(candidate.boundary_out_m3_s).all()
                        or np.max(np.abs(candidate.imbalance())) > 1.e-9):
                    raise ValueError("Carrier update must return a volume-conserving flow on the same network")
                ambient_flow = candidate
                base = operator(candidate)
                next_carrier += carrier_update_interval_s
                refresh_weather = True
            refresh = time >= next_thermal
            if refresh:
                local_rate = thermal_volume / thermal_expansion_interval_s
                thermal_volume.fill(0.)
                thermal_rate = float(local_rate.sum())
                thermal_flow = expansion(local_rate) if thermal_rate else None
                outlet_rate = float(thermal_flow.boundary_out_m3_s.sum()) if thermal_flow is not None else 0.
                thermal_solves += thermal_flow is not None
                next_thermal += thermal_expansion_interval_s
            refresh_pressure = time >= next_pressure
            if refresh_pressure:
                face_flux = .5 * (accumulated_slip[lower] + accumulated_slip[upper]) * openings
                face_flux /= buoyancy_pressure_interval_s
                accumulated_slip.fill(0.)
                pressure_flow = project_cut_vertical_drift(net, face_flux, expansion) if np.any(face_flux) else None
                if pressure_flow is not None:
                    pressure_solves += 1
                    pressure_error = max(pressure_error, float(abs(pressure_flow.imbalance()).max()))
                    face_speeds = np.abs(pressure_flow.interior_m3_s) / net.link_area_m2
                    horizontal_peak = max(horizontal_peak, float(face_speeds[~vertical].max(initial=0.)))
                    vertical_peak = max(vertical_peak, float(face_speeds[vertical].max(initial=0.)))
                next_pressure += buoyancy_pressure_interval_s
            fixed_rate_changed = not moving_source and displacement is not None and release_rate != active_rate
            if refresh or refresh_pressure or refresh_weather or refresh_source or fixed_rate_changed:
                interior = ambient_flow.interior_m3_s
                boundary = ambient_flow.boundary_out_m3_s
                active_rate = (1. if displacement is not None else 0.) if moving_source else release_rate
                if displacement is not None and active_rate:
                    interior = interior + active_rate * displacement.interior_m3_s
                    boundary = boundary + active_rate * displacement.boundary_out_m3_s
                if thermal_flow is not None:
                    interior = interior + thermal_flow.interior_m3_s
                    boundary = boundary + thermal_flow.boundary_out_m3_s
                if pressure_flow is not None:
                    interior = interior + pressure_flow.interior_m3_s
                    boundary = boundary + pressure_flow.boundary_out_m3_s
                if interior is not ambient_flow.interior_m3_s:
                    wind = CutFlow(net, interior, boundary)
                    advance, rate, conductance = operator(wind)
                else:
                    wind = ambient_flow
                    advance, rate, conductance = base
            step_limit = min(max_step_s, .8 / rate) if rate else max_step_s
            stop = min(end, time + step_limit, edges[index] if index < len(edges) else end,
                       next_thermal, next_pressure, next_weather, next_carrier)
            dt = stop - time
            if dt <= 0.:
                raise RuntimeError("Cut-plume time step is below clock precision")
            if regional_budget is not None:
                regional_budget.carrier(
                    state, wind, conductance, dt,
                    ((ambient_flow, 1.), (displacement, active_rate),
                     (thermal_flow, 1.), (pressure_flow, 1.)),
                )
            after, loss = advance(state, dt)
            exited += loss
            occupied = after[:, 0] > MINIMUM_FEEDBACK_KG_M3 * volume
            temperature, density = diagnose(*(after[occupied, :2] / volume[occupied, None]).T)[1:3]
            valid = np.isfinite(temperature) & np.isfinite(density)
            invalid += np.count_nonzero(~valid)
            if coupling.ground_heat_w_m2_k:
                delta = np.where(valid, np.maximum(ground_target - temperature, 0.), 0.)
                current = after[occupied, :2]
                q = np.minimum(coupling.ground_heat_w_m2_k * floor[occupied] * dt * delta,
                               CP_H2 * current[:, 0] * delta)
                q = np.minimum(q, current[:, 1])
                after[occupied, 1] -= q
                heat += q.sum()
                if regional_budget is not None:
                    regional_budget.add_heat(occupied, q)
                if thermal:
                    # At fixed pressure and composition, dV/dQ = R_mix/(p cp_mix).
                    # This sensible limit does not change the equilibrium humidity EOS.
                    rho = np.where(valid & (density > 0.), density, ambient_density_kg_m3)
                    hydrogen = np.minimum(current[:, 0] / (rho * volume[occupied]), 1.)
                    gas_r = R * (hydrogen / M_H2 + (1. - hydrogen) / M_AIR)
                    heat_capacity = hydrogen * CP_H2 + (1. - hydrogen) * CP_AIR
                    additional = q * gas_r / (thermal_expansion_pressure_pa * heat_capacity)
                    thermal_volume[occupied] += additional
                    generated += additional.sum()
            exhausted += dt * outlet_rate
            slip, buoyancy_step, drag_step, limited_step = _mixture_momentum_step(
                after[:, 2], occupied, density, valid, ambient_density_kg_m3, volume, radius, dt, limit,
            )
            drive += buoyancy_step
            drag += drag_step
            limiter += limited_step
            rise, sink = max(rise, slip.max()), min(sink, slip.min())
            if buoyancy_pressure:
                accumulated_slip += dt * slip
            elif np.any(slip):
                after = _vertical_exchange(after, slip, lower, upper, openings, volume, dt, regional_budget,
                                           left_weight=left_weight)
            if 0 < index < len(edges):
                feed = dt * rates[index - 1]
                influx = np.column_stack((feed, feed*cold))
                np.add.at(after[:, :2], nodes, influx)
                emitted[:2] += influx.sum(axis=0)
                if regional_budget is not None:
                    regional_budget.add_source(nodes, influx)
            integral += .5 * dt * (state[:, :2] + after[:, :2])
            state, time = after, stop
            steps += 1
        for channel in range(2):
            frames[frame, ..., channel] = net.cell_means(integral[:, channel] / ((end - start) * volume))
        if regional_budget is not None:
            regional_budget.finish(state)
    retained = state.sum(axis=0)
    impulse = VerticalImpulse(drive, drag, retained[2], exited[2], limiter)
    budget = (ThermalExpansionBudget(float(generated), float(exhausted),
                                    float(thermal_volume.sum() + thermal_rate * (next_thermal - duration_s)),
                                    thermal_solves) if thermal else None)
    pressure_diagnostics = (BuoyancyPressureDiagnostics(pressure_solves, pressure_error, horizontal_peak, vertical_peak)
                            if buoyancy_pressure else None)
    return PlumeResult(frames, bounds, emitted, retained, exited, float(heat),
                       float(rise), float(sink), int(invalid), np.zeros(3), 0., impulse, steps, budget, pressure_diagnostics)

