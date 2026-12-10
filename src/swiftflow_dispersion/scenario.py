"""Run the independent hydrogen source-to-field prototype."""

from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from scipy.ndimage import map_coordinates

from .cryogenic import (
    FlashState, HydrogenSource, PoolSettings, hydrogen_flash, ideal_dry_mixture, partition_release,
    pool_film_coefficient,
)
from .feedback_table import make_feedback_lookup
from .jet import check_clear_centerline, integrate_gas_jet, source_footprint
from .jet_receptors import combine_jet_probe, jet_probe_hits
from .mixing import neutral_surface_diffusivity
from .moisture import CP_AIR, CP_H2, ideal_moist_mixture
from .particles import run_particles
from .plume import PlumeCoupling, SpecificColdEnthalpy, run_plume, source_cold_enthalpy
from .receptors import first_detection_window, first_order_response, point_receptor_stencil, receptor_support_mask, sample_box
from .source_geometry import box_source_weights
from .spray import delayed_release, droplet_vapor_cells
from .transport import CartesianGrid, ReleaseHistory, run_face_wind, run_face_wind_history
from .wind import FaceWind, inflow_field, obstacle_wind, rasterize_boxes, two_height_inflow_field


def _cell(grid, position_m):
    point = np.asarray(position_m, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Source location must be three finite coordinates")
    return tuple(np.floor(point / grid.spacing_m).astype(int))


def _jet_wind_at(field, grid, cell, nozzle_position):
    if nozzle_position is None:
        x, y, z = cell
        return np.asarray(((field.u[z, y, x] + field.u[z, y, x + 1]) / 2.,
                           (field.v[z, y, x] + field.v[z, y + 1, x]) / 2.,
                           (field.w[z, y, x] + field.w[z + 1, y, x]) / 2.))
    fractional_xyz = np.asarray(nozzle_position) / grid.spacing_m - .5
    lower = np.clip(np.floor(fractional_xyz).astype(int), 0, np.asarray(grid.cells) - 1)
    upper = np.minimum(lower + 2, grid.cells)
    x, y, z = (slice(start, end) for start, end in zip(lower, upper, strict=True))
    x_next, y_next, z_next = (slice(start + 1, end + 1) for start, end in zip(lower, upper, strict=True))
    # Cell-center only the stencil used by the trilinear interpolation.
    # Shift its coordinate origin while retaining the nearest boundary rule.
    u = (field.u[z, y, x] + field.u[z, y, x_next]) / 2.
    v = (field.v[z, y, x] + field.v[z, y_next, x]) / 2.
    w = (field.w[z, y, x] + field.w[z_next, y, x]) / 2.
    coordinates = (fractional_xyz - lower)[::-1, None]
    return np.asarray([map_coordinates(component, coordinates, order=1, mode="nearest")[0]
                       for component in (u, v, w)])


def _jet_sources(grid, solid, boxes, handoff, history, temperature, crossflow, use_momentum, *,
                 horizontal_only=False, footprint_options=None):
    check_clear_centerline(handoff, boxes)
    weights, clipped = source_footprint(grid, solid, handoff, **(footprint_options or {}))
    metadata = dict(**asdict(replace(handoff, sections=())), clipped_footprint_fraction=float(clipped),
                    injected_cell_count=len(weights))
    metadata.pop("sections")
    impulse = ()
    if use_momentum:
        velocity = handoff.speed_m_s * np.asarray(handoff.direction_xyz)
        if handoff.ground_impact:
            velocity[2] = 0.
        vapor_rate = handoff.hydrogen_kg_s * handoff.vapor_mass_fraction
        specific = (1. + handoff.entrained_air_kg_s / vapor_rate) * (velocity - crossflow)
        if horizontal_only:
            specific[..., 2] = 0.
        impulse = (specific,)
        metadata["specific_excess_momentum_ns_kg"] = specific.tolist()
    return _weighted_sources(weights, history, temperature, impulse), metadata


def _weighted_sources(weights, history, temperature, impulse=()):
    return [
        (cell, ReleaseHistory(history.edges_s, tuple(weight * rate for rate in history.rates_kg_s)),
         temperature, *impulse)
        for cell, weight in weights
    ]


def _combine_jet_sources(sources):
    """Sum gas arrival rates before time stepping when they share a cell."""
    groups = defaultdict(list)
    for cell, history, temperature, *momentum in sources:
        groups[cell, temperature, bool(momentum)].append((history, *momentum))
    combined = []
    for (cell, temperature, momentum_enabled), histories in groups.items():
        if len(histories) == 1:
            history, *momentum = histories[0]
            combined.append((cell, history, temperature, *momentum))
            continue
        if momentum_enabled:
            # Sum rate and impulse rate together before dividing back to N s/kg.
            impulses = defaultdict(lambda: np.zeros(4))
            for history, momentum in histories:
                rates = np.asarray(history.rates_kg_s)
                carried = rates[:, None] * momentum
                for start, end, rate, vector in zip(history.edges_s[:-1], history.edges_s[1:],
                                                    rates, carried, strict=True):
                    changes = np.r_[rate, vector]
                    impulses[start] += changes
                    impulses[end] -= changes
            times = tuple(sorted(impulses))
            flow = np.cumsum([impulses[t] for t in times[:-1]], axis=0)
            rates = np.maximum(0., flow[:, 0])
            specific = np.divide(flow[:, 1:], rates[:, None], out=np.zeros_like(flow[:, 1:]),
                                 where=rates[:, None] > 0.)
            combined.append((cell, ReleaseHistory(times, tuple(rates)), temperature, specific))
            continue
        changes = defaultdict(float)
        for history, in histories:
            start, end = history.edges_s
            rate, = history.rates_kg_s
            changes[start] += rate
            changes[end] -= rate
        times = tuple(sorted(changes))
        rates = np.maximum(0., np.cumsum([changes[t] for t in times[:-1]]))
        combined.append((cell, ReleaseHistory(times, tuple(rates)), temperature))
    return combined


def _time_dependent_jet_sources(grid, solid, boxes, cell, periods, history, temperature, integrate, duration,
                                *, evolving_flight_weather=False, departure_interval_s=None,
                                temperatures=None, speeds=None, directions=None, nozzle_wind=None, phase_ambient_k=None,
                                nozzle_position=None, flash_states=None, probes=None, spatial_crossflow=False,
                                use_momentum=False, liquid_capture_fraction=0., footprint_options=None):
    """Intersect gas-feed intervals with local weather and map each handoff."""
    weather_ends = np.asarray([end for end, _, _ in periods])
    feed_bounds = np.asarray(history.edges_s)
    weather_bounds = weather_ends[weather_ends < feed_bounds[-1]]
    bounds = np.union1d(feed_bounds, weather_bounds[weather_bounds > feed_bounds[0]])
    if departure_interval_s is not None and len(bounds) > 1:
        pieces = [np.linspace(lo, hi, int(np.ceil((hi - lo) / departure_interval_s)) + 1)[:-1]
                  for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)]
        bounds = np.concatenate([*pieces, bounds[-1:]])
    background = ([_jet_wind_at(field, grid, cell, nozzle_position) for _, field, _ in periods]
                  if nozzle_wind is None else [nozzle_wind] * len(periods))
    flight_background = ([_jet_wind_at(field, grid, cell, nozzle_position) for _, field, _ in periods]
                         if spatial_crossflow else background)
    flight_weather = list(zip(weather_ends, flight_background, strict=True)) if evolving_flight_weather else None
    sources, records = [], []
    pending_mass = 0.
    pending_pool_liquid = 0.
    liquid_events = defaultdict(float)
    vapor_rates = []
    arrived_evaporation_j = 0.
    arrived_ground_heat_j = 0.
    exposures = {name: [] for name in probes or {}}
    cached = {}
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        feed_index = np.searchsorted(feed_bounds, lo, side="right") - 1
        rate = history.rates_kg_s[feed_index]
        if rate == 0.:
            vapor_rates.append(0.)
            continue
        wind_index = np.searchsorted(weather_ends, lo, side="right")
        crossflow = background[wind_index]
        inlet_k = temperature if temperatures is None else temperatures[feed_index]
        exit_speed = None if speeds is None else speeds[feed_index]
        direction = None if directions is None else directions[feed_index]
        inlet_flash = None if flash_states is None else flash_states[feed_index]
        departure = (lo + hi) / 2 if evolving_flight_weather else 0.
        key = rate, tuple(crossflow), departure, inlet_k, exit_speed, inlet_flash, direction
        if key not in cached:
            cached[key] = integrate(rate, crossflow, departure, flight_weather, inlet_k, exit_speed, inlet_flash, direction)
        handoff = cached[key]
        if exposures:
            hits = jet_probe_hits(handoff.sections, probes.values())
            for name, hit in zip(exposures, hits, strict=True):
                if hit is not None:
                    elapsed, concentration = hit
                    exposures[name].append((lo + elapsed, hi + elapsed, concentration))
        vapor_rate = rate if phase_ambient_k is None else rate * handoff.vapor_mass_fraction
        vapor_rates.append(vapor_rate)
        if liquid_capture_fraction and handoff.ground_impact:
            residual_rate = (rate - vapor_rate) * liquid_capture_fraction
            arrival_start = lo + handoff.travel_time_s
            arrival_end = min(duration, hi + handoff.travel_time_s)
            arrived = 0.
            if residual_rate > 0. and arrival_start < arrival_end:
                liquid_events[arrival_start] += residual_rate
                liquid_events[arrival_end] -= residual_rate
                arrived = (arrival_end - arrival_start) * residual_rate
            pending_pool_liquid += max(0., (hi - lo) * residual_rate - arrived)
        if vapor_rate == 0.:
            continue
        if phase_ambient_k is not None:
            thermal_gap = max(0., phase_ambient_k - handoff.temperature_k)
            if handoff.moist_air_enthalpy_deficit_w is None:
                sensible_capacity = vapor_rate * CP_H2 + handoff.entrained_air_kg_s * CP_AIR
                cold_rate = sensible_capacity * thermal_gap
            else:
                cold_rate = vapor_rate * CP_H2 * thermal_gap + handoff.moist_air_enthalpy_deficit_w
            thermal = SpecificColdEnthalpy(cold_rate / vapor_rate)
        else:
            thermal = inlet_k
        delay = handoff.travel_time_s
        interval = delayed_release(ReleaseHistory((lo, hi), (vapor_rate,)), (vapor_rate,), delay, duration)
        if interval is None:
            pending_mass += (hi - lo) * vapor_rate
            continue
        pending_mass += max(0., (hi - lo) * vapor_rate - interval.supplied_mass_kg)
        ambient_at_handoff = crossflow
        if use_momentum:
            start, end = interval.edges_s
            breakpoints = weather_ends[(weather_ends > start) & (weather_ends < end)]
            edges = (start, *breakpoints, end)
            indices = np.searchsorted(weather_ends, edges[:-1], side="right")
            ambient_at_handoff = np.asarray([
                _jet_wind_at(periods[i][1], grid, None, handoff.position_xyz_m) for i in indices
            ])
            interval = ReleaseHistory(edges, (vapor_rate,) * len(indices))
        injected, metadata = _jet_sources(
            grid, solid, boxes, handoff, interval, thermal, ambient_at_handoff, use_momentum,
            horizontal_only=True, footprint_options=footprint_options,
        )
        if use_momentum:
            metadata["impulse_interval_edges_s"] = interval.edges_s
        if phase_ambient_k is not None:
            arrived_evaporation_j += interval.supplied_mass_kg * handoff.evaporation_power_w / vapor_rate
            metadata["specific_cold_enthalpy_j_kg"] = thermal.joules_per_kg
        if inlet_flash is not None:
            metadata["inlet_flash_vapor_mass_fraction"] = inlet_flash.vapor_mass_fraction
            metadata["inlet_flash_vapor_temperature_k"] = inlet_flash.vapor_temperature_k
        if direction is not None:
            metadata["inlet_direction_xyz"] = direction
        arrived_ground_heat_j += interval.supplied_mass_kg * handoff.ground_heat_power_w / vapor_rate
        sources.extend(injected)
        records.append(dict(metadata, feed_start_s=float(lo), feed_end_s=float(hi)))
    vapor_history = ReleaseHistory(tuple(bounds), tuple(vapor_rates))
    liquid_edges = tuple(sorted(liquid_events)) or (0.,)
    liquid_rates = np.maximum(0., np.cumsum([liquid_events[t] for t in liquid_edges[:-1]]))
    captured_liquid = ReleaseHistory(liquid_edges, tuple(liquid_rates))
    metadata = dict(states=records)
    if arrived_ground_heat_j > 0.:
        metadata["arrived_ground_heat_j"] = arrived_ground_heat_j
    if phase_ambient_k is not None:
        metadata["arrived_evaporation_energy_j"] = arrived_evaporation_j
    return (_combine_jet_sources(sources), metadata, pending_mass, vapor_history, exposures,
            captured_liquid, pending_pool_liquid)


def _vapor_weights(grid, solid, cell, support):
    if support is None:
        return [(cell, 1.)]
    return box_source_weights(grid, solid, support["lower_xyz_m"], support["upper_xyz_m"])


def _track_handoff_spray(grid, solid, periods, jet_metadata, flash, initial_diameter_m,
                         liquid_density, ambient_k, pressure, duration, *, air_temperature, latent_feedback):
    """Continue the residual liquid at each time-dependent handoff."""
    sources, records = [], []
    ends = [end for end, _, _ in periods]
    source_thermal = flash.saturation_temperature_k
    if latent_feedback:
        source_thermal = SpecificColdEnthalpy(
            source_cold_enthalpy(source_thermal, ambient_k) + flash.latent_heat_j_kg,
        )
    for row in jet_metadata["states"]:
        remaining = 1. - row["vapor_mass_fraction"]
        if remaining <= 0.:
            continue
        initial_liquid = 1. - row.get("inlet_flash_vapor_mass_fraction", flash.vapor_mass_fraction)
        if initial_liquid <= 0.:
            raise ValueError("Residual liquid requires a liquid fraction at jet entry")
        diameter = initial_diameter_m * min(1., remaining / initial_liquid)**(1. / 3.)
        position = np.asarray(row["position_xyz_m"], dtype=float)
        if row["ground_attached"]:
            # Centroid of the same-area semicircular jet above the ground.
            position[2] += 4. * np.sqrt(2.) * row["radius_m"] / (3. * np.pi)
        if position[2] <= 0.:
            continue
        air_k = ambient_k if air_temperature == "ambient" else row["temperature_k"]
        if air_k <= flash.saturation_temperature_k:
            continue
        lo, hi, age = row["feed_start_s"], row["feed_end_s"], row["travel_time_s"]
        field = periods[min(np.searchsorted(ends, (lo + hi) / 2. + age, side="right"), len(ends) - 1)][1]
        wind = _jet_wind_at(field, grid, None, position)
        velocity = row["speed_m_s"] * np.asarray(row["direction_xyz"])
        vapor_cells = droplet_vapor_cells(
            grid, solid, position, velocity, wind, diameter_m=diameter, liquid_density=liquid_density,
            saturation_k=flash.saturation_temperature_k, air_k=air_k, pressure_pa=pressure,
            latent_heat=flash.latent_heat_j_kg,
        )
        liquid_rate = row["hydrogen_kg_s"] * remaining
        history = ReleaseHistory((lo, hi), (liquid_rate,))
        emitted = 0.
        for cell, fraction, extra_s in vapor_cells:
            arrival = delayed_release(history, (liquid_rate * fraction,), age + extra_s, duration)
            if arrival is not None:
                sources.append((cell, arrival, source_thermal))
                emitted += arrival.supplied_mass_kg
        if emitted > 0.:
            records.append(dict(feed_start_s=lo, feed_end_s=hi, launch_xyz_m=position.tolist(),
                                diameter_m=float(diameter), liquid_kg=history.supplied_mass_kg,
                                local_air_temperature_k=float(air_k), vapor_kg=emitted))
    return sources, records


def _weather_periods(grid, solid, boxes, weather, duration, neutral_mixing):
    bearing = weather.get("grid_x_bearing_deg", 90.)
    if not np.isfinite(bearing) or not 0 <= bearing < 360:
        raise ValueError("Grid +x bearing must be in [0,360) degrees from true north")
    blocks = weather.get("periods")
    if blocks is None:
        blocks = [dict(weather, end_s=duration)]
    ends = np.asarray([block["end_s"] for block in blocks], dtype=float)
    if (not len(ends) or not np.isfinite(ends).all() or ends[0] <= 0 or ends[-1] != duration
            or np.any(np.diff(ends) <= 0)):
        raise ValueError("Weather end times must increase from zero and end at duration_s")
    height, roughness = weather["reference_height_m"], weather["roughness_m"]
    horizontal = weather.get("horizontal_diffusivity_at_reference_m2_s")
    if horizontal is not None and not neutral_mixing:
        raise ValueError("A horizontal diffusivity at reference height requires neutral_mixing")
    fields = {}
    periods = []
    stratified = not boxes and not solid.any()
    wake_model = weather.get("wake_model", "deficit")
    projected_basis = None
    for block in blocks:
        speed, direction = block["speed_m_s"], block["from_deg"]
        if bearing != 90.:
            direction = (direction + (90. - bearing)) % 360.
        lower = block.get("lower_observation")
        low = None
        if lower is not None:
            low = (lower["height_m"], lower["speed_m_s"],
                   (lower["from_deg"] + (90. - bearing)) % 360.)
        key = speed, direction, low
        if key not in fields:
            linear_projection = wake_model == "projection_only" and not stratified and low is None
            if low is None:
                ambient, along = inflow_field(grid, speed, direction, height, roughness,
                                              profile_only=stratified or linear_projection)
                mixing_height, mixing_speed = height, speed
            else:
                ambient, along = two_height_inflow_field(grid, low, (height, speed, direction), roughness,
                                                        profile_only=stratified)
                mixing_height, mixing_speed = low[:2]
            if linear_projection:
                if projected_basis is None:
                    basis = [inflow_field(grid, 1., angle, height, roughness) for angle in (270., 180.)]
                    projected_basis = [obstacle_wind(grid, solid, profile, bearing, boxes, wake_model=wake_model)
                                       for profile, bearing in basis]
                a, b = projected_basis
                u, v = speed * along[:2]
                wind = FaceWind(u * a.u + v * b.u, u * a.v + v * b.v, u * a.w + v * b.w)
            else:
                wind = obstacle_wind(grid, solid, ambient, along, boxes,
                                     wake_model=wake_model, stratified=stratified)
            mixing = (
                neutral_surface_diffusivity(grid, mixing_speed, mixing_height, roughness,
                                            horizontal_at_reference=horizontal, compact_horizontal=True)
                if neutral_mixing else None
            )
            fields[key] = wind, mixing
        periods.append((block["end_s"], *fields[key]))
    return periods


def _prescribed_vapor(source, history, ambient_k, duration):
    minimum = source["minimum_temperature_k"]
    temperature = np.asarray(source["temperature_k_by_interval"], dtype=float)
    if (not np.isfinite(minimum) or not 0 < minimum < ambient_k or history.edges_s[-1] > duration
            or temperature.shape != (len(history.rates_kg_s),) or not np.isfinite(temperature).all()
            or np.any((temperature < minimum) | (temperature > ambient_k))):
        raise ValueError("Prescribed vapor temperatures must match feed intervals and thermal bounds")
    cold_share = (ambient_k - temperature) / (ambient_k - minimum)
    rates = np.asarray(history.rates_kg_s)
    warm = ReleaseHistory(history.edges_s, tuple(rates * (1 - cold_share)))
    cold = ReleaseHistory(history.edges_s, tuple(rates * cold_share))
    zero = ReleaseHistory((0., duration), (0.,))
    # The end-member temperatures bound the sensible-enthalpy diagnostic.
    diagnostic_state = FlashState(1., ambient_k, minimum, 1.)
    schedule = HydrogenSource(history, zero, history.supplied_mass_kg, 0., 0., 0.)
    return diagnostic_state, schedule, ((warm, ambient_k), (cold, minimum))


def _write_field_archive(output, compression, **fields):
    with Path(output).open("xb") as stream:
        if compression == 6:
            np.savez_compressed(stream, **fields)
            return
        method = ZIP_DEFLATED if compression else ZIP_STORED
        with ZipFile(stream, "w", compression=method, compresslevel=compression) as archive:
            for name, values in fields.items():
                with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, np.asarray(values), allow_pickle=False)


def _compact_point_weights(stencils, fluid):
    """Index the positive point weights into the flat diagnosed fluid cells."""
    cells = np.flatnonzero(fluid)
    columns, indices, weights = [], [], []
    for column, stencil in enumerate(stencils):
        if not stencil or any(not fluid[tuple(reversed(cell))] for cell, _ in stencil):
            continue
        xyz, weight = zip(*stencil, strict=True)
        linear = np.ravel_multi_index(tuple(np.asarray(xyz)[:, ::-1].T), fluid.shape)
        pad = 8 - len(stencil)
        columns.append(column)
        indices.append(np.pad(np.searchsorted(cells, linear), (0, pad)))
        weights.append(np.pad(weight, (0, pad)))
    return np.asarray(columns, dtype=int), np.asarray(indices, dtype=int), np.asarray(weights)


def run_hydrogen_case(case, output, *, profile=False):
    """Read explicit vapor/pool source locations and write diagnostic fields."""
    started = perf_counter()
    compression = case.get("output_compression_level", 6)
    if type(compression) is not int or not 0 <= compression <= 9:
        raise ValueError("output_compression_level must be an integer in [0, 9]")
    stations = case.get("receptors", [])
    output_mode = case.get("output_mode", "field")
    if output_mode not in ("field", "receptors") or (output_mode == "receptors" and not stations):
        raise ValueError("output_mode must be field or receptors; receptor output requires sensors")
    write_field = output_mode == "field"
    response_times = [station.get("response_t90_s") for station in stations]
    if any(value is not None and (type(value) not in (float, int) or not np.isfinite(value) or value < 0)
           for value in response_times):
        raise ValueError("Receptor response_t90_s must be finite and nonnegative")
    grid = CartesianGrid(tuple(case["cells"]), tuple(case["spacing_m"]))
    has_points = any("point_diagnostic_xyz_m" in station for station in stations)
    point_stencils = [point_receptor_stencil(grid, station["point_diagnostic_xyz_m"])
                      if "point_diagnostic_xyz_m" in station else () for station in stations] if has_points else ()
    boxes = case.get("boxes", [])
    wind_started = perf_counter()
    solid = rasterize_boxes(grid, boxes)
    ambient = case["ambient"]
    humidity = float(ambient.get("relative_humidity", 0.))
    if not np.isfinite(humidity) or not 0 <= humidity <= 1:
        raise ValueError("ambient.relative_humidity must be a fraction between 0 and 1")
    duration = case["duration_s"]
    weather = case["wind"]
    periods = _weather_periods(grid, solid, boxes, weather, duration, case.get("neutral_mixing", False))
    _, field, mixing = periods[0]
    changing_weather = weather.get("periods") is not None
    wind_elapsed = perf_counter() - wind_started
    source = case["source"]
    history = ReleaseHistory(tuple(source["times_s"]), tuple(source["rates_kg_s"]))
    ambient_k, pressure = ambient["temperature_k"], ambient["pressure_pa"]
    mode = source.get("mode", "cryogenic_feed")
    prescribed_jet = mode == "prescribed_jet_vapor"
    prescribed = mode == "prescribed_vapor" or prescribed_jet
    if prescribed:
        if "pool" in case or any(key in source for key in ("pressure_pa", "temperature_k", "enthalpy_j_kg",
                                                         "fluid", "expansion")):
            raise ValueError("Prescribed vapor cannot include pool or flash settings")
        if prescribed_jet != ("jet" in source):
            raise ValueError("A prescribed nozzle jet requires jet settings; downstream vapor takes no jet")
        flash, schedule, vapor_histories = _prescribed_vapor(source, history, ambient_k, duration)
        pool_config = {}
    elif mode == "cryogenic_feed":
        flash = hydrogen_flash(source["pressure_pa"], source.get("temperature_k"), pressure,
                               fluid=source.get("fluid", "Hydrogen"),
                               expansion=source.get("expansion", "isenthalpic"),
                               upstream_enthalpy_j_kg=source.get("enthalpy_j_kg"))
        pool_config = case["pool"]
        heat_transfer = pool_config.get("heat_transfer_model", "conduction")
        if heat_transfer not in ("conduction", "stable_film"):
            raise ValueError("Pool heat_transfer_model must be conduction or stable_film")
        film_coefficient = (pool_film_coefficient(flash, pressure, pool_config["ground_temperature_k"],
                                                 source.get("fluid", "Hydrogen"))
                            if heat_transfer == "stable_film" else None)
        pool = PoolSettings(pool_config["area_m2"], pool_config["effusivity"],
                            pool_config["ground_temperature_k"], pool_config["capture_fraction"],
                            rainfall_mm_h=pool_config.get("rainfall_mm_h", 0.),
                            rain_temperature_k=pool_config.get("rain_temperature_k", ambient_k),
                            film_coefficient_w_m2_k=film_coefficient)
    else:
        raise ValueError(f"Unsupported source mode: {mode}")
    options = dict(duration_s=duration, output_interval_s=case["output_interval_s"],
                   max_step_s=case["max_step_s"], diffusivity_xyz_m2_s=mixing,
                   compile_flux=case.get("compile_flux", False), advection=case.get("advection", "upwind"))

    def mixture(first, second, cold=None):
        inputs = (first, second, flash, ambient_k, pressure)
        return (ideal_moist_mixture(*inputs, humidity, cold_content_j_m3=cold,
                                   compile_equilibrium=options["compile_flux"],
                                   parallel_equilibrium=case.get("parallel_flux", False)) if humidity
                else ideal_dry_mixture(*inputs, cold_content_j_m3=cold))

    direct_cell = _cell(grid, source["vapor_xyz_m"])
    pool_cell = None if prescribed else _cell(grid, pool_config["vapor_xyz_m"])
    coupling = PlumeCoupling(**case.get("plume_coupling", {}))
    coupling_diagnostics = {}
    jet_metadata = None
    jet_settings = source.get("jet")
    footprint_options = (dict(flux_profile=jet_settings.get("handoff_flux_profile", "uniform"),
                              deposition=jet_settings.get("handoff_deposition", "cell"))
                         if jet_settings is not None else None)
    direct_support = source.get("vapor_support")
    pool_support = pool_config.get("vapor_support")
    if jet_settings is not None and direct_support is not None:
        raise ValueError("Supply either a jet handoff or a prescribed direct vapor support")
    evaporate = jet_settings is not None and jet_settings.get("evaporate_liquid", False)
    spray_diameter = jet_settings.get("spray_diameter_m") if jet_settings is not None else None
    post_handoff_spray = jet_settings is not None and jet_settings.get("post_handoff_spray", False)
    spray_air = jet_settings.get("post_handoff_spray_air_temperature", "ambient") if jet_settings else "ambient"
    spray_latent = jet_settings.get("post_handoff_spray_latent_feedback", False) if jet_settings else False
    if type(spray_latent) is not bool or (spray_latent and not post_handoff_spray):
        raise ValueError("Latent cooling requires post-handoff spray")
    if spray_air not in ("ambient", "handoff") or (not post_handoff_spray and spray_air != "ambient"):
        raise ValueError("Spray air temperature must be ambient or handoff, with spray enabled")
    dynamic_jet = jet_settings is not None and jet_settings.get("time_dependent_handoff", False)
    speed_history = jet_settings.get("exit_speed_m_s_by_interval") if jet_settings is not None else None
    direction_history = jet_settings.get("direction_xyz_by_interval") if jet_settings is not None else None
    if direction_history is not None:
        directions = np.asarray(direction_history, dtype=float)
        if not dynamic_jet or directions.shape != (len(history.rates_kg_s), 3) or not np.isfinite(directions).all():
            raise ValueError("Direction history requires one finite nonzero 3D vector per interval of a dynamic jet")
        if np.any(np.max(np.abs(directions), axis=1) == 0.):
            raise ValueError("Direction history requires one finite nonzero 3D vector per interval of a dynamic jet")
        direction_history = tuple(tuple(map(float, vector)) for vector in directions)
    nozzle_wind = jet_settings.get("ambient_crossflow_xyz_m_s") if jet_settings is not None else None
    nozzle_position = (source["vapor_xyz_m"] if jet_settings is not None
                       and jet_settings.get("interpolate_nozzle_wind", False) else None)
    if nozzle_wind is not None:
        nozzle_wind = np.asarray(nozzle_wind, dtype=float)
        if nozzle_wind.shape != (3,) or not np.isfinite(nozzle_wind).all():
            raise ValueError("Jet crossflow override must be one finite grid-aligned vector")
    if prescribed_jet and not dynamic_jet:
        raise ValueError("Prescribed nozzle vapor requires a time-dependent handoff")
    if speed_history is not None:
        speeds = np.asarray(speed_history, dtype=float)
        if (not dynamic_jet or speeds.shape != (len(history.rates_kg_s),)
                or not np.isfinite(speeds).all() or np.any(speeds < 0.)
                or np.any((speeds == 0.) & (np.asarray(history.rates_kg_s) > 0.))):
            raise ValueError("Speed history requires positive speeds during nonzero feed and one value per interval")
    jet_travel_time = jet_settings is not None and jet_settings.get("handoff_travel_time", False)
    evolving_flight_weather = jet_settings is not None and jet_settings.get("evolving_flight_weather", False)
    crossflow_blend = jet_settings.get("ambient_crossflow_blend_xy_m") if jet_settings is not None else None
    if crossflow_blend is not None and (nozzle_wind is None or not evolving_flight_weather):
        raise ValueError("Spatial jet crossflow requires local wind and time-dependent background weather")
    probes = {}
    for station in stations:
        if "jet_probe_xyz_m" in station:
            point = np.asarray(station["jet_probe_xyz_m"], dtype=float)
            if (not evolving_flight_weather or point.shape != (3,) or not np.isfinite(point).all()
                    or np.any(point < station["lower_xyz_m"]) or np.any(point > station["upper_xyz_m"])):
                raise ValueError("Jet probes require evolving flight and a point inside the receptor box")
            cell = _cell(grid, point)
            if any(not 0 <= index < count for index, count in zip(cell, grid.cells, strict=True)) or solid[cell[::-1]]:
                raise ValueError("The jet probe must lie in a fluid grid cell")
            probes[station["id"]] = point
    exposures = {}
    integral_buoyancy = jet_settings is not None and jet_settings.get("integral_buoyancy", False)
    retain_ground_jet = jet_settings is not None and jet_settings.get("retain_ground_jet", False)
    moist_jet = jet_settings is not None and jet_settings.get("moist_entrainment", False)
    if moist_jet and not (dynamic_jet and evaporate):
        raise ValueError("Moist entrainment requires a dynamic evaporating jet with conserved enthalpy")
    jet_ground_heat = jet_settings.get("ground_heat_w_m2_k", 0.) if jet_settings is not None else 0.
    if jet_ground_heat and not evaporate:
        raise ValueError("Jet ground heating requires the time-dependent evaporation pathway")
    if retain_ground_jet and not integral_buoyancy:
        raise ValueError("Ground jet retention requires integral buoyancy")
    if integral_buoyancy and not evolving_flight_weather:
        raise ValueError("Integral jet buoyancy requires evolving flight weather")
    interfacial_diameter = jet_settings.get("interfacial_drop_diameter_m") if jet_settings is not None else None
    if interfacial_diameter is not None and (
            not np.isfinite(interfacial_diameter) or interfacial_diameter <= 0.
            or not evaporate or not evolving_flight_weather):
        raise ValueError("Finite-rate evaporation needs a positive diameter and an evaporating flight jet")
    if post_handoff_spray and (not dynamic_jet or interfacial_diameter is None or spray_diameter is not None):
        raise ValueError("Post-handoff spray requires a dynamic jet with finite-rate interfacial evaporation")
    departure_interval = jet_settings.get("departure_interval_s") if jet_settings is not None else None
    if departure_interval is not None and (
            not np.isfinite(departure_interval) or departure_interval <= 0. or not evolving_flight_weather):
        raise ValueError("Departure intervals must be positive and require evolving flight weather")
    if evolving_flight_weather and not jet_travel_time:
        raise ValueError("Varying jet flight weather requires flight time and time-dependent handoff")
    carry_liquid = jet_settings is not None and jet_settings.get("carry_flash_liquid", False)
    if carry_liquid and (prescribed or evaporate or spray_diameter is not None
                         or flash.vapor_mass_fraction <= 0.):
        raise ValueError("Carried liquid requires a flash gas jet without additional phase change or momentum coupling")
    if jet_travel_time and not dynamic_jet:
        raise ValueError("Jet flight time requires a time-dependent handoff")
    pending_jet_mass = 0.
    pending_pool_liquid = 0.
    if dynamic_jet and spray_diameter is not None:
        raise ValueError("Use post-handoff spray tracking for a time-dependent jet")
    if dynamic_jet and evaporate and prescribed:
        raise ValueError("Time-dependent jet evaporation requires a cryogenic feed")
    capture_at_impact = pool.capture_fraction if dynamic_jet and evaporate else 0.
    if capture_at_impact and (retain_ground_jet or post_handoff_spray):
        raise ValueError("Pool capture at impact cannot also retain the ground jet or track residual spray")
    flash_history = source.get("flash_inlet_by_interval")
    if flash_history is not None:
        if not (dynamic_jet and evaporate) or not isinstance(flash_history, list) or (
                len(flash_history) != len(history.rates_kg_s)):
            raise ValueError("Flash inlet history requires one state per interval of a dynamic evaporating jet")
        parsed_states = []
        for item in flash_history:
            if item is None:
                parsed_states.append(None)
                continue
            if not isinstance(item, dict) or set(item) != {"pressure_pa", "temperature_k"}:
                raise ValueError("Flash inlet states require pressure_pa and temperature_k, or null for the default")
            state = hydrogen_flash(item["pressure_pa"], item["temperature_k"], pressure,
                                   fluid=source.get("fluid", "Hydrogen"),
                                   expansion=source.get("expansion", "isenthalpic"))
            if state.vapor_temperature_k > ambient_k:
                raise ValueError("The cold jet pathway cannot accept flash vapor above ambient temperature")
            parsed_states.append(state)
        flash_history = tuple(parsed_states)
    if spray_diameter is not None:
        if not np.isfinite(spray_diameter) or spray_diameter <= 0:
            raise ValueError("The spray diameter must be finite and positive")
        if evaporate or coupling.momentum_decay_s or flash.vapor_mass_fraction == 0.:
            raise ValueError("Spray screening requires a flash vapor jet and passive horizontal transport")
    spray_vapor_mass = 0.
    spray_records = []
    direct_sources = []
    fractions = None
    if jet_settings is not None:
        if any(not 0 <= i < n for i, n in zip(direct_cell, grid.cells, strict=True)) or solid[direct_cell[::-1]]:
            raise ValueError("Jet inlet must lie in a fluid cell")
        crossflow = (_jet_wind_at(field, grid, direct_cell, nozzle_position)
                     if nozzle_wind is None else nozzle_wind)
        phase_options = {}
        if ((evaporate or carry_liquid) and flash.vapor_mass_fraction < 1.
                or flash_history is not None and any(state is not None and state.vapor_mass_fraction < 1.
                                                     for state in flash_history)):
            from CoolProp.CoolProp import PropsSI

            phase_options["liquid_density_kg_m3"] = PropsSI(
                "Dmass", "P", pressure, "Q", 0., source.get("fluid", "Hydrogen"),
            )

        def integrate(rate, local_wind=crossflow, departure=0., flight_weather=None,
                      inlet_k=None, exit_speed=None, inlet_flash=None, inlet_direction=None):
            state = flash if inlet_flash is None else inlet_flash
            carried_rate = rate * (1. / flash.vapor_mass_fraction - 1.) if carry_liquid else 0.
            direction = jet_settings["direction_xyz"]
            if inlet_direction is not None:
                direction = np.asarray(inlet_direction) / max(map(abs, inlet_direction))
            return integrate_gas_jet(
                source["vapor_xyz_m"], direction, rate,
                jet_settings["exit_speed_m_s"] if exit_speed is None else exit_speed,
                state.vapor_temperature_k if inlet_k is None or inlet_flash is not None else inlet_k,
                ambient_k, pressure,
                local_wind, jet_settings["path_limit_m"],
                entrainment_coefficient=jet_settings["entrainment_coefficient"],
                handoff_slip_ratio=jet_settings.get("handoff_slip_ratio"),
                compute_travel_time=jet_travel_time, carried_liquid_kg_s=carried_rate,
                departure_s=departure, weather_in_flight=flight_weather,
                initial_vapor_fraction=state.vapor_mass_fraction if evaporate else 1.,
                latent_heat_j_kg=state.latent_heat_j_kg if evaporate else None,
                interfacial_drop_diameter_m=interfacial_diameter if state.vapor_mass_fraction < 1. else None,
                integral_buoyancy=integral_buoyancy,
                retain_ground_jet=retain_ground_jet,
                ground_heat_w_m2_k=jet_ground_heat, ground_temperature_k=jet_settings.get("ground_temperature_k"),
                ground_drag_roughness_m=jet_settings.get("ground_drag_roughness_m", 0.),
                finite_ground_contact=jet_settings.get("finite_ground_contact", False),
                projected_crossflow_entrainment=jet_settings.get("projected_crossflow_entrainment", False),
                relative_humidity=humidity if moist_jet else 0.,
                handoff_at_neutral_buoyancy=jet_settings.get("handoff_at_neutral_buoyancy", False),
                crossflow_roughness_m=(weather["roughness_m"]
                                      if jet_settings.get("height_resolved_crossflow", False) else None),
                record_sections=bool(probes), crossflow_blend_xy_m=crossflow_blend,
                **phase_options,
            )

    if evaporate and not dynamic_jet:
        states = {rate: integrate(rate) for rate in dict.fromkeys(history.rates_kg_s) if rate > 0}
        fractions = tuple(states[rate].vapor_mass_fraction if rate > 0 else flash.vapor_mass_fraction
                          for rate in history.rates_kg_s)
        records = []
        for rate, state in states.items():
            if state.vapor_mass_fraction > 0:
                series = ReleaseHistory(
                    history.edges_s, tuple(rate * state.vapor_mass_fraction if current == rate else 0.
                                           for current in history.rates_kg_s),
                )
                sources, metadata = _jet_sources(
                    grid, solid, boxes, state, series, state.temperature_k,
                    crossflow, coupling.momentum_decay_s, footprint_options=footprint_options,
                )
                direct_sources.extend(sources)
            else:
                check_clear_centerline(state, boxes)
                metadata = asdict(state)
                metadata.pop("sections")
            records.append(metadata)
        if records:
            jet_metadata = dict(states=records, vapor_fraction_by_feed_interval=fractions)

    if not prescribed and not capture_at_impact:
        schedule = partition_release(history, flash, pool, duration, case["max_step_s"], vapor_fractions=fractions)
    if dynamic_jet:
        feed = history if evaporate else schedule.direct_vapor
        (direct_sources, jet_metadata, pending_jet_mass, vapor_history, exposures,
         captured_liquid, pending_pool_liquid) = _time_dependent_jet_sources(
            grid, solid, boxes, direct_cell, periods, feed, flash.vapor_temperature_k, integrate,
            duration, evolving_flight_weather=evolving_flight_weather, departure_interval_s=departure_interval,
            temperatures=source["temperature_k_by_interval"] if prescribed_jet else None, speeds=speed_history,
            directions=direction_history,
            nozzle_wind=nozzle_wind, phase_ambient_k=ambient_k if evaporate else None,
            nozzle_position=nozzle_position, flash_states=flash_history, probes=probes,
            spatial_crossflow=crossflow_blend is not None, use_momentum=bool(coupling.momentum_decay_s),
            liquid_capture_fraction=capture_at_impact, footprint_options=footprint_options,
        )
        if capture_at_impact:
            schedule = partition_release(captured_liquid, replace(flash, vapor_mass_fraction=0.),
                                         replace(pool, capture_fraction=1.), duration, case["max_step_s"])
        if evaporate:
            schedule = replace(schedule, direct_vapor=vapor_history, supplied_kg=history.supplied_mass_kg,
                               uncaptured_liquid_kg=(history.supplied_mass_kg - vapor_history.supplied_mass_kg
                                                     - captured_liquid.supplied_mass_kg - pending_pool_liquid))
        if post_handoff_spray and schedule.uncaptured_liquid_kg > 0.:
            spray_sources, spray_records = _track_handoff_spray(
                grid, solid, periods, jet_metadata, flash, interfacial_diameter,
                phase_options["liquid_density_kg_m3"], ambient_k, pressure, duration,
                air_temperature=spray_air, latent_feedback=spray_latent,
            )
            spray_vapor_mass = sum(series.supplied_mass_kg for _, series, _ in spray_sources)
            direct_sources = _combine_jet_sources([*direct_sources, *spray_sources])
    elif not evaporate and jet_settings is not None:
        peak_rate = max(schedule.direct_vapor.rates_kg_s, default=0.)
        if peak_rate > 0:
            direct_sources, jet_metadata = _jet_sources(
                grid, solid, boxes, integrate(peak_rate), schedule.direct_vapor, flash.vapor_temperature_k,
                crossflow, coupling.momentum_decay_s, footprint_options=footprint_options,
            )
            if spray_diameter is not None and schedule.uncaptured_liquid_kg > 0.:
                from CoolProp.CoolProp import PropsSI

                liquid_density = PropsSI("Dmass", "P", pressure, "Q", 0,
                                         source.get("fluid", "Hydrogen"))
                uncaptured_fraction = (1. - flash.vapor_mass_fraction) * (1. - pool.capture_fraction)
                # Use the gas speed and direction at the flash-jet handoff as
                # the launch velocity for liquid that remained outside the pool.
                flight = droplet_vapor_cells(
                    grid, solid, jet_metadata["position_xyz_m"],
                    jet_metadata["speed_m_s"] * np.asarray(jet_metadata["direction_xyz"]),
                    crossflow, diameter_m=spray_diameter, liquid_density=liquid_density,
                    saturation_k=flash.saturation_temperature_k, air_k=ambient_k,
                    pressure_pa=pressure, latent_heat=flash.latent_heat_j_kg,
                )
                for cell, fraction, age in flight:
                    rates = tuple(rate * uncaptured_fraction * fraction for rate in history.rates_kg_s)
                    arrival = delayed_release(history, rates, age, duration)
                    if arrival is None:
                        continue
                    direct_sources.append((cell, arrival, flash.saturation_temperature_k))
                    spray_vapor_mass += arrival.supplied_mass_kg
                    spray_records.append(dict(cell_xyz=cell, fraction=fraction, delay_s=age,
                                              vapor_mass_kg=arrival.supplied_mass_kg))
    if prescribed and not prescribed_jet:
        weights = _vapor_weights(grid, solid, direct_cell, direct_support)
        for component, temperature in vapor_histories:
            direct_sources.extend(_weighted_sources(weights, component, temperature))
    elif not direct_sources and not dynamic_jet:
        direct_sources = _weighted_sources(_vapor_weights(grid, solid, direct_cell, direct_support),
                                           schedule.direct_vapor, flash.vapor_temperature_k)
    pool_sources = ([] if prescribed else
                    _weighted_sources(_vapor_weights(grid, solid, pool_cell, pool_support),
                                      schedule.pool_vapor, flash.saturation_temperature_k))
    source_terms = [*direct_sources, *pool_sources]
    transport_started = perf_counter()
    particle_settings = case.get("particle_transport")
    if particle_settings is not None:
        if options["advection"] != "upwind":
            raise ValueError("A grid advection scheme cannot be selected for particle transport")
        if coupling.ground_heat_w_m2_k or coupling.buoyancy_length_m or coupling.momentum_decay_s:
            raise ValueError("Particle transport supports passive mass and enthalpy. Omit plume feedback.")
        if not isinstance(particle_settings, dict):
            raise ValueError("particle_transport must specify count and an optional seed")
        particles = run_particles(
            grid, periods, solid,
            [(cell, history, source_cold_enthalpy(temperature, ambient_k))
             for cell, history, temperature in source_terms],
            duration_s=case["duration_s"], output_interval_s=case["output_interval_s"],
            **particle_settings,
        )
        vapor = particles.mass.concentration_kg_m3
        cold_field = particles.cold_content_j_m3
        time_bounds = particles.mass.time_bounds_s
        retained, exited = particles.mass.retained_kg, particles.mass.exited_kg
        direct_mass = schedule.direct_vapor.supplied_mass_kg
        pool_mass = schedule.pool_vapor.supplied_mass_kg
        coupling_diagnostics = dict(
            particle_count=particles.count,
            cold_enthalpy_balance_error_j=(particles.emitted_cold_j - particles.retained_cold_j
                                           - particles.exited_cold_j),
        )
    elif (coupling.ground_heat_w_m2_k or coupling.buoyancy_length_m or jet_metadata is not None
          or direct_support is not None or pool_support is not None or prescribed):
        zero = np.zeros(1)

        def exact_feedback(mass, cold):
            return mixture(mass, np.zeros_like(mass), cold)

        lookup = case.get("feedback_lookup", False)
        cold_limit = None
        if lookup and case.get("extend_feedback_to_source", False):
            cold_limit = max((source_cold_enthalpy(temperature, ambient_k)
                              for _, _, temperature, *_ in source_terms), default=0.)
        feedback_diagnosis = (make_feedback_lookup(
            exact_feedback, ambient_k, pressure, min(flash.vapor_temperature_k, flash.saturation_temperature_k),
            compile_lookup=options["compile_flux"], maximum_cold_j_kg=cold_limit,
            parallel_lookup=case.get("parallel_flux", False),
        ) if lookup else exact_feedback)
        feedback = run_plume(
            grid, field, solid, source_terms,
            diagnose=feedback_diagnosis,
            ambient_density_kg_m3=float(mixture(zero, zero)[2][0]),
            ambient_temperature_k=ambient_k, coupling=coupling,
            omit_inactive_source_edges=case.get("omit_inactive_source_edges", False),
            parallel_flux=case.get("parallel_flux", False),
            courant_limit=case.get("courant_limit", 0.8),
            tight_drift_courant=case.get("tight_drift_courant", False),
            implicit_vertical_diffusion=case.get("implicit_vertical_diffusion", False),
            implicit_diffusion_axes=case.get("implicit_diffusion_axes", ""),
            subcycle_buoyancy=case.get("subcycle_buoyancy", False),
            subcycle_background=case.get("subcycle_background", False),
            center_source_in_step=case.get("center_source_in_step", False),
            wind_periods=periods if changing_weather else None, **options,
        )
        vapor, cold_field = feedback.means[..., 0], feedback.means[..., 1]
        time_bounds = feedback.time_bounds_s
        retained, exited = map(float, (feedback.retained[0], feedback.exited[0]))
        direct_mass = schedule.direct_vapor.supplied_mass_kg
        pool_mass = schedule.pool_vapor.supplied_mass_kg
        coupling_diagnostics = dict(
            feedback_lookup=bool(lookup),
            transport_steps=feedback.step_count,
            plume_ground_heat_j=feedback.ground_heat_j, max_rise_m_s=feedback.max_rise_m_s,
            max_sink_m_s=feedback.max_sink_m_s, invalid_feedback_cells=feedback.invalid_feedback_cells,
            cold_enthalpy_balance_error_j=float(feedback.emitted[1] - feedback.retained[1]
                                                 - feedback.exited[1] - feedback.ground_heat_j),
        )
        if coupling.momentum_decay_s:
            coupling_diagnostics.update(
                momentum_emitted_ns=feedback.emitted[2:5].tolist(),
                momentum_damped_ns=feedback.damped_momentum_ns.tolist(),
                momentum_balance_error_ns=(feedback.emitted[2:5] - feedback.retained[2:5]
                                           - feedback.exited[2:5] - feedback.damped_momentum_ns).tolist(),
                peak_momentum_drift_m_s=feedback.peak_momentum_drift_m_s,
            )
        if feedback.vertical_impulse is not None:
            ledger = dict(
                **asdict(feedback.vertical_impulse),
                balance_error_ns=feedback.vertical_impulse.balance_error_ns,
            )
            if coupling.buoyancy_model == "mixture_inertia":
                coupling_diagnostics["vertical_mixture_impulse"] = ledger
            else:
                ledger.pop("limiter_ns")
                coupling_diagnostics["vertical_slip_impulse"] = ledger
    else:
        if changing_weather:
            options.pop("diffusivity_xyz_m2_s")
            direct = run_face_wind_history(grid, periods, solid, source_cell_xyz=direct_cell,
                                           release_history=schedule.direct_vapor, **options)
            evaporated = run_face_wind_history(grid, periods, solid, source_cell_xyz=pool_cell,
                                               release_history=schedule.pool_vapor, **options)
        else:
            direct = run_face_wind(grid, field, solid, source_cell_xyz=direct_cell,
                                   release_history=schedule.direct_vapor, **options)
            evaporated = run_face_wind(grid, field, solid, source_cell_xyz=pool_cell,
                                       release_history=schedule.pool_vapor, **options)
        if not np.array_equal(direct.time_bounds_s, evaporated.time_bounds_s):
            raise RuntimeError("Transport output clocks differ")
        vapor = direct.concentration_kg_m3 + evaporated.concentration_kg_m3
        time_bounds = direct.time_bounds_s
        retained = direct.retained_kg + evaporated.retained_kg
        exited = direct.exited_kg + evaporated.exited_kg
        direct_mass, pool_mass = direct.emitted_kg, evaporated.emitted_kg
    diagnostics_started = perf_counter()
    concentration = np.full(vapor.shape, np.nan, dtype=np.float32)
    fluid = ~solid
    destinations = (concentration,)
    moisture_fields = {}
    if write_field:
        temperature = np.full_like(concentration, np.nan)
        density = np.full_like(concentration, np.nan)
        if humidity:
            moisture_fields = {key: np.full_like(concentration, np.nan) for key in
                               ("water_vapor_kg_m3", "condensed_water_kg_m3", "water_ice_kg_m3")}
        destinations = concentration, temperature, density, *moisture_fields.values()
    else:
        receptor_cells = receptor_support_mask(grid, stations)
        for stencil in point_stencils:
            for cell, _ in stencil:
                receptor_cells[tuple(reversed(cell))] = True
        fluid &= receptor_cells
    if has_points:
        point_columns, point_indices, point_weights = _compact_point_weights(point_stencils, fluid)
        point_diagnostics = np.full((len(vapor), len(stations), 2), np.nan)
    invalid_count = 0
    for index in range(len(vapor)):
        if coupling_diagnostics:
            mass = vapor[index, fluid].astype(float)
            diagnostics = mixture(mass, np.zeros_like(mass), cold_field[index, fluid].astype(float))
        else:
            diagnostics = mixture(direct.concentration_kg_m3[index, fluid],
                                  evaporated.concentration_kg_m3[index, fluid])
        for destination, values in zip(destinations, diagnostics[:len(destinations)], strict=True):
            destination[index, fluid] = values
        if has_points and len(point_columns):
            for channel, values in enumerate(diagnostics[:2]):
                corner = values[point_indices].astype(np.float32)
                terms = np.where(point_weights > 0., corner, 0.) * point_weights
                point_diagnostics[index, point_columns, channel] = terms.sum(axis=-1)
        invalid_count += int(np.count_nonzero(~np.isfinite(diagnostics[0])))
    receptor_output = {}
    detections = {}
    response_summary = {}
    if stations:
        identifiers = [station["id"] for station in stations]
        if any(not isinstance(name, str) or not name for name in identifiers) or len(set(identifiers)) != len(identifiers):
            raise ValueError("Receptor IDs must be nonempty and unique")
        traces = [sample_box(concentration, grid, station["lower_xyz_m"], station["upper_xyz_m"])
                  for station in stations]
        receptor_output = dict(
            receptor_id=np.array(identifiers),
            receptor_volpct=np.stack([trace.concentration_volpct for trace in traces], axis=1),
            receptor_valid_volume_fraction=np.stack([trace.valid_volume_fraction for trace in traces], axis=1),
        )
        if has_points:
            receptor_output.update(receptor_point_volpct=point_diagnostics[..., 0],
                                   receptor_point_temperature_k=point_diagnostics[..., 1])
        for name, trace in zip(identifiers, traces, strict=True):
            detections[name] = first_detection_window(trace.concentration_volpct, time_bounds)
        if any(value is not None for value in response_times):
            responses = np.full_like(receptor_output["receptor_volpct"], np.nan)
            response_detections = {}
            for column, (name, trace, value) in enumerate(zip(identifiers, traces, response_times, strict=True)):
                if value is not None:
                    responses[:, column] = first_order_response(trace.concentration_volpct, time_bounds, value)
                    response_detections[name] = first_detection_window(responses[:, column], time_bounds)
            receptor_output.update(receptor_response_volpct=responses,
                                   receptor_response_t90_s=[np.nan if v is None else v for v in response_times])
            response_summary["receptor_response_first_4volpct_window_s"] = response_detections
        if probes:
            merged = receptor_output["receptor_volpct"].copy()
            contribution = np.zeros_like(merged)
            occupancy = np.zeros_like(merged)
            adjusted_response = receptor_output.get("receptor_response_volpct")
            if adjusted_response is not None:
                adjusted_response = adjusted_response.copy()
            for column, name in enumerate(identifiers):
                if name in probes:
                    merged[:, column], contribution[:, column], occupancy[:, column] = combine_jet_probe(
                        exposures[name], time_bounds, merged[:, column],
                    )
                    if response_times[column] is not None:
                        adjusted_response[:, column] = first_order_response(merged[:, column], time_bounds,
                                                                             response_times[column])
            receptor_output.update(receptor_with_jet_volpct=merged, receptor_jet_contribution_volpct=contribution,
                                   receptor_jet_time_fraction=occupancy)
            if adjusted_response is not None:
                receptor_output["receptor_with_jet_response_volpct"] = adjusted_response
    bearing = weather.get("grid_x_bearing_deg", 90.)
    coordinates = {"grid_x_bearing_deg": np.asarray(bearing, dtype=float)} if bearing != 90. else {}
    peak_water = peak_concentration = peak_volume = None
    if write_field:
        x, y, z = grid.centers_xyz_m
        diagnosed = np.isfinite(concentration)
        volume_above_4 = np.count_nonzero(concentration >= 4., axis=(1, 2, 3)) * np.prod(grid.spacing_m)
        peak_volume = float(volume_above_4.max())
        if diagnosed.any():
            peak_concentration = float(concentration[diagnosed].max())
            if humidity:
                peak_water = float(moisture_fields["condensed_water_kg_m3"][diagnosed].max())
        archive = dict(h2_volpct_from_mean=concentration, temperature_k=temperature,
                       mixture_density_kg_m3=density, vapor_kg_m3=vapor.astype(np.float32, copy=False),
                       time_bounds_s=time_bounds, solid=solid, x=x, y=y, z=z,
                       volume_above_4volpct_m3=volume_above_4, **moisture_fields, **receptor_output, **coordinates)
    else:
        archive = dict(time_bounds_s=time_bounds, **receptor_output, **coordinates)
        coupling_diagnostics["output_mode"] = output_mode
    write_started = perf_counter()
    _write_field_archive(output, compression, **archive)
    if profile:
        coupling_diagnostics["timings_s"] = dict(
            initialization=transport_started - started - wind_elapsed,
            wind=wind_elapsed,
            transport=diagnostics_started - transport_started,
            diagnostics=write_started - diagnostics_started,
            write=perf_counter() - write_started,
        )
    wind_summary = {}
    if changing_weather:
        wind_summary["wind_period_count"] = len(periods)
        if jet_settings is not None:
            wind_summary["jet_crossflow_reference"] = (
                "spatial_blend" if crossflow_blend is not None else
                "nozzle_observation" if nozzle_wind is not None else
                "each_weather_period" if dynamic_jet else "first_weather_period"
            )
    if bearing != 90.:
        wind_summary["grid_x_bearing_deg"] = float(bearing)
    if spray_diameter is not None:
        coupling_diagnostics["spray"] = dict(diameter_m=spray_diameter, vapor_kg=spray_vapor_mass,
                                             source_cells=spray_records)
    if post_handoff_spray:
        coupling_diagnostics["post_handoff_spray"] = dict(initial_diameter_m=interfacial_diameter,
                                                           air_temperature=spray_air, vapor_kg=spray_vapor_mass,
                                                           latent_cooling_j=(spray_vapor_mass * flash.latent_heat_j_kg
                                                                              if spray_latent else 0.),
                                                           intervals=spray_records)
    uncaptured_mass = schedule.uncaptured_liquid_kg - spray_vapor_mass
    if uncaptured_mass < 0.:
        if not np.isclose(uncaptured_mass, 0., rtol=0., atol=1e-10):
            raise RuntimeError("Vaporized spray mass exceeds the residual liquid")
        uncaptured_mass = 0.
    if jet_travel_time:
        coupling_diagnostics["jet_in_flight_vapor_kg"] = pending_jet_mass
    if capture_at_impact:
        coupling_diagnostics["pool_liquid_arrived_kg"] = captured_liquid.supplied_mass_kg
        coupling_diagnostics["jet_in_flight_liquid_kg"] = pending_pool_liquid
    if not prescribed and pool.film_coefficient_w_m2_k is not None:
        coupling_diagnostics["pool_film_coefficient_w_m2_k"] = pool.film_coefficient_w_m2_k
    return dict(
        flash=None if prescribed else asdict(flash), release_supplied_kg=schedule.supplied_kg,
        jet_handoff=jet_metadata,
        direct_vapor_kg=direct_mass - pending_jet_mass, pool_vapor_kg=pool_mass,
        retained_liquid_kg=schedule.retained_liquid_kg, uncaptured_liquid_kg=uncaptured_mass,
        pool_heat_used_j=schedule.pool_heat_used_j, pool_rain_heat_used_j=schedule.pool_rain_heat_used_j,
        retained_vapor_kg=retained, exited_vapor_kg=exited,
        balance_error_kg=float(schedule.supplied_kg - schedule.retained_liquid_kg
                               - uncaptured_mass - pending_jet_mass - pending_pool_liquid - retained - exited),
        invalid_fluid_samples=int(invalid_count),
        relative_humidity=humidity,
        receptor_first_4volpct_window_s=detections,
        peak_condensed_water_kg_m3=peak_water,
        peak_diagnostic_volpct=peak_concentration,
        peak_volume_above_4volpct_m3=peak_volume,
        **coupling_diagnostics, **wind_summary, **response_summary,
    )
