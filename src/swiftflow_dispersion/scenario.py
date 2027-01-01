"""Run the independent hydrogen source-to-field prototype."""

from collections import defaultdict
from dataclasses import asdict, replace
import errno
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from scipy.ndimage import map_coordinates

from .cryogenic import (
    FlashState, HydrogenSource, PoolSettings, hydrogen_flash, ideal_dry_mixture, partition_release,
    pool_film_coefficient,
)
from .exchange import _latest_preview_members
from .feedback_table import make_feedback_lookup
from .jet import check_clear_centerline, ground_sector_footprint, integrate_gas_jet, source_footprint
from .jet_edge import PARABOLIC_SUPPORT_SCALE
from .jet_receptors import combine_jet_probe, combine_jet_probe_pair, jet_probe_hits
from .jet_droplets import residual_drop_classes
from .jet_wall import impact_sector_samples, impact_spread_radius
from .mixing import neutral_surface_diffusivity
from .moisture import CP_AIR, CP_H2, ideal_moist_mixture
from .particles import run_particles
from .plume import EnthalpyOnly, PlumeCoupling, SpecificColdEnthalpy, run_plume, source_cold_enthalpy
from .pool import PoolSpreading
from .receptors import (
    first_detection_window, first_order_response, point_receptor_stencil, receptor_support_mask,
    sample_box, sample_compact_box,
)
from .source_geometry import box_source_weights
from .spray import delayed_release, droplet_vapor_cells, trace_droplet
from .transport import CartesianGrid, ReleaseHistory, run_face_wind, run_face_wind_history
from .wind import FaceWind, inflow_field, obstacle_wind, prepare_wind_projection, rasterize_boxes, two_height_inflow_field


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
                 horizontal_only=False, footprint_options=None, ambient_temperature_k=None,
                 impact_ambient_density=None, impact_sectors=None):
    check_clear_centerline(handoff, boxes)
    footprint = handoff
    impact_radius = None
    if impact_ambient_density is not None and handoff.ground_impact:
        domain_xy = tuple(n * step for n, step in zip(grid.cells[:2], grid.spacing_m[:2], strict=True))
        impact_radius = impact_spread_radius(handoff, crossflow, impact_ambient_density, domain_xy, boxes)
        thermal = handoff.thermal_radius_m
        if thermal is not None and impact_radius > handoff.radius_m:
            thermal = float(np.sqrt(thermal**2 + impact_radius**2 - handoff.radius_m**2))
        footprint = replace(handoff, radius_m=impact_radius, thermal_radius_m=thermal)
    geometry = dict(footprint_options or {})
    audit = geometry.pop("audit", False)

    def finish(sources):
        if audit:
            metadata["deposited_footprint"] = _jet_footprint_moments(grid, sources, ambient_temperature_k)
        return sources, metadata

    def support(section, radius):
        if impact_sectors is not None:
            offsets, shares, _ = impact_sectors
            ratio = min(1., radius / handoff.radius_m)
            sector_weights, blocked = ground_sector_footprint(
                grid, solid, handoff.position_xyz_m, offsets * ratio, shares, geometry.get("deposition", "cell"))
            if sector_weights:
                return sector_weights, blocked
        return source_footprint(grid, solid, replace(section, radius_m=radius), **geometry)

    weights, clipped = support(footprint, footprint.radius_m)
    metadata = dict(**asdict(replace(handoff, sections=())), clipped_footprint_fraction=float(clipped),
                    injected_cell_count=len(weights))
    metadata.pop("sections")
    if handoff.entrainment_heat_w is None:
        metadata.pop("entrainment_heat_w")
    if handoff.dry_sensible_deficit_w is None:
        metadata.pop("dry_sensible_deficit_w")
    if impact_radius is not None:
        metadata["ground_impact_spread_radius_m"] = float(impact_radius)
    if impact_sectors is not None:
        offsets, shares, times = impact_sectors
        metadata["ground_impact_sector_radius_rms_m"] = float(np.sqrt(np.dot(shares, np.sum(offsets**2, axis=1))))
        metadata["ground_impact_sector_mean_transit_s"] = float(np.dot(shares, times))
    if handoff.radial_zones is None:
        metadata.pop("radial_zones")
    if handoff.wall_section_ground_z_m is None:
        metadata.pop("wall_section_ground_z_m")
    if handoff.edge_cold_shape_fraction is None:
        metadata.pop("edge_cold_shape_fraction")
    if handoff.ground_attached and geometry.get("ground_aspect_ratio", 1.) != 1.:
        metadata["ground_footprint_stretch_xy"] = float(np.sqrt(geometry["ground_aspect_ratio"]))
        metadata["ground_footprint_preserve_height"] = geometry.get("ground_preserve_height", False)
        metadata["ground_footprint_lateral_profile"] = geometry.get("ground_lateral_profile", "uniform")
    thermal_radius = handoff.thermal_radius_m
    if thermal_radius is None:
        metadata.pop("thermal_radius_m")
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
    if handoff.edge_cold_shape_fraction is not None:
        options = {**geometry, "flux_profile": "parabolic"}
        vapor, clipped_vapor = source_footprint(
            grid, solid, replace(handoff, radius_m=handoff.radius_m * PARABOLIC_SUPPORT_SCALE), **options,
        )
        metadata.update(injected_cell_count=len(vapor), clipped_footprint_fraction=float(clipped_vapor))
        cold = source_cold_enthalpy(temperature, ambient_temperature_k)
        if not cold:
            return finish(_weighted_sources(vapor, history, temperature, impulse))
        thermal = replace(handoff, radius_m=(thermal_radius or handoff.radius_m) * PARABOLIC_SUPPORT_SCALE)
        shaped_cold, thermal_clipped = source_footprint(grid, solid, thermal, **options)
        sources = _weighted_sources(vapor, history, SpecificColdEnthalpy(0.), impulse)
        share = handoff.edge_cold_shape_fraction
        if share:
            sources.extend(_weighted_sources(shaped_cold, history, EnthalpyOnly(cold * share)))
        if share < 1.:
            uniform_cold, _ = source_footprint(grid, solid, thermal, **{**options, "flux_profile": "uniform"})
            sources.extend(_weighted_sources(uniform_cold, history, EnthalpyOnly(cold * (1. - share))))
        metadata.update(clipped_thermal_footprint_fraction=float(thermal_clipped),
                        thermal_injected_cell_count=len(shaped_cold))
        return finish(sources)
    if handoff.radial_zones is not None:
        zones = handoff.radial_zones
        options = {**geometry, "flux_profile": "uniform"}

        def partition(radius, core_share):
            core, core_clipped = source_footprint(
                grid, solid, replace(handoff, radius_m=radius * zones.core_radius_fraction), **options,
            )
            annulus, annulus_clipped = source_footprint(
                grid, solid, replace(handoff, radius_m=radius),
                inner_radius_fraction=zones.core_radius_fraction, **options,
            )
            combined = {}
            for part, share in ((core, core_share), (annulus, 1. - core_share)):
                for cell, amount in part:
                    combined[cell] = combined.get(cell, 0.) + share * amount
            return tuple(sorted(combined.items())), core_share * core_clipped + (1. - core_share) * annulus_clipped

        vapor_weights, vapor_clipped = partition(handoff.radius_m, zones.core_vapor_share)
        metadata.update(injected_cell_count=len(vapor_weights), clipped_footprint_fraction=vapor_clipped)
        cold = source_cold_enthalpy(temperature, ambient_temperature_k)
        if not cold:
            return _weighted_sources(vapor_weights, history, temperature, impulse), metadata
        cold_weights, cold_clipped = partition(thermal_radius or handoff.radius_m, zones.core_cold_share)
        metadata.update(clipped_thermal_footprint_fraction=cold_clipped,
                        thermal_injected_cell_count=len(cold_weights))
        sources = _weighted_sources(vapor_weights, history, SpecificColdEnthalpy(0.), impulse)
        sources.extend(_weighted_sources(cold_weights, history, EnthalpyOnly(cold)))
        return finish(sources)
    thermal_radius = footprint.thermal_radius_m
    if thermal_radius is None or thermal_radius == footprint.radius_m:
        return finish(_weighted_sources(weights, history, temperature, impulse))
    thermal_weights, thermal_clipped = support(footprint, thermal_radius)
    metadata.update(clipped_thermal_footprint_fraction=float(thermal_clipped),
                    thermal_injected_cell_count=len(thermal_weights))
    if thermal_weights == weights:
        return finish(_weighted_sources(weights, history, temperature, impulse))
    cold = source_cold_enthalpy(temperature, ambient_temperature_k)
    if not cold:
        return finish(_weighted_sources(weights, history, temperature, impulse))
    sources = _weighted_sources(weights, history, SpecificColdEnthalpy(0.), impulse)
    sources.extend(_weighted_sources(thermal_weights, history, EnthalpyOnly(cold)))
    return finish(sources)


def _jet_footprint_moments(grid, sources, ambient_temperature_k):
    """Summarize the actual gridded vapor and cold terms, before transport."""
    cells = np.asarray([cell for cell, *_ in sources])
    centres = (cells + .5) * grid.spacing_m
    reference_mass = np.array([history.supplied_mass_kg for _, history, *_ in sources])
    phases = [thermal for _, _, thermal, *_ in sources]
    vapor = reference_mass * [not isinstance(thermal, EnthalpyOnly) for thermal in phases]
    deficit = reference_mass * [source_cold_enthalpy(thermal, ambient_temperature_k) for thermal in phases]

    def summarize(weights):
        total = float(weights.sum())
        if not total:
            return {"total": 0.}
        centre = np.average(centres, axis=0, weights=weights)
        variance = np.average((centres - centre)**2, axis=0, weights=weights)
        return dict(total=total, centroid_xyz_m=centre.tolist(), sigma_xyz_m=np.sqrt(variance).tolist(),
                    first_layer_fraction=float(weights[cells[:, 2] == 0].sum() / total))

    return dict(vapor_kg=summarize(vapor), cold_deficit_j=summarize(deficit))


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
            for start, end, rate in zip(history.edges_s[:-1], history.edges_s[1:],
                                        history.rates_kg_s, strict=True):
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
                                use_momentum=False, liquid_capture_fraction=0., footprint_options=None,
                                ambient_temperature_k=None, record_liquid_only=False, audit_liquid_only=False,
                                join_probe_sections=False,
                                taper_probes=False, smooth_probe_handoff=False, impact_ambient_density=None,
                                sector_ambient_density=None, sector_transit_delay=False,
                                transfer_vertical_momentum=False):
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
    domain_xy = tuple(n * step for n, step in zip(grid.cells[:2], grid.spacing_m[:2], strict=True))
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
            hits = jet_probe_hits(handoff.sections, probes.values(), include_temperature=True,
                                  join_continuous_sections=join_probe_sections, include_radial_weight=taper_probes,
                                  smooth_handoff=smooth_probe_handoff)
            for name, hit in zip(exposures, hits, strict=True):
                if hit is not None:
                    elapsed, concentration, jet_temperature, *radial_weight = hit
                    exposures[name].append((lo + elapsed, hi + elapsed, concentration, jet_temperature, *radial_weight))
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
            if record_liquid_only or audit_liquid_only:
                liquid_record = asdict(replace(handoff, sections=()))
                liquid_record.pop("sections")
                if handoff.dry_sensible_deficit_w is None:
                    liquid_record.pop("dry_sensible_deficit_w")
                if handoff.entrainment_heat_w is None:
                    liquid_record.pop("entrainment_heat_w")
                if not record_liquid_only:
                    liquid_record["audit_only"] = True
                records.append(dict(liquid_record, feed_start_s=float(lo), feed_end_s=float(hi),
                                    inlet_flash_vapor_mass_fraction=(inlet_flash.vapor_mass_fraction
                                                                     if inlet_flash is not None else 0.)))
            continue
        if phase_ambient_k is not None:
            thermal_gap = max(0., phase_ambient_k - handoff.temperature_k)
            if handoff.dry_sensible_deficit_w is not None:
                cold_rate = handoff.dry_sensible_deficit_w
            elif handoff.moist_air_enthalpy_deficit_w is None:
                sensible_capacity = vapor_rate * CP_H2 + handoff.entrained_air_kg_s * CP_AIR
                cold_rate = sensible_capacity * thermal_gap
            else:
                cold_rate = vapor_rate * CP_H2 * thermal_gap + handoff.moist_air_enthalpy_deficit_w
            thermal = SpecificColdEnthalpy(cold_rate / vapor_rate)
        else:
            thermal = inlet_k
        sectors = (impact_sector_samples(handoff, crossflow, sector_ambient_density, domain_xy, boxes)
                   if sector_ambient_density is not None and handoff.ground_impact else None)
        delay = handoff.travel_time_s
        if sectors is not None and sector_transit_delay:
            delay += float(np.dot(sectors[1], sectors[2]))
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
            horizontal_only=(not transfer_vertical_momentum or handoff.ground_impact
                             or handoff.ground_attached), footprint_options=footprint_options,
            ambient_temperature_k=ambient_temperature_k, impact_ambient_density=impact_ambient_density,
            impact_sectors=sectors,
        )
        if use_momentum:
            metadata["impulse_interval_edges_s"] = interval.edges_s
        if sectors is not None and sector_transit_delay:
            metadata["gas_arrival_delay_s"] = delay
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
                         liquid_density, ambient_k, pressure, duration, *, air_temperature, latent_feedback,
                         collection=None, droplet_sigma=1., vapor_deposition="cell",
                         entrainment_coefficient=None, carrier_air_field=None, audit=False):
    """Continue the residual liquid at each time-dependent handoff."""
    if carrier_air_field is not None and air_temperature != "handoff":
        raise ValueError("A prescribed carrier field requires the handoff temperature at droplet entry")
    sources, records = [], []
    audit_partition = audit or droplet_sigma != 1.
    liquid_events = defaultdict(float)
    awaiting_contact = 0.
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
        remaining_fraction = min(1., remaining / initial_liquid)
        if droplet_sigma == 1.:
            classes = ((initial_diameter_m * remaining_fraction**(1. / 3.), 1.),)
        else:
            classes = residual_drop_classes(initial_diameter_m, droplet_sigma, remaining_fraction)
        position = np.asarray(row["position_xyz_m"], dtype=float)
        if row["ground_attached"]:
            # Centroid of the same-area semicircular jet above the ground.
            position[2] += 4. * np.sqrt(2.) * row["radius_m"] / (3. * np.pi)
        ground_at_launch = position[2] <= 0. and collection is None and droplet_sigma == 1.
        if ground_at_launch and not audit:
            continue
        air_k = ambient_k if air_temperature == "ambient" else row["temperature_k"]
        cold_launch = air_k <= flash.saturation_temperature_k and position[2] > 0.
        lo, hi, age = row["feed_start_s"], row["feed_end_s"], row["travel_time_s"]
        field = periods[min(np.searchsorted(ends, (lo + hi) / 2. + age, side="right"), len(ends) - 1)][1]
        wind = _jet_wind_at(field, grid, None, position)
        velocity = row["speed_m_s"] * np.asarray(row["direction_xyz"])
        mixing = None
        if air_temperature == "entraining":
            air_k = float(np.clip(air_k, flash.saturation_temperature_k, ambient_k))
            thermal_radius = row.get("thermal_radius_m") or row["radius_m"]
            mixing = (ambient_k, thermal_radius, entrainment_coefficient)
            cold_launch = cold_launch and not np.any(velocity != wind)
        if cold_launch and not audit_partition:
            continue
        can_trace = not (cold_launch or ground_at_launch or row.get("audit_only", False))
        air_probe, probe_minimum_k = None, None
        if carrier_air_field is not None and can_trace:
            air_probe, probe_minimum_k = carrier_air_field((lo+hi)/2+age, position, air_k)
        for diameter, share in classes:
            liquid_rate = row["hydrogen_kg_s"] * remaining * share
            history = ReleaseHistory((lo, hi), (liquid_rate,))
            flight = (None if not can_trace else trace_droplet(
                grid, solid, position, velocity, wind, diameter_m=diameter, liquid_density=liquid_density,
                saturation_k=flash.saturation_temperature_k, air_k=air_k, pressure_pa=pressure,
                latent_heat=flash.latent_heat_j_kg, vapor_deposition=vapor_deposition, air_mixing=mixing,
                air_probe=air_probe, air_probe_minimum_k=probe_minimum_k,
            ))
            emitted = 0.
            potential_vapor = 0.
            if flight is not None:
                for cell, fraction, extra_s in flight.vapor_cells:
                    arrival = delayed_release(history, (liquid_rate * fraction,), age + extra_s, duration)
                    potential_vapor += history.supplied_mass_kg * fraction
                    if arrival is not None:
                        sources.append((cell, arrival, source_thermal))
                        emitted += arrival.supplied_mass_kg
            caught = 0.
            ground = history.supplied_mass_kg if ground_at_launch else 0.
            if flight is not None and flight.ground_xy_m is not None:
                ground = history.supplied_mass_kg * flight.ground_fraction
                if collection is not None:
                    center, area, fraction = collection
                    if np.pi * np.sum((np.asarray(flight.ground_xy_m) - center)**2) <= area:
                        rate = liquid_rate * flight.ground_fraction * fraction
                        arrival = delayed_release(history, (rate,), age + flight.ground_time_s, duration)
                        if arrival is not None:
                            begin, finish = arrival.edges_s
                            liquid_events[begin] += rate
                            liquid_events[finish] -= rate
                            caught = arrival.supplied_mass_kg
                        awaiting_contact += max(0., (hi - lo) * rate - caught)
            if emitted > 0. or caught > 0. or audit_partition:
                record = dict(feed_start_s=lo, feed_end_s=hi, launch_xyz_m=position.tolist(),
                              diameter_m=float(diameter), liquid_kg=history.supplied_mass_kg,
                              local_air_temperature_k=float(air_k), vapor_kg=emitted)
                if collection is not None:
                    record.update(ground_arrived_kg=caught, ground_xy_m=None if flight is None else flight.ground_xy_m)
                if audit_partition:
                    record.update(
                        air_vapor_after_window_kg=max(0., potential_vapor - emitted),
                        ground_intercept_kg=ground,
                        unresolved_liquid_kg=max(0., history.supplied_mass_kg - potential_vapor - ground),
                    )
                records.append(record)
    edges = tuple(sorted(liquid_events)) or (0.,)
    rates = np.maximum(0., np.cumsum([liquid_events[t] for t in edges[:-1]]))
    return sources, records, ReleaseHistory(edges, tuple(rates)), awaiting_contact


def _weather_periods(grid, solid, boxes, weather, duration, neutral_mixing, *, wind_plan=None, reuse_projection=True):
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
    measured_residual = weather.get("horizontal_residual_diffusivity_at_reference_m2_s")
    vertical_schmidt = weather.get("vertical_scalar_schmidt")
    lower_turn = weather.get("extrapolate_lower_wind_turn", False)
    if (horizontal is not None or measured_residual is not None) and not neutral_mixing:
        raise ValueError("A horizontal diffusivity at reference height requires neutral_mixing")
    if vertical_schmidt is not None and (
            not neutral_mixing or type(vertical_schmidt) not in (int, float)
            or not np.isfinite(vertical_schmidt) or vertical_schmidt <= 0.):
        raise ValueError("vertical_scalar_schmidt requires neutral_mixing and a positive number")
    fields = {}
    periods = []
    stratified = not boxes and not solid.any()
    wake_model = weather.get("wake_model", "deficit")
    reuse_speed = weather.get("reuse_speed_projection", False)
    by_direction = {}
    reusable = not stratified
    if not reusable and wind_plan is not None:
        raise ValueError("A reusable wind plan requires a nonstratified wind field")
    if reusable and wind_plan is None and reuse_projection and len(blocks) > 1:
        wind_plan = prepare_wind_projection(grid, solid)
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
            speed_only = reuse_speed and not stratified and not linear_projection and low is None
            if low is None:
                ambient, along = inflow_field(grid, speed, direction, height, roughness,
                                              profile_only=stratified or linear_projection or speed_only)
                mixing_height, mixing_speed = height, speed
            else:
                ambient, along = two_height_inflow_field(grid, low, (height, speed, direction), roughness,
                                                        profile_only=stratified, lower_turn=lower_turn)
                mixing_height, mixing_speed = low[:2]
            if linear_projection:
                if projected_basis is None:
                    basis = [inflow_field(grid, 1., angle, height, roughness) for angle in (270., 180.)]
                    projected_basis = [obstacle_wind(grid, solid, profile, bearing, boxes, wake_model=wake_model,
                                                     plan=wind_plan)
                                       for profile, bearing in basis]
                a, b = projected_basis
                u, v = speed * along[:2]
                wind = FaceWind(u * a.u + v * b.u, u * a.v + v * b.v, u * a.w + v * b.w)
            elif speed_only:
                # At fixed direction a single log profile and all built-in wake seeds
                # scale with speed. Mobility depends on the wake shape, not its speed.
                if direction not in by_direction:
                    unit, _ = inflow_field(grid, 1., direction, height, roughness)
                    by_direction[direction] = obstacle_wind(grid, solid, unit, along, boxes,
                                                            wake_model=wake_model, plan=wind_plan)
                basis = by_direction[direction]
                wind = FaceWind(speed * basis.u, speed * basis.v, speed * basis.w, basis.geometry)
            else:
                wind = obstacle_wind(grid, solid, ambient, along, boxes,
                                     wake_model=wake_model, stratified=stratified, plan=wind_plan)
            mixing = (
                neutral_surface_diffusivity(grid, mixing_speed, mixing_height, roughness,
                                            horizontal_at_reference=horizontal, compact_horizontal=True)
                if neutral_mixing else None
            )
            if vertical_schmidt is not None:
                mixing = mixing[0], mixing[1], mixing[2] / vertical_schmidt
            if measured_residual is not None:
                extra = np.asarray(measured_residual, dtype=float)
                if extra.shape != (2,) or not np.isfinite(extra).all() or (extra < 0.).any():
                    raise ValueError("Expected two nonnegative residual diffusivities")
                scale = (grid.centers_xyz_m[2] / mixing_height)[:, None, None]
                mixing = (mixing[0] + extra[0] * scale, mixing[1] + extra[1] * scale, mixing[2])
            fields[key] = wind, mixing
        periods.append((block["end_s"], *fields[key]))
    return periods


def _mean_advection_periods(periods):
    """Average face fluxes in time while retaining interval scalar diffusivities."""
    duration = periods[-1][0]
    previous = 0.
    components = [np.zeros_like(getattr(periods[0][1], axis)) for axis in "uvw"]
    for end, wind, _ in periods:
        weight = (end - previous) / duration
        for axis, component in zip("uvw", components, strict=True):
            component += weight * getattr(wind, axis)
        previous = end
    mean = FaceWind(*components, geometry=periods[0][1].geometry)
    return [(end, mean, mixing) for end, _, mixing in periods]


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
    """Publish a complete NPZ without overwriting a previous result."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), output)
    with TemporaryDirectory(dir=output.parent, prefix=".swiftflow-npz-") as directory:
        staged = Path(directory) / "field.npz"
        with staged.open("xb") as stream:
            if compression == 6:
                np.savez_compressed(stream, **fields)
            else:
                method = ZIP_DEFLATED if compression else ZIP_STORED
                with ZipFile(stream, "w", compression=method, compresslevel=compression) as archive:
                    for name, values in fields.items():
                        with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                            np.lib.format.write_array(member, np.asarray(values), allow_pickle=False)
        # Windows rename is exclusive. On POSIX, rename may replace an existing
        # result, so link the closed file and let the staging directory remove its entry.
        if os.name == "nt":
            staged.rename(output)
        else:
            os.link(staged, output)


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


def run_hydrogen_case(case, output, *, profile=False, wind_plan=None, reuse_projection=True, prepared_wind=None):
    """Read explicit vapor/pool source locations and write diagnostic fields."""
    if "refinement" in case:
        from .refined_scenario import run_refined_case

        if wind_plan is not None or prepared_wind is not None:
            raise ValueError("Refined transport builds its own projected wind history")
        return run_refined_case(case, output, profile=profile)
    started = perf_counter()
    compression = case.get("output_compression_level", 6)
    if type(compression) is not int or not 0 <= compression <= 9:
        raise ValueError("output_compression_level must be an integer in [0, 9]")
    stations = case.get("receptors", [])
    output_mode = case.get("output_mode", "field")
    if output_mode not in ("field", "receptors", "latest") or (output_mode == "receptors" and not stations):
        raise ValueError("output_mode must be field, receptors or latest; receptor output requires sensors")
    write_field = output_mode == "field"
    write_latest = output_mode == "latest"
    include_latest = case.get("include_latest_frame", False)
    if type(include_latest) is not bool or (include_latest and not write_field):
        raise ValueError("include_latest_frame must be a Boolean and requires field output when enabled")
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
    if prepared_wind is None:
        periods = _weather_periods(grid, solid, boxes, weather, duration, case.get("neutral_mixing", False),
                                   wind_plan=wind_plan, reuse_projection=reuse_projection)
    else:
        if wind_plan is not None:
            raise ValueError("A prepared wind already supplies the projected face fluxes")
        field, mixing = prepared_wind.for_case(case)
        periods = [(duration, field, mixing)]
    _, field, mixing = periods[0]
    changing_weather = weather.get("periods") is not None
    mean_jet_crossflow = case.get("mean_jet_crossflow", False)
    mean_transport_advection = case.get("mean_transport_advection", False)
    if type(mean_jet_crossflow) is not bool or type(mean_transport_advection) is not bool:
        raise ValueError("Mean wind diagnostics require Boolean settings")
    if (mean_jet_crossflow or mean_transport_advection) and not changing_weather:
        raise ValueError("Mean wind diagnostics require wind periods")
    averaged = _mean_advection_periods(periods) if mean_jet_crossflow or mean_transport_advection else periods
    jet_periods = averaged if mean_jet_crossflow else periods
    transport_periods = averaged if mean_transport_advection else periods
    wind_elapsed = perf_counter() - wind_started
    source = case["source"]
    history = ReleaseHistory(tuple(source["times_s"]), tuple(source["rates_kg_s"]))
    ambient_k, pressure = ambient["temperature_k"], ambient["pressure_pa"]
    mode = source.get("mode", "cryogenic_feed")
    pool_options = {}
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
        substrate = pool_config.get("substrate")
        if substrate is None:
            effusivity = pool_config["effusivity"]
        else:
            conductivity = substrate["conductivity_w_m_k"]
            diffusivity = substrate["diffusivity_m2_s"]
            if not np.isfinite([conductivity, diffusivity]).all() or min(conductivity, diffusivity) <= 0.:
                raise ValueError("Pool substrate conductivity and diffusivity must be finite and positive")
            effusivity = conductivity / np.sqrt(diffusivity)
        if "spreading" in pool_config:
            from CoolProp.CoolProp import PropsSI

            pool_options = dict(spreading=PoolSpreading(**pool_config["spreading"]),
                                liquid_density_kg_m3=PropsSI("Dmass", "P", pressure, "Q", 0.,
                                                            source.get("fluid", "Hydrogen")))
        heat_transfer = pool_config.get("heat_transfer_model", "conduction")
        if heat_transfer not in ("conduction", "stable_film"):
            raise ValueError("Pool heat_transfer_model must be conduction or stable_film")
        film_coefficient = (pool_film_coefficient(flash, pressure, pool_config["ground_temperature_k"],
                                                 source.get("fluid", "Hydrogen"))
                            if heat_transfer == "stable_film" else None)
        pool = PoolSettings(pool_config["area_m2"], effusivity,
                            pool_config["ground_temperature_k"], pool_config["capture_fraction"],
                            rainfall_mm_h=pool_config.get("rainfall_mm_h", 0.),
                            rain_temperature_k=pool_config.get("rain_temperature_k", ambient_k),
                            film_coefficient_w_m2_k=film_coefficient,
                            plate_areal_heat_capacity_j_m2_k=pool_config.get("plate_areal_heat_capacity_j_m2_k"),
                            plate_back_coefficient_w_m2_k=pool_config.get("plate_back_coefficient_w_m2_k", 0.))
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
    thermal_lewis = jet_settings.get("thermal_lewis_number", 1.) if jet_settings is not None else 1.
    entrainment_heating = jet_settings.get("entrainment_heating", False) if jet_settings is not None else False
    if thermal_lewis != 1. and case.get("particle_transport") is not None:
        raise ValueError("Separate jet thermal footprints require grid transport")
    footprint_options = (dict(flux_profile=jet_settings.get("handoff_flux_profile", "uniform"),
                              deposition=jet_settings.get("handoff_deposition", "cell"),
                              radial_samples=jet_settings.get("handoff_radial_samples", 8),
                              angular_samples=jet_settings.get("handoff_angular_samples", 32),
                              ground_aspect_ratio=jet_settings.get("handoff_ground_aspect_ratio", 1.),
                              ground_preserve_height=jet_settings.get("handoff_ground_preserve_height", False),
                              ground_lateral_profile=jet_settings.get("handoff_ground_lateral_profile", "uniform"),
                              audit=jet_settings.get("audit_handoff_footprint", False))
                         if jet_settings is not None else None)
    direct_support = source.get("vapor_support")
    pool_support = pool_config.get("vapor_support")
    if jet_settings is not None and direct_support is not None:
        raise ValueError("Supply either a jet handoff or a prescribed direct vapor support")
    evaporate = jet_settings is not None and jet_settings.get("evaporate_liquid", False)
    spray_diameter = jet_settings.get("spray_diameter_m") if jet_settings is not None else None
    post_handoff_spray = jet_settings is not None and jet_settings.get("post_handoff_spray", False)
    spray_audit = jet_settings.get("post_handoff_spray_audit", False) if jet_settings else False
    if type(spray_audit) is not bool or (spray_audit and not post_handoff_spray):
        raise ValueError("Spray mass auditing requires post-handoff spray")
    spray_collect = jet_settings is not None and jet_settings.get("post_handoff_spray_collect_ground", False)
    if spray_collect and (not post_handoff_spray or prescribed or pool.area_m2 <= 0. or pool.capture_fraction <= 0.):
        raise ValueError("Spray ground collection requires post-handoff spray and a pool with positive area and capture")
    spray_air = jet_settings.get("post_handoff_spray_air_temperature", "ambient") if jet_settings else "ambient"
    spray_latent = jet_settings.get("post_handoff_spray_latent_feedback", False) if jet_settings else False
    spray_deposition = jet_settings.get("post_handoff_spray_deposition", "cell") if jet_settings else "cell"
    if spray_deposition not in ("cell", "vertical_linear", "x_linear") or (not post_handoff_spray and spray_deposition != "cell"):
        raise ValueError("Spray vapor deposition requires a valid post-handoff spray setting")
    if type(spray_latent) is not bool or (spray_latent and not post_handoff_spray):
        raise ValueError("Latent cooling requires post-handoff spray")
    if spray_air not in ("ambient", "handoff", "entraining") or (not post_handoff_spray and spray_air != "ambient"):
        raise ValueError("Spray air temperature must be ambient, handoff or entraining, with spray enabled")
    dynamic_jet = jet_settings is not None and jet_settings.get("time_dependent_handoff", False)
    premixed_air_ratio = jet_settings.get("initial_air_to_hydrogen_mass_ratio", 0.) if jet_settings else 0.
    if mean_jet_crossflow and not dynamic_jet:
        raise ValueError("Mean jet crossflow requires a time-dependent jet")
    transfer_vertical_momentum = jet_settings.get("transfer_vertical_momentum", False) if jet_settings else False
    if type(transfer_vertical_momentum) is not bool:
        raise ValueError("transfer_vertical_momentum must be a Boolean")
    if transfer_vertical_momentum and (not dynamic_jet or not coupling.momentum_decay_s):
        raise ValueError("Vertical jet momentum transfer requires dynamic handoff and grid momentum transport")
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
    join_probe_sections = jet_settings.get("join_continuous_probe_sections", False) if jet_settings else False
    taper_probes = jet_settings.get("taper_probe_edge", False) if jet_settings else False
    smooth_probe_handoff = jet_settings.get("smooth_probe_handoff", False) if jet_settings else False
    if type(smooth_probe_handoff) is not bool:
        raise ValueError("smooth_probe_handoff must be a Boolean")
    if type(taper_probes) is not bool:
        raise ValueError("taper_probe_edge must be a Boolean")
    if type(join_probe_sections) is not bool:
        raise ValueError("join_continuous_probe_sections must be a Boolean")
    integral_buoyancy = jet_settings is not None and jet_settings.get("integral_buoyancy", False)
    retain_ground_jet = jet_settings is not None and jet_settings.get("retain_ground_jet", False)
    moist_jet = jet_settings is not None and jet_settings.get("moist_entrainment", False)
    if moist_jet and not (dynamic_jet and evaporate):
        raise ValueError("Moist entrainment requires a dynamic evaporating jet with conserved enthalpy")
    jet_sensible_enthalpy = jet_settings.get("temperature_dependent_hydrogen_enthalpy", False) if jet_settings else False
    if type(jet_sensible_enthalpy) is not bool or (jet_sensible_enthalpy and (
            not dynamic_jet or not evaporate or moist_jet or post_handoff_spray)):
        raise ValueError("Temperature-dependent hydrogen enthalpy requires dry dynamic evaporation")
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
    coupled_droplets = jet_settings.get("couple_droplet_entrainment", False) if jet_settings else False
    droplet_sigma = jet_settings.get("droplet_geometric_sigma", 1.) if jet_settings else 1.
    if type(droplet_sigma) not in (int, float) or not 1. <= droplet_sigma <= 3. or (
            droplet_sigma != 1. and (interfacial_diameter is None or coupled_droplets)):
        raise ValueError("Droplet geometric sigma requires co-moving evaporation")
    if type(coupled_droplets) is not bool or (coupled_droplets and (not dynamic_jet or interfacial_diameter is None)):
        raise ValueError("couple_droplet_entrainment requires a Boolean and a dynamic finite-rate droplet jet")
    radial_two_zone = jet_settings.get("radial_two_zone", False) if jet_settings else False
    if type(radial_two_zone) is not bool or (radial_two_zone and
            (not dynamic_jet or moist_jet or footprint_options["flux_profile"] != "uniform")):
        raise ValueError("radial_two_zone needs a dry dynamic jet and a uniform input footprint")
    edge_mixing = jet_settings.get("edge_mixing", False) if jet_settings else False
    if type(edge_mixing) is not bool or (edge_mixing and (
            not dynamic_jet or moist_jet or footprint_options["flux_profile"] != "uniform"
            or jet_settings.get("wall_section") is None)):
        raise ValueError("edge_mixing requires a dynamic dry wall section and a uniform input footprint")
    impact_spreading = jet_settings.get("ground_impact_spreading", False) if jet_settings else False
    sector_spreading = jet_settings.get("ground_impact_sectors", False) if jet_settings else False
    sector_transit = jet_settings.get("ground_impact_sector_transit", False) if jet_settings else False
    if any(type(value) is not bool for value in (impact_spreading, sector_spreading, sector_transit)):
        raise ValueError("Ground impact options must be Boolean")
    if (impact_spreading and sector_spreading) or (sector_transit and not sector_spreading):
        raise ValueError("Ground impact sectors replace radial spreading and are required for sector transit")
    if (impact_spreading or sector_spreading) and (
            not dynamic_jet or retain_ground_jet or radial_two_zone or edge_mixing
            or (impact_spreading and coupling.momentum_decay_s)):
        raise ValueError("Ground impact spreading needs a dynamic handoff without other wall or momentum closures")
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
    capture_at_impact = pool.capture_fraction if dynamic_jet and evaporate and not spray_collect else 0.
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
            if not isinstance(item, dict) or set(item) not in (
                    {"pressure_pa", "temperature_k"}, {"pressure_pa", "enthalpy_j_kg"}):
                raise ValueError(
                    "Flash inlet states require pressure_pa and either temperature_k or enthalpy_j_kg, "
                    "or null for the default")
            if "enthalpy_j_kg" in item and item["enthalpy_j_kg"] is None:
                raise ValueError("Interval inlet enthalpy must be numeric")
            state = hydrogen_flash(item["pressure_pa"], item.get("temperature_k"), pressure,
                                   fluid=source.get("fluid", "Hydrogen"),
                                   expansion=source.get("expansion", "isenthalpic"),
                                   upstream_enthalpy_j_kg=item.get("enthalpy_j_kg"))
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
                couple_droplet_entrainment=coupled_droplets and state.vapor_mass_fraction < 1.,
                radial_two_zone=radial_two_zone,
                wall_section=jet_settings.get("wall_section"),
                edge_mixing=edge_mixing,
                integral_buoyancy=integral_buoyancy,
                retain_ground_jet=retain_ground_jet,
                ground_heat_w_m2_k=jet_ground_heat, ground_temperature_k=jet_settings.get("ground_temperature_k"),
                ground_drag_roughness_m=jet_settings.get("ground_drag_roughness_m", 0.),
                finite_ground_contact=jet_settings.get("finite_ground_contact", False),
                projected_crossflow_entrainment=jet_settings.get("projected_crossflow_entrainment", False),
                relative_humidity=humidity if moist_jet else 0.,
                thermal_lewis_number=thermal_lewis,
                handoff_at_neutral_buoyancy=jet_settings.get("handoff_at_neutral_buoyancy", False),
                crossflow_roughness_m=(weather["roughness_m"]
                                      if jet_settings.get("height_resolved_crossflow", False) else None),
                arc_wind_roughness_m=(weather["roughness_m"]
                                      if jet_settings.get("arc_wind_intake", False) else None),
                audit_entrainment=jet_settings.get("audit_entrainment", False),
                record_sections=bool(probes) or jet_settings.get("audit_entrainment", False),
                crossflow_blend_xy_m=crossflow_blend,
                entrainment_heating=entrainment_heating,
                initial_air_to_hydrogen_mass_ratio=premixed_air_ratio,
                hydrogen_enthalpy_fluid=source.get("fluid", "Hydrogen") if jet_sensible_enthalpy else None,
                entrainment_momentum=jet_settings.get("entrainment_momentum"),
                droplet_geometric_sigma=droplet_sigma if state.vapor_mass_fraction < 1. else 1.,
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
                    ambient_temperature_k=ambient_k,
                )
                direct_sources.extend(sources)
            else:
                check_clear_centerline(state, boxes)
                metadata = asdict(state)
                metadata.pop("sections")
                metadata.pop("dry_sensible_deficit_w")
                if state.entrainment_heat_w is None:
                    metadata.pop("entrainment_heat_w")
                if state.thermal_radius_m is None:
                    metadata.pop("thermal_radius_m")
            records.append(metadata)
        if records:
            jet_metadata = dict(states=records, vapor_fraction_by_feed_interval=fractions)

    if not prescribed and not (capture_at_impact or spray_collect):
        schedule = partition_release(history, flash, pool, duration, case["max_step_s"],
                                     vapor_fractions=fractions, **pool_options)
    if dynamic_jet:
        feed = history if evaporate else schedule.direct_vapor
        (direct_sources, jet_metadata, pending_jet_mass, vapor_history, exposures,
         captured_liquid, pending_pool_liquid) = _time_dependent_jet_sources(
            grid, solid, boxes, direct_cell, jet_periods, feed, flash.vapor_temperature_k, integrate,
            duration, evolving_flight_weather=evolving_flight_weather, departure_interval_s=departure_interval,
            temperatures=source["temperature_k_by_interval"] if prescribed_jet else None, speeds=speed_history,
            directions=direction_history,
            nozzle_wind=nozzle_wind,
            phase_ambient_k=ambient_k if evaporate or entrainment_heating or premixed_air_ratio else None,
            nozzle_position=nozzle_position, flash_states=flash_history, probes=probes,
            spatial_crossflow=crossflow_blend is not None, use_momentum=bool(coupling.momentum_decay_s),
            liquid_capture_fraction=capture_at_impact, footprint_options=footprint_options,
            ambient_temperature_k=ambient_k,
            record_liquid_only=spray_collect or (post_handoff_spray and droplet_sigma != 1.),
            audit_liquid_only=spray_audit,
            join_probe_sections=join_probe_sections, taper_probes=taper_probes,
            smooth_probe_handoff=smooth_probe_handoff,
            impact_ambient_density=pressure / (287.05 * ambient_k) if impact_spreading else None,
            sector_ambient_density=pressure / (287.05 * ambient_k) if sector_spreading else None,
            sector_transit_delay=sector_transit,
            transfer_vertical_momentum=transfer_vertical_momentum,
        )
        if post_handoff_spray:
            collection = ((np.asarray(pool_config["vapor_xyz_m"][:2]), pool.area_m2, pool.capture_fraction)
                          if spray_collect else None)
            spray_sources, spray_records, ground_arrivals, awaiting_contact = _track_handoff_spray(
                grid, solid, jet_periods, jet_metadata, flash, interfacial_diameter,
                phase_options["liquid_density_kg_m3"], ambient_k, pressure, duration,
                air_temperature=spray_air, latent_feedback=spray_latent, collection=collection,
                droplet_sigma=droplet_sigma, vapor_deposition=spray_deposition,
                entrainment_coefficient=jet_settings["entrainment_coefficient"],
                audit=spray_audit,
            )
            spray_vapor_mass = sum(series.supplied_mass_kg for _, series, _ in spray_sources)
            direct_sources = _combine_jet_sources([*direct_sources, *spray_sources])
            if spray_collect:
                captured_liquid, pending_pool_liquid = ground_arrivals, awaiting_contact
        if capture_at_impact or spray_collect:
            schedule = partition_release(captured_liquid, replace(flash, vapor_mass_fraction=0.),
                                         replace(pool, capture_fraction=1.), duration, case["max_step_s"], **pool_options)
        if evaporate:
            schedule = replace(schedule, direct_vapor=vapor_history, supplied_kg=history.supplied_mass_kg,
                               uncaptured_liquid_kg=(history.supplied_mass_kg - vapor_history.supplied_mass_kg
                                                     - captured_liquid.supplied_mass_kg - pending_pool_liquid))
    elif not evaporate and jet_settings is not None:
        peak_rate = max(schedule.direct_vapor.rates_kg_s, default=0.)
        if peak_rate > 0:
            handoff = integrate(peak_rate)
            thermal = flash.vapor_temperature_k
            if entrainment_heating:
                deficit = (peak_rate * CP_H2 * max(0., ambient_k - handoff.temperature_k)
                           + (handoff.moist_air_enthalpy_deficit_w
                              if handoff.moist_air_enthalpy_deficit_w is not None else handoff.air_enthalpy_deficit_w))
                thermal = SpecificColdEnthalpy(max(0., deficit) / peak_rate)
            direct_sources, jet_metadata = _jet_sources(
                grid, solid, boxes, handoff, schedule.direct_vapor, thermal,
                crossflow, coupling.momentum_decay_s, footprint_options=footprint_options,
                ambient_temperature_k=ambient_k,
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
    developing_mixing = case.get("developing_vertical_mixing", False)
    enhancement = case.get("vertical_mixing_enhancement")
    if enhancement is not None:
        if enhancement not in ("neutral", "density_limited", "column_development", "stable_column_development"):
            raise ValueError("Unknown vertical_mixing_enhancement")
        if (not case.get("neutral_mixing", False) or weather.get("vertical_scalar_schmidt") is not None
                or case.get("particle_transport") is not None or developing_mixing):
            raise ValueError("Vertical mixing enhancement needs neutral grid mixing without other scalar adjustments")
    developing_radius = None
    if type(developing_mixing) is not bool:
        raise ValueError("developing_vertical_mixing must be a Boolean")
    if developing_mixing:
        if (not dynamic_jet or not jet_metadata or not case.get("neutral_mixing", False)
                or case.get("particle_transport") is not None or post_handoff_spray
                or schedule.pool_vapor.supplied_mass_kg > 0.):
            raise ValueError("Developing vertical mixing requires direct dynamic grid jet vapor and neutral mixing")
        radii_sq, weights = [], []
        for entry in jet_metadata["states"]:
            vapor_rate = entry["hydrogen_kg_s"] * entry["vapor_mass_fraction"]
            arrival = entry["feed_start_s"] + entry["travel_time_s"]
            end = min(duration, entry["feed_end_s"] + entry["travel_time_s"])
            weight = vapor_rate * max(0., end - arrival)
            radii_sq.append(entry["radius_m"]**2)
            weights.append(weight)
        if sum(weights) <= 0.:
            raise ValueError("Developing mixing requires vapor reaching the jet handoff")
        developing_radius = float(np.sqrt(np.average(radii_sq, weights=weights)))
    all_fluid = ~solid
    fluid = all_fluid
    frame_options = {}
    if not write_field:
        receptor_cells = receptor_support_mask(grid, stations)
        for stencil in point_stencils:
            for cell, _ in stencil:
                receptor_cells[tuple(reversed(cell))] = True
        fluid = all_fluid & receptor_cells
        frame_options.update(frame_mask=fluid, retain_final_grid=write_latest)
    transport_started = perf_counter()
    particle_settings = case.get("particle_transport")
    track_pool = case.get("track_pool_vapor", False)
    if track_pool and (particle_settings is not None or prescribed or not pool_sources or probes):
        raise ValueError("Pool vapor attribution requires grid transport with modeled pool and grid-only receptors")
    pool_mass_field = None
    if particle_settings is not None:
        if options["advection"] != "upwind":
            raise ValueError("A grid advection scheme cannot be selected for particle transport")
        if coupling.ground_heat_w_m2_k or coupling.buoyancy_length_m or coupling.momentum_decay_s:
            raise ValueError("Particle transport supports passive mass and enthalpy. Omit plume feedback.")
        if not isinstance(particle_settings, dict):
            raise ValueError("particle_transport must specify count and an optional seed")
        particles = run_particles(
            grid, transport_periods, solid,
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
    elif (enhancement is not None or coupling.ground_heat_w_m2_k or coupling.buoyancy_length_m or jet_metadata is not None
          or direct_support is not None or pool_support is not None or prescribed):
        zero = np.zeros(1)

        def exact_feedback(mass, cold):
            if options["compile_flux"] and not humidity:
                return ideal_dry_mixture(mass, np.zeros_like(mass), flash, ambient_k, pressure,
                                         cold_content_j_m3=cold, compile_equilibrium=True)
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
            developing_mixing_radius_m=developing_radius,
            vertical_mixing_enhancement=enhancement,
            tagged_source_indices=range(len(direct_sources), len(source_terms)) if track_pool else (),
            wind_periods=transport_periods if changing_weather else None, **options, **frame_options,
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
            cold_enthalpy_emitted_j=float(feedback.emitted[1]),
            cold_enthalpy_balance_error_j=float(feedback.emitted[1] - feedback.retained[1]
                                                 - feedback.exited[1] - feedback.ground_heat_j),
        )
        if track_pool:
            pool_mass_field = feedback.tagged_vapor_means
            supplied, remaining, escaped = feedback.tagged_vapor_budget_kg
            coupling_diagnostics["pool_vapor_budget_kg"] = dict(
                emitted=supplied, retained=remaining, exited=escaped,
                balance_error=supplied - remaining - escaped,
            )
        if developing_mixing:
            total = feedback.retained[0]
            coupling_diagnostics["developing_vertical_mixing"] = dict(
                vapor_weighted_rms_handoff_radius_m=developing_radius,
                final_retained_developed_fraction=float(np.clip(1. - feedback.retained[-1] / total, 0., 1.))
                if total > 0. else None,
            )
        if enhancement == "column_development":
            total = feedback.retained[0]
            coupling_diagnostics["column_developed_fraction"] = (
                float(np.clip(1. - feedback.retained[-1] / total, 0., 1.)) if total > 0. else None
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
        if track_pool:
            raise ValueError("Pool vapor attribution requires the coupled plume solver")
        if changing_weather:
            options.pop("diffusivity_xyz_m2_s")
            direct = run_face_wind_history(grid, transport_periods, solid, source_cell_xyz=direct_cell,
                                           release_history=schedule.direct_vapor, **options)
            evaporated = run_face_wind_history(grid, transport_periods, solid, source_cell_xyz=pool_cell,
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
    compact_transport = vapor.ndim == 2
    output_shape = vapor.shape if write_field else (len(vapor), np.count_nonzero(fluid))
    concentration = np.full(output_shape, np.nan, dtype=np.float32)
    moisture_fields = {}
    if write_field:
        temperature = np.full_like(concentration, np.nan)
        density = np.full_like(concentration, np.nan)
        if humidity:
            moisture_fields = {key: np.full_like(concentration, np.nan) for key in
                               ("water_vapor_kg_m3", "condensed_water_kg_m3", "water_ice_kg_m3")}
        destinations = concentration, temperature, density, *moisture_fields.values()
    else:
        cell_index = np.full(solid.shape, -1, dtype=int)
        cell_index[fluid] = np.arange(output_shape[1])
    if write_latest:
        latest_concentration = np.full(solid.shape, np.nan, dtype=np.float32)
        latest_temperature = np.full_like(latest_concentration, np.nan)
        final_receptors = fluid[all_fluid]
    if has_points:
        point_mapping = _compact_point_weights(point_stencils, fluid)
        if write_latest:
            latest_mapping = _compact_point_weights(point_stencils, all_fluid)
        point_diagnostics = np.full((len(vapor), len(stations), 2), np.nan)
    if track_pool:
        pool_concentration = np.full_like(concentration, np.nan)
        if has_points:
            point_pool = np.full_like(point_diagnostics[..., 0], np.nan)
    invalid_count = 0
    for index in range(len(vapor)):
        latest = write_latest and index == len(vapor) - 1
        active_fluid = all_fluid if latest else fluid
        if has_points:
            point_columns, point_indices, point_weights = latest_mapping if latest else point_mapping
        if coupling_diagnostics:
            if compact_transport and latest:
                mass, cold = feedback.final_grid_means[active_fluid].astype(float).T
            elif compact_transport:
                mass, cold = vapor[index].astype(float), cold_field[index].astype(float)
            else:
                mass = vapor[index, active_fluid].astype(float)
                cold = cold_field[index, active_fluid].astype(float)
            diagnostics = mixture(mass, np.zeros_like(mass), cold)
        else:
            diagnostics = mixture(direct.concentration_kg_m3[index, active_fluid],
                                  evaporated.concentration_kg_m3[index, active_fluid])
        if write_field:
            for destination, values in zip(destinations, diagnostics[:len(destinations)], strict=True):
                destination[index, active_fluid] = values
        elif latest:
            latest_concentration[active_fluid] = diagnostics[0]
            latest_temperature[active_fluid] = diagnostics[1]
            concentration[index] = diagnostics[0][final_receptors]
        else:
            concentration[index] = diagnostics[0]
        if track_pool:
            receptor_mass = mass[final_receptors] if latest else mass
            tagged = pool_mass_field[index] if compact_transport else pool_mass_field[index, fluid]
            pool_share = np.divide(tagged, receptor_mass, out=np.zeros_like(receptor_mass), where=receptor_mass > 0)
            receptor_concentration = diagnostics[0][final_receptors] if latest else diagnostics[0]
            pool_values = (receptor_concentration * pool_share).astype(np.float32)
            if write_field:
                pool_concentration[index, fluid] = pool_values
            else:
                pool_concentration[index] = pool_values
            if has_points:
                columns, indices, weights = point_mapping
                if len(columns):
                    terms = np.where(weights > 0., pool_values[indices], 0.) * weights
                    point_pool[index, columns] = terms.sum(axis=-1)
        if has_points and len(point_columns):
            for channel, values in enumerate(diagnostics[:2]):
                corner = values[point_indices].astype(np.float32)
                terms = np.where(point_weights > 0., corner, 0.) * point_weights
                point_diagnostics[index, point_columns, channel] = terms.sum(axis=-1)
        invalid_count += int(np.count_nonzero(~np.isfinite(diagnostics[0])))

    def box_trace(values, station):
        lower, upper = station["lower_xyz_m"], station["upper_xyz_m"]
        if write_field:
            return sample_box(values, grid, lower, upper)
        return sample_compact_box(values, grid, cell_index, lower, upper)

    receptor_output = {}
    detections = {}
    response_summary = {}
    if stations:
        identifiers = [station["id"] for station in stations]
        if any(not isinstance(name, str) or not name for name in identifiers) or len(set(identifiers)) != len(identifiers):
            raise ValueError("Receptor IDs must be nonempty and unique")
        traces = [box_trace(concentration, station) for station in stations]
        receptor_output = dict(
            receptor_id=np.array(identifiers),
            receptor_volpct=np.stack([trace.concentration_volpct for trace in traces], axis=1),
            receptor_valid_volume_fraction=np.stack([trace.valid_volume_fraction for trace in traces], axis=1),
        )
        if has_points:
            receptor_output.update(receptor_point_volpct=point_diagnostics[..., 0],
                                   receptor_point_temperature_k=point_diagnostics[..., 1])
        if track_pool:
            receptor_output["receptor_pool_volpct"] = np.stack([
                box_trace(pool_concentration, station).concentration_volpct
                for station in stations
            ], axis=1)
            if has_points:
                receptor_output["receptor_point_pool_volpct"] = point_pool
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
            point_merge = None
            point_temperature = None
            adjusted_response = receptor_output.get("receptor_response_volpct")
            if adjusted_response is not None:
                adjusted_response = adjusted_response.copy()
            for column, name in enumerate(identifiers):
                if name in probes:
                    gas_exposures = [(lo, hi, value, *weight) for lo, hi, value, _, *weight in exposures[name]]
                    merged[:, column], contribution[:, column], occupancy[:, column] = combine_jet_probe(
                        gas_exposures, time_bounds, merged[:, column],
                    )
                    if has_points and np.array_equal(stations[column].get("point_diagnostic_xyz_m"), probes[name]):
                        if point_merge is None:
                            point_merge = receptor_output["receptor_point_volpct"].copy()
                            point_temperature = receptor_output["receptor_point_temperature_k"].copy()
                        if smooth_probe_handoff:
                            point_merge[:, column], point_temperature[:, column] = combine_jet_probe_pair(
                                exposures[name], time_bounds, point_merge[:, column], point_temperature[:, column],
                            )
                        else:
                            point_merge[:, column] = combine_jet_probe(
                                gas_exposures, time_bounds, point_merge[:, column],
                            )[0]
                            thermal_exposures = [(lo, hi, ambient_k - local_k, *weight)
                                                 for lo, hi, _, local_k, *weight in exposures[name]]
                            point_temperature[:, column] = ambient_k - combine_jet_probe(
                                thermal_exposures, time_bounds, ambient_k - point_temperature[:, column],
                            )[0]
                    if response_times[column] is not None:
                        adjusted_response[:, column] = first_order_response(merged[:, column], time_bounds,
                                                                             response_times[column])
            receptor_output.update(receptor_with_jet_volpct=merged, receptor_jet_contribution_volpct=contribution,
                                   receptor_jet_time_fraction=occupancy)
            if adjusted_response is not None:
                receptor_output["receptor_with_jet_response_volpct"] = adjusted_response
            if point_merge is not None:
                receptor_output["receptor_with_jet_point_volpct"] = point_merge
                receptor_output["receptor_with_jet_point_temperature_k"] = point_temperature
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
    elif write_latest:
        x, y, z = grid.centers_xyz_m
        archive = dict(latest_field_schema_version=1, h2_volpct_from_mean=latest_concentration,
                       temperature_k=latest_temperature, time_bounds_s=time_bounds[-1],
                       solid=solid, x=x, y=y, z=z,
                       volume_above_4volpct_m3=np.count_nonzero(latest_concentration >= 4.) * np.prod(grid.spacing_m),
                       **receptor_output, **coordinates)
        if stations:
            archive["receptor_time_bounds_s"] = time_bounds
        coupling_diagnostics["output_mode"] = output_mode
    else:
        archive = dict(time_bounds_s=time_bounds, **receptor_output, **coordinates)
        coupling_diagnostics["output_mode"] = output_mode
    if track_pool and write_field:
        archive.update(pool_vapor_kg_m3=pool_mass_field, pool_h2_volpct=pool_concentration)
    if include_latest:
        archive.update(_latest_preview_members(archive))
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
        if mean_jet_crossflow or mean_transport_advection:
            wind_summary["mean_wind_diagnostic"] = dict(jet_crossflow=mean_jet_crossflow,
                                                       transport_advection=mean_transport_advection)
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
        if droplet_sigma != 1. or spray_audit:
            categories = ("liquid_kg", "vapor_kg", "air_vapor_after_window_kg",
                          "ground_intercept_kg", "unresolved_liquid_kg")
            partition = {name: sum(row[name] for row in spray_records) for name in categories}
            accounted_mass = sum(partition[name] for name in categories[1:])
            if not np.isclose(accounted_mass, partition["liquid_kg"], rtol=1e-9, atol=1e-9):
                raise RuntimeError("Residual spray mass partition does not close")
            if droplet_sigma != 1.:
                coupling_diagnostics["post_handoff_spray"]["spectrum_mass_partition_kg"] = partition
            if spray_audit:
                coupling_diagnostics["post_handoff_spray"]["mass_partition_kg"] = partition
    uncaptured_mass = schedule.uncaptured_liquid_kg - spray_vapor_mass
    if uncaptured_mass < 0.:
        if not np.isclose(uncaptured_mass, 0., rtol=0., atol=1e-10):
            raise RuntimeError("Vaporized spray mass exceeds the residual liquid")
        uncaptured_mass = 0.
    if jet_travel_time:
        coupling_diagnostics["jet_in_flight_vapor_kg"] = pending_jet_mass
    if capture_at_impact or spray_collect:
        coupling_diagnostics["pool_liquid_arrived_kg"] = captured_liquid.supplied_mass_kg
        coupling_diagnostics["jet_in_flight_liquid_kg"] = pending_pool_liquid
    if schedule.pool_evolution is not None:
        movement = schedule.pool_evolution
        coupling_diagnostics["pool_spreading"] = dict(times_s=movement.vapor.edges_s,
                                                      radius_m=movement.radius_m,
                                                      inventory_kg=movement.inventory_kg,
                                                      vapor_rates_kg_s=movement.vapor.rates_kg_s)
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
