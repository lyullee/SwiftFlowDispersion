"""JSON adapter for prescribed vapor on a locally refined cut mesh."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from .cryogenic import ideal_dry_mixture
from .cut_geometry import rasterize_prisms
from .plume import PlumeCoupling
from .refined_cut import build_refined_cut_network
from .refined_dispersion import prepare_refined_dispersion
from .refined_monitor import RefinedCloudMonitor
from .source_geometry import VaporSourceBox
from .transport import CartesianGrid, ReleaseHistory


def _keys(mapping, allowed, name):
    if not isinstance(mapping, dict):
        raise ValueError(f"{name} must be a JSON object")
    unknown = set(mapping) - set(allowed.split())
    if unknown:
        raise ValueError(f"Unsupported {name} keys for refined transport: {', '.join(sorted(unknown))}")


def _geometry(grid, offset, prisms, boxes):
    local = [
        dict(footprint_xy_m=(np.asarray(prism["footprint_xy_m"]) - offset[:2]).tolist(),
             holes_xy_m=[(np.asarray(hole) - offset[:2]).tolist() for hole in prism.get("holes_xy_m", ())],
             z_bounds_m=(np.asarray(prism["z_bounds_m"]) - offset[2]).tolist())
        for prism in prisms
    ]
    if not offset[2]:
        local_boxes = np.asarray(boxes, dtype=float).reshape(-1, 5).copy()
        local_boxes[:, :2] -= offset[:2]
        return rasterize_prisms(grid, local, boxes=local_boxes)
    for x, y, length, width, height in boxes:
        if not np.isfinite([x, y, length, width, height]).all() or min(length, width, height) <= 0.:
            raise ValueError("Invalid box bounds")
        x, y = x - offset[0], y - offset[1]
        local.append(dict(footprint_xy_m=((x, y), (x+length, y), (x+length, y+width), (x, y+width)),
                          z_bounds_m=(-offset[2], height-offset[2])))
    return rasterize_prisms(grid, local)


def _weather_schedule(wind, duration):
    _keys(wind, "periods speed_m_s from_deg reference_height_m roughness_m grid_x_bearing_deg wake_model", "wind")
    if wind.get("wake_model", "projection_only") != "projection_only":
        raise ValueError("Refined transport requires projection_only wind")
    bearing = wind.get("grid_x_bearing_deg", 90.)
    if not np.isfinite(bearing) or not 0 <= bearing < 360:
        raise ValueError("Grid +x bearing must be in [0,360) degrees from true north")
    periods = wind.get("periods")
    if periods is None:
        periods = [{"end_s": duration, "speed_m_s": wind["speed_m_s"], "from_deg": wind["from_deg"]}]
    history = []
    start = 0.
    for period in periods:
        _keys(period, "end_s speed_m_s from_deg", "wind period")
        end = period["end_s"]
        if not np.isfinite(end) or end <= start:
            raise ValueError("Weather end times must increase from zero and end at duration_s")
        history.append((start, period["speed_m_s"], (period["from_deg"] + (90. - bearing)) % 360.))
        start = end
    if not history or start != duration:
        raise ValueError("Weather end times must increase from zero and end at duration_s")
    return history


def _passage_links(net, passages):
    if not passages:
        return ()
    left, right = net.link_ends[:net.interface_start].T
    pos = net.leaf_centers_m[net.parent[right]]
    x_face = pos[:, 0] - .5 * net.leaf_spacing_m[net.parent[right], 0]
    fine_x_faces = (left >= net.fine_offset) & (net.link_axes[:net.interface_start] == 0)
    groups = []
    for passage in passages:
        _keys(passage, "x_m y_bounds_m z_bounds_m", "passage")
        y0, y1 = passage["y_bounds_m"]
        z0, z1 = passage["z_bounds_m"]
        selected = (fine_x_faces & np.isclose(x_face, passage["x_m"], rtol=0., atol=1e-10)
                    & (y0 <= pos[:, 1]) & (pos[:, 1] < y1) & (z0 <= pos[:, 2]) & (pos[:, 2] < z1))
        ids = np.flatnonzero(selected)
        if not len(ids):
            raise ValueError("Each passage must contain open +x faces inside the fine block")
        groups.append(ids)
    return tuple(groups)


def _events(times, values, threshold):
    hit = values >= threshold
    indices = np.flatnonzero(hit)
    first = float(times[indices[0]]) if len(indices) else None
    clear = float(times[indices[-1]+1]) if len(indices) and indices[-1]+1 < len(times) else None
    return dict(first_s=first, clear_s=clear, duration_s=float(np.diff(times)[hit[1:]].sum()),
                exceeds_at_end=bool(hit[-1]))


def _prepare_setup(case, weather):
    started = perf_counter()
    spec = case["refinement"]
    coarse = CartesianGrid(tuple(case["cells"]), tuple(case["spacing_m"]))
    fine = CartesianGrid(tuple(spec["fine_cells"]), tuple(width / 2. for width in coarse.spacing_m))
    lower = spec["lower_cell_xyz"]
    fine_offset = np.asarray(lower) * coarse.spacing_m
    prisms, boxes = case.get("prisms", ()), case.get("boxes", ())
    coarse_geometry = _geometry(coarse, np.zeros(3), prisms, boxes)
    fine_geometry = _geometry(fine, fine_offset, prisms, boxes)
    network = build_refined_cut_network(coarse, coarse_geometry, fine, fine_geometry, lower)
    geometry_done = perf_counter()
    prepared = prepare_refined_dispersion(
        network, weather, reference_height_m=case["wind"]["reference_height_m"],
        roughness_m=case["wind"]["roughness_m"], mixing_speed_m_s=spec["mixing_speed_m_s"],
    )
    return prepared, geometry_done-started, perf_counter()-geometry_done


def _setup(case, weather, cache):
    if cache is None:
        return (*_prepare_setup(case, weather), False)
    spec = case["refinement"]
    wind = case["wind"]
    key = json.dumps([
        case["cells"], case["spacing_m"], case.get("boxes", ()), case.get("prisms", ()),
        spec["lower_cell_xyz"], spec["fine_cells"], spec["mixing_speed_m_s"],
        weather, wind["reference_height_m"], wind["roughness_m"],
    ], sort_keys=True, allow_nan=False)
    if key in cache:
        return cache[key], 0., 0., True
    cache.clear()
    prepared, geometry_s, wind_s = _prepare_setup(case, weather)
    cache[key] = prepared
    return prepared, geometry_s, wind_s, False


def run_refined_case(case, output, *, profile=False, setup_cache=None):
    from .scenario import _prescribed_vapor, _write_field_archive

    started = perf_counter()
    if Path(output).exists() or Path(output).is_symlink():
        raise FileExistsError(output)
    _keys(case, "cells spacing_m boxes prisms refinement ambient wind source duration_s output_interval_s "
          "max_step_s compile_flux parallel_flux advection neutral_mixing plume_coupling output_mode output_compression_level",
          "case")
    spec = case["refinement"]
    _keys(spec, "lower_cell_xyz fine_cells mixing_speed_m_s passages", "refinement")
    output_mode = case.get("output_mode", "field")
    compression = case.get("output_compression_level", 6)
    if output_mode not in ("field", "latest") or type(compression) is not int or not 0 <= compression <= 9:
        raise ValueError("Refined output requires field or latest mode and compression level 0–9")
    if case.get("advection", "upwind") != "upwind" or case.get("neutral_mixing", True) is not True:
        raise ValueError("Refined transport requires upwind exchange and neutral mixing")
    source = case["source"]
    _keys(source, "mode times_s rates_kg_s minimum_temperature_k temperature_k_by_interval vapor_xyz_m vapor_support",
          "source")
    if source.get("mode") != "prescribed_vapor":
        raise ValueError("Refined transport requires source.mode=prescribed_vapor")
    ambient = case["ambient"]
    _keys(ambient, "temperature_k pressure_pa relative_humidity", "ambient")
    if ambient.get("relative_humidity", 0.) != 0.:
        raise ValueError("Refined transport requires dry ambient air")
    temperature, pressure = ambient["temperature_k"], ambient["pressure_pa"]
    duration = case["duration_s"]
    weather = _weather_schedule(case["wind"], duration)
    history = ReleaseHistory(source["times_s"], source["rates_kg_s"])
    if not history.rates_kg_s:
        raise ValueError("Refined transport requires at least one release interval")
    flash, _, thermal_histories = _prescribed_vapor(source, history, temperature, duration)
    origin = tuple(source["vapor_xyz_m"])
    support = source.get("vapor_support")
    location = origin
    if support is not None:
        _keys(support, "lower_xyz_m upper_xyz_m", "source support")
        location = VaporSourceBox(tuple(support["lower_xyz_m"]), tuple(support["upper_xyz_m"]))
    sources = [(location, feed, inlet) for feed, inlet in thermal_histories if feed.supplied_mass_kg > 0.]
    if not sources:
        sources = [(location, history, temperature)]

    compiled = case.get("compile_flux", False)
    parallel = case.get("parallel_flux", False)
    if type(parallel) is not bool or (parallel and not compiled):
        raise ValueError("parallel_flux requires compile_flux and must be Boolean")

    def diagnose(mass, cold):
        return ideal_dry_mixture(
            mass, np.zeros_like(mass), flash, temperature, pressure,
            cold_content_j_m3=cold, compile_equilibrium=compiled,
        )

    coupling_options = case.get("plume_coupling", {})
    _keys(coupling_options, "buoyancy_model buoyancy_length_m ground_heat_w_m2_k ground_temperature_k",
          "plume coupling")
    coupling = PlumeCoupling(**{"buoyancy_model": "mixture_inertia", "buoyancy_length_m": 1., **coupling_options})
    prepared, geometry_s, wind_s, reused = _setup(case, weather, setup_cache)
    network = prepared.network
    groups = _passage_links(network, spec.get("passages", ()))
    sample_ids = tuple(np.unique(network.parent[network.link_ends[ids].ravel()]) for ids in groups)
    monitor = RefinedCloudMonitor(network, diagnose, origin, sample_leaf_ids=sample_ids)
    monitor(0., np.zeros((len(network.parent), 3)))
    last_report = 0.

    def observe(time, state):
        nonlocal last_report
        monitor(time, state)
        if profile and (time >= last_report + 5. or time == duration):
            print(f"Refined transport {time:g}/{duration:g} s", file=sys.stderr, flush=True)
            last_report = time

    run_started = perf_counter()
    result = prepared.run(
        sources, diagnose=diagnose, ambient_density_kg_m3=float(diagnose(np.zeros(1), np.zeros(1))[2][0]),
        ambient_temperature_k=temperature, coupling=coupling, duration_s=duration,
        output_interval_s=case["output_interval_s"], max_step_s=case["max_step_s"],
        compile_flux=compiled, parallel_flux=parallel, monitored_fine_links=groups, frame_observer=observe,
    )
    transport_done = perf_counter()
    plume = result.plume
    frames = monitor.snapshots
    times = np.array([snap.time_s for snap in frames])
    volume = np.array([snap.volumes_m3 for snap in frames])
    distance = np.array([snap.horizontal_distances_m for snap in frames])
    peaks = np.array([snap.peaks_volpct for snap in frames])
    labels = ("west", "east", "south", "north", "top")
    boundary = np.array([[[label in faces for label in labels] for faces in snap.contacted_boundaries] for snap in frames])
    means = plume.means[-1:] if output_mode == "latest" else plume.means
    bounds = plume.time_bounds_s[-1:] if output_mode == "latest" else plume.time_bounds_s
    concentration = np.stack([diagnose(frame[:, 0], frame[:, 1])[0].astype(np.float32) for frame in means])
    _write_field_archive(
        output, compression, time_bounds_s=bounds, leaf_centers_m=network.leaf_centers_m,
        leaf_spacing_m=network.leaf_spacing_m, leaf_volume_m3=network.leaf_volume_m3,
        hydrogen_kg_m3=means[..., 0], cold_content_j_m3=means[..., 1], concentration_volpct=concentration,
        snapshot_times_s=times, thresholds_volpct=np.array(frames[0].thresholds_volpct),
        snapshot_volumes_m3=volume, snapshot_horizontal_distances_m=distance, snapshot_peaks_volpct=peaks,
        exterior_face_names=np.array(labels), snapshot_boundary_contact=boundary,
        passage_cumulative_hydrogen_kg=np.vstack((np.zeros(len(groups)), result.monitored_frames_kg)),
    )
    residual = plume.emitted - plume.retained - plume.exited
    summary = dict(
        solver="refined_local", output_mode=output_mode, refined_setup_reused=reused, distance_m=distance.max(axis=0).tolist(),
        volume_m3=volume.max(axis=0).tolist(), thresholds_volpct=frames[0].thresholds_volpct,
        contacted_boundaries=boundary.any(axis=0).tolist(), exterior_face_names=labels,
        domain_events=[_events(times, peaks[:, 0], level) for level in frames[0].thresholds_volpct],
        passage_events_4volpct=[_events(times, values, 4.) for values in peaks[:, 1:].T],
        mass_emitted_kg=float(plume.emitted[0]), domain_residual=residual[:2].tolist(),
        fine_max_residual=np.abs(result.fine_budget_residual).max(axis=0).tolist(),
        steps=[result.coarse_steps, result.fine_steps],
    )
    if profile:
        summary["timings_s"] = dict(geometry=geometry_s, wind=wind_s,
                                    transport=transport_done-run_started, output=perf_counter()-transport_done,
                                    total=perf_counter()-started)
    return summary
