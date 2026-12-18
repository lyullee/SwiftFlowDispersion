"""BAM Trial 5 cold-vapor follow-up using previously digitized FLACS and observations."""
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import foam
from cross_winds import foam_wind
from screen import write
from swiftflow_dispersion.scenario import _weather_periods, run_hydrogen_case
from swiftflow_dispersion.transport import CartesianGrid
from swiftflow_dispersion.wind import rasterize_boxes
from swiftflow_dispersion.wind_library import PreparedWind


def solve_wind(task):
    bearing, case, root = task
    directory = root / f"trial5_axis{bearing:03d}"
    started = perf_counter()
    if not (directory / "flow.json").exists():
        foam.make_wind(directory, (case["wind"]["from_deg"] - bearing) % 360.,
                       case["wind"]["speed_m_s"], spacing=case["spacing_m"],
                       top=case["cells"][2]*case["spacing_m"][2])
        command = ("blockMesh > mesh.log 2>&1 && simpleFoam > flow.txt 2>&1 && "
                   "postProcess -func writeCellCentres -time 320")
        elapsed, remote = foam.execute(directory, "flow", command)
        for path in ("320/U", "320/nut", "320/C", "320/phi", "constant/polyMesh", "mesh.log"):
            foam.fetch(remote, path, directory / Path(path).name)
        write(directory / "flow.json", {"wall_s": elapsed, "total_with_export_s": perf_counter() - started})
    grid = CartesianGrid(tuple(case["cells"]), tuple(case["spacing_m"]))
    solid = rasterize_boxes(grid, case["boxes"])
    wind, _, _, _ = foam_wind(directory, grid, solid)
    native, mixing = _weather_periods(grid, solid, case["boxes"], case["wind"], case["duration_s"], True)[0][1:]
    for name, field in (("swift", native), ("rans", wind)):
        PreparedWind.from_case(case, field, mixing).save(directory / f"{name}.npz")


def trial(task):
    bearing, name, feedback, setup, root, reference = task
    case = dict(setup)
    if not feedback:
        case["plume_coupling"] = {key: value for key, value in setup["plume_coupling"].items()
                                  if not key.startswith("buoyancy_")}
    path = root / f"trial5_axis{bearing:03d}"
    wind = PreparedWind.load(path / f"{name}.npz", case)
    output = path / f"{name}_feedback_{int(feedback)}.npz"
    summary_path = output.with_suffix(".json")
    if not summary_path.exists():
        started = perf_counter()
        summary = run_hydrogen_case(case, output, prepared_wind=wind, profile=True)
        write(summary_path, {"total_wall_s": perf_counter() - started, "summary": summary})
    state = json.loads(summary_path.read_text())
    with np.load(output, allow_pickle=False) as a:
        stations = [station["id"] for station in case["receptors"]]
        centers = a["time_bounds_s"].mean(axis=1)
        values = {sid: a["receptor_point_volpct"][:, j] for j, sid in enumerate(stations)}
        peak_volume = float(a["volume_above_4volpct_m3"].max())
    paired = []
    for row in reference:
        station, center = row["sensor"], float(row["time_s"])
        hit = np.flatnonzero(np.isclose(centers, center))
        assert len(hit) == 1 and station in values
        value = values[station][hit[0]]
        paired.append(dict(sensor=station, time_s=center, observed=float(row["observed"]),
                           flacs=float(row["flacs"]), prediction=float(value) if np.isfinite(value) else None))
    print(bearing, name, feedback, round(state["total_wall_s"], 2), peak_volume, flush=True)
    return dict(axis_deg=bearing, wind=name, drift=feedback, peak_volume_m3=peak_volume,
                full_probe_traces={k: [float(x) if np.isfinite(x) else None for x in v] for k, v in values.items()},
                paired=paired, **state)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--prior-trial", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    setup = json.loads((args.original / "published_geometry_reconstruction.json").read_text())
    with np.load(args.prior_trial / "axis000-deficit-base/source.npz", allow_pickle=False) as a:
        rate, time, temperature = [a[k] for k in ("rates_kg_s", "edges_s", "temperature_k")]
        setup["source"] = dict(mode="prescribed_vapor", times_s=time.tolist(), rates_kg_s=rate.tolist(),
                               vapor_xyz_m=a["xyz_m"].tolist(), minimum_temperature_k=float(temperature),
                               temperature_k_by_interval=np.full_like(rate, temperature).tolist())
    setup.pop("pool")
    setup.update(output_mode="field", output_compression_level=1)
    setup["receptors"] = [dict(station, id=str(station["id"])) for station in setup["receptors"]]
    reference_file = args.prior_trial / "matched_sensors.csv"
    with reference_file.open(newline="", encoding="utf-8-sig") as stream:
        reference = [r for r in csv.DictReader(stream) if r["axis_deg"] == "0"
                     and r["wake"] == "deficit" and r["mixing"] == "base"]
    assert len(reference) == 199
    cases = {angle: dict(setup, wind=dict(setup["wind"], grid_x_bearing_deg=angle)) for angle in (0, 330)}
    for angle, case in cases.items():
        write(args.output / f"trial5_axis{angle:03d}_input.json", case)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(solve_wind, [(angle, case, args.output) for angle, case in cases.items()]))
    recipes = [(angle, name, flag, case, args.output, reference) for angle, case in cases.items()
               for name in ("swift", "rans") for flag in (False, True)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(trial, recipes))
    write(args.output / "trial5_cold_comparison.json", results)


if __name__ == "__main__":
    main()
