"""Freeze source and weather and toggle plume drift in two downward FFI releases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from screen import write
from swiftflow_dispersion.receptors import average_to_windows
from swiftflow_dispersion.scenario import run_hydrogen_case


def run(task):
    test, use_drift, baseline, root, reference = task
    setup = json.loads((baseline / f"test{test}/control/input.json").read_text(encoding="utf-8-sig"))
    setup["output_interval_s"] = 5.
    if not use_drift:
        settings = setup["plume_coupling"]
        setup["plume_coupling"] = {k: v for k, v in settings.items() if not k.startswith("buoyancy_")}
    key = f"ffi_{test}_drift_{int(use_drift)}"
    folder = root / key
    folder.mkdir(exist_ok=True)
    data_file = folder / "receptors.npz"
    report = folder / "summary.json"
    if not report.exists():
        write(folder / "input.json", setup)
        started = perf_counter()
        summary = run_hydrogen_case(setup, data_file, profile=True)
        timing = perf_counter() - started
        write(report, dict(summary=summary, wall_s=timing))
    with np.load(data_file, allow_pickle=False) as data:
        bounds = data["time_bounds_s"]
        traces = data["receptor_point_volpct"]
        names = list(data["receptor_id"])
        intervals = bounds[:, 1] - bounds[:, 0]
        peak = dict(zip(names, np.nanmax(traces, axis=0).tolist(), strict=True))
        exceedance = dict(zip(names, ((traces >= 4.) * intervals[:, None]).sum(axis=0).tolist(), strict=True))
        means = {name: float(average_to_windows(trace, bounds, [(100., setup["duration_s"])])[0])
                 for name, trace in zip(names, traces.T, strict=True)}
    rows = []
    flacs = "flacs_pool" if test == 1 else "flacs_pseudo"
    for r in reference:
        candidates = (r["observed"], r[flacs])
        if int(r["test"]) != test or not all(candidates):
            continue
        pair = tuple(float(x) for x in candidates)
        if all(np.isfinite(pair)) and np.isfinite(means[r["sensor"]]):
            rows.append(dict(sensor=r["sensor"], distance_m=float(r["distance_m"]),
                             observed=pair[0], flacs=pair[1], predicted=means[r["sensor"]]))
    print(key, len(rows), max(peak.values()), max(exceedance.values()), flush=True)
    state = json.loads(report.read_text())
    return dict(test=test, drift=use_drift, paired=rows, peak_volpct=peak, duration_s=exceedance, **state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.reference.open(newline="", encoding="utf-8-sig") as handle:
        reference = list(csv.DictReader(handle))
    tasks = [(test, drift, args.inputs, args.output, reference) for test in (1, 3) for drift in (False, True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run, tasks))
    write(args.output / "ffi_downward_comparison.json", rows)


if __name__ == "__main__":
    main()
