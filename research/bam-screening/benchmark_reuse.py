"""Benchmark immutable RANS wind reuse and exact rate scaling for passive scenarios."""
import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from cross_winds import SOLID, scalar_metrics, sparse_on_wind
from foam_transport import COEFF, DM, SC, V, discretized
from screen import LOCATIONS, SPACING, config, lattice, write
from swiftflow_dispersion.wind_library import PreparedWind

DURATIONS = (15., 25., 35., 45., 60.)
RATES = (.01623, .024345, .03246, .04869, .06492, .08115)
TEMPLATE_RATE = .03246


def run_group(op, diag, exits, ijk, jobs):
    lookup = {tuple(cell): j for j, cell in enumerate(ijk)}
    doses = np.zeros((len(ijk), len(jobs)))
    for i, (place, _, rate) in enumerate(jobs):
        cell = tuple(np.floor(np.asarray(LOCATIONS[place]) / SPACING).astype(int))
        doses[lookup[cell], i] = rate / V
    rates = [job[2] for job in jobs]
    ends = [job[1] for job in jobs]
    result, _, residual = discretized(op, diag, doses, exits, rates, ends_s=ends)
    return result, float(np.max(np.abs(residual)))


def measure(path, case, output):
    label = f"{case['wind_from_deg']}_{round(10*case['wind_ref_m_s'])}"
    ijk = np.argwhere(~SOLID)[:, ::-1]
    since = perf_counter()
    cache = PreparedWind.load(path, config(case))
    diffusion = cache.mixing[0]
    nut = (diffusion - DM) * SC
    op, diag, exits = sparse_on_wind(cache.field, ijk, nut, SC)
    timings = {"load_and_operator_s": perf_counter() - since}
    histories = list(product(LOCATIONS, DURATIONS))
    batches = [(site, stop, TEMPLATE_RATE) for site, stop in histories]
    expanded = list(product(LOCATIONS, DURATIONS, RATES))
    timings["direct_numerical_s"] = 0.
    direct_residual = 0.
    since = perf_counter()
    basis, residual = run_group(op, diag, exits, ijk, batches)
    timings["basis_numerical_s"] = perf_counter() - since
    records = []
    mismatch = 0.
    for scale_rate in RATES:
        direct_jobs = [(site, stop, scale_rate) for site, stop in histories]
        direct_start = perf_counter()
        current, worst_residual = run_group(op, diag, exits, ijk, direct_jobs)
        timings["direct_numerical_s"] += perf_counter() - direct_start
        direct_residual = max(direct_residual, worst_residual)
        frames = basis * (scale_rate / TEMPLATE_RATE)
        mismatch = max(mismatch, float(np.abs(current - frames).max()) * COEFF)
        for j, (site, stop) in enumerate(histories):
            record = scalar_metrics(np.clip(frames[..., j] * COEFF, 0., 100.), ijk)
            control = scalar_metrics(np.clip(current[..., j] * COEFF, 0., 100.), ijk)
            assert record["volume_m3"] == control["volume_m3"]
            assert record["probe_duration_s"] == control["probe_duration_s"]
            np.testing.assert_allclose(record["trace_volpct"], control["trace_volpct"], atol=1.e-9, rtol=0.)
            records.append(dict(site=site, release_s=stop, rate_kg_s=scale_rate, **record))
    # Time the same amount of result analysis for one execution path.
    measure_start = perf_counter()
    for scale_rate in RATES:
        frames = basis * (scale_rate / TEMPLATE_RATE)
        for j in range(len(histories)):
            scalar_metrics(np.clip(frames[..., j] * COEFF, 0., 100.), ijk)
    timings["scaling_and_metrics_s"] = perf_counter() - measure_start
    metrics = {"key": label, "cases": records, "case_count": len(expanded), "basis_count": len(batches),
               "direct_residual_kg": direct_residual, "basis_residual_kg": residual,
               "max_field_difference_volpct": mismatch, "timings": timings}
    write(output / f"reuse_{label}.json", metrics)
    print(label, len(expanded), timings, flush=True)
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    unique = {(c["wind_from_deg"], c["wind_ref_m_s"]): c for c in lattice()}
    results = [measure(args.output / "winds" / f"rans_mix_{angle}_{round(10*speed)}.npz", case, args.output)
               for (angle, speed), case in sorted(unique.items())]
    write(args.output / "reuse_summary.json", {
        "case_count": sum(row["case_count"] for row in results),
        "basis_count": sum(row["basis_count"] for row in results),
        "max_field_difference_volpct": max(row["max_field_difference_volpct"] for row in results),
        "worst_mass_residual_kg": max(row["direct_residual_kg"] for row in results),
        "timings": {key: sum(row["timings"][key] for row in results) for key in results[0]["timings"]},
        "wind_cache_mb": sum(p.stat().st_size for p in (args.output / "winds").glob("rans_mix_*.npz"))/1.e6,
    })


if __name__ == "__main__":
    main()
