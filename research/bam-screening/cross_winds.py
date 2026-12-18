"""Cross BAM carrier winds and scalar transport using archived OpenFOAM face fluxes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy import sparse

from foam import fields
from foam_transport import COEFF, DM, SC, V, boundary_flux, carrier, discretized
from screen import (BOXES, CELLS, OUTPUT_SECONDS, PROBES, SPACING, config, write)
from swiftflow_dispersion.scenario import _weather_periods, run_hydrogen_case
from swiftflow_dispersion.transport import CartesianGrid
from swiftflow_dispersion.wind import FaceWind, divergence, rasterize_boxes
from swiftflow_dispersion.wind_library import PreparedWind

GRID = CartesianGrid(CELLS, SPACING)
SOLID = rasterize_boxes(GRID, BOXES)
BANDS = (.5, .7, 1.)
AXIS = {"west": (0, -1), "east": (0, 1), "south": (1, -1),
        "north": (1, 1), "ground": (2, -1), "top": (2, 1)}


def foam_wind(path, grid=GRID, solid=SOLID):
    started = perf_counter()
    spacing = grid.spacing_m
    cells = grid.cells
    volume = np.prod(spacing)
    xyz = fields(path / "C", 3)
    ijk = np.rint(xyz / spacing - .5).astype(int)
    np.testing.assert_allclose((ijk + .5) * spacing, xyz, atol=1.e-9, rtol=0.)
    is_open = np.zeros_like(solid)
    is_open[tuple(ijk.T[::-1])] = True
    np.testing.assert_array_equal(is_open, ~solid)
    assert len(xyz) == np.count_nonzero(is_open)
    owner, neighbour, phi = boundary_flux(path)
    left, right = ijk[owner[:len(neighbour)]], ijk[neighbour]
    delta = right - left
    assert np.all(np.abs(delta).sum(axis=1) == 1), "Expect orthogonal Cartesian neighbours"
    face_arrays = [np.zeros(tuple(n + (axis == i) for i, n in enumerate(cells))[::-1])
                   for axis in range(3)]
    for axis, face in enumerate(face_arrays):
        mask = delta[:, axis] != 0
        index = np.maximum(left[mask], right[mask])
        face[tuple(index.T[::-1])] = phi[:len(neighbour)][mask] * delta[mask, axis] / (volume / spacing[axis])
    boundary = (path / "polyMesh/boundary").read_text(encoding="ascii")
    for name, patch in re.findall(r"(\w+)\s*\{([^{}]*startFace[^{}]+)\}", boundary, re.S):
        end = int(re.search(r"nFaces\s+(\d+);", patch)[1])
        begin = int(re.search(r"startFace\s+(\d+);", patch)[1])
        section = slice(begin, begin + end)
        if name == "buildings":
            np.testing.assert_allclose(phi[section], 0., atol=1.e-12, rtol=0.)
            continue
        axis, sign = AXIS[name]
        index = ijk[owner[section]].copy()
        assert np.all(index[:, axis] == (cells[axis] - 1 if sign > 0 else 0))
        index[:, axis] += sign > 0
        face_arrays[axis][tuple(index.T[::-1])] = sign * phi[section] / (volume / spacing[axis])
    nut = np.zeros_like(solid, dtype=float)
    nut[tuple(ijk.T[::-1])] = fields(path / "nut", 1)
    wind = FaceWind(*face_arrays)
    return wind, nut, ijk, perf_counter() - started


def trace_metrics(at_probes, volume):
    if not np.isfinite(at_probes).all():
        raise ValueError("Undefined probe concentration")
    return dict(volume_m3=float(np.max(volume)), site_peak_volpct=float(at_probes.max()),
                peak_volpct=dict(zip(PROBES, at_probes.max(axis=0).tolist(), strict=True)),
                site_duration_s=float(np.any(at_probes >= 4., axis=1).sum() * OUTPUT_SECONDS),
                probe_duration_s=dict(zip(PROBES, ((at_probes >= 4.).sum(axis=0) * OUTPUT_SECONDS).tolist(),
                                          strict=True)),
                trace_volpct=at_probes.tolist())


def scalar_metrics(concentration, ijk):
    indices = np.rint(np.array(list(PROBES.values())) / SPACING - .5).astype(int)
    lookup = {tuple(cell): j for j, cell in enumerate(ijk)}
    samples = concentration[:, [lookup[tuple(index)] for index in indices]]
    return trace_metrics(samples, (concentration >= 4.).sum(axis=1) * V)


def sparse_on_wind(wind, ijk, nut, sc):
    from swiftflow_dispersion.transport import face_exchange_rates

    # This stencil uses the same harmonic face conductance as the reference path.
    diffusivity = DM + nut / sc
    faces, diag = face_exchange_rates(GRID, wind, SOLID, (diffusivity,) * 3)
    dims = SOLID.shape
    ids = np.full(dims, -1, dtype=int)
    ids[tuple(ijk.T[::-1])] = np.arange(len(ijk))
    operators = []
    exterior = np.zeros(dims)
    for axis, pos, neg in faces:
        view = np.moveaxis(ids, axis, 0)
        a, b = view[:-1], view[1:]
        mask = (a >= 0) & (b >= 0)
        left, right = a[mask], b[mask]
        operators.append(sparse.coo_matrix((np.r_[pos[1:-1][mask], neg[1:-1][mask]],
                        (np.r_[right, left], np.r_[left, right])), shape=(len(ijk), len(ijk))))
        outer = np.moveaxis(exterior, axis, 0)
        outer[0] += neg[0]
        outer[-1] += pos[-1]
    subset = tuple(ijk.T[::-1])
    return (sum((a.tocsr() for a in operators), sparse.csr_matrix((len(ijk), len(ijk))))
            - sparse.diags(diag[subset])), diag[subset], exterior[subset] * V


def suite(task):
    original, out, cases = task
    pair = cases[0]["wind_from_deg"], cases[0]["wind_ref_m_s"]
    key = f"{pair[0]}_{round(pair[1] * 10)}"
    rans_path = original / "foam" / f"logwind_{key}"
    rans, nut, ijk, decode_s = foam_wind(rans_path)
    setup = config(cases[0])
    prepared = {}
    timings = {"decode_s": decode_s}
    started = perf_counter()
    native = _weather_periods(GRID, SOLID, BOXES, setup["wind"], setup["duration_s"], False)[0][1]
    timings["native_wind_s"] = perf_counter() - started
    cache_start = perf_counter()
    for label, wind, mixing in (("swift", native, None), ("rans", rans, None),
                                ("rans_mix", rans, (DM + nut / SC,) * 3),
                                ("swift_mix", native, (DM + nut / SC,) * 3)):
        cache = out / "winds" / f"{label}_{key}.npz"
        PreparedWind.from_case(setup, wind, mixing).save(cache)
        prepared[label] = PreparedWind.load(cache, setup)
    timings["cache_write_read_s"] = perf_counter() - cache_start
    results = {case["id"]: {} for case in cases}
    rates = np.array([case["rate_kg_s"] for case in cases])
    emission = np.zeros((len(ijk), len(cases)))
    lookup = {tuple(cell): j for j, cell in enumerate(ijk)}
    for j, case in enumerate(cases):
        emission[lookup[tuple(np.floor(np.array(case["position"]) / SPACING).astype(int))], j] = rates[j] / V
    for label, wind in (("rans_reference", rans), ("swift_wind_reference", native)):
        for sc in (BANDS if label == "rans_reference" else (SC,)):
            started = perf_counter()
            op, diag, exits = sparse_on_wind(wind, ijk, nut, sc)
            if label == "rans_reference" and sc == SC:
                reference_op, _, _, _, _, _ = carrier(rans_path)
                residual = (op - reference_op).data
                np.testing.assert_allclose(residual, 0., rtol=0., atol=1.e-12)
            data, _, residual = discretized(op, diag, emission, exits, rates)
            duration = perf_counter() - started
            for j, case in enumerate(cases):
                concentration = np.clip(data[..., j] * COEFF, 0., 100.)
                results[case["id"]][f"{label}_{sc}"] = dict(
                    scalar_metrics(concentration, ijk), mass_residual_kg=float(residual[j]),
                    group_scalar_s=duration)
    with TemporaryDirectory(dir=out) as work:
        for case in cases:
            name = case["id"]
            original_npz = original / "swift" / name / "fields.npz"
            with np.load(original_npz, allow_pickle=False) as a:
                results[name]["swift_base"] = trace_metrics(a["receptor_point_volpct"],
                                                             a["volume_above_4volpct_m3"])
            for label in ("rans", "rans_mix", "swift_mix"):
                target = Path(work) / f"{name}_{label}.npz"
                started = perf_counter()
                summary = run_hydrogen_case(config(case), target, profile=True, prepared_wind=prepared[label])
                elapsed = perf_counter() - started
                with np.load(target, allow_pickle=False) as a:
                    values = trace_metrics(a["receptor_point_volpct"], a["volume_above_4volpct_m3"])
                results[name][label] = dict(values, wall_s=elapsed, timings_s=summary["timings_s"],
                                            mass_residual_kg=summary["balance_error_kg"])
            if pair == (15, .5) and case["position_id"] == "gap" and case["rate_kg_s"] == rates.max():
                cold = config(case)
                cold["source"]["temperature_k_by_interval"] = [20.37]
                cold["plume_coupling"] = {"ground_heat_w_m2_k": 20., "ground_temperature_k": 293.15}
                for label in ("rans_mix", "swift"):
                    for feedback in (False, True):
                        target = Path(work) / f"{name}_{label}_{feedback}.npz"
                        if feedback:
                            cold["plume_coupling"].update(buoyancy_length_m=.75, buoyancy_model="mixture_inertia")
                        else:
                            cold["plume_coupling"] = {"ground_heat_w_m2_k": 20., "ground_temperature_k": 293.15}
                        started = perf_counter()
                        summary = run_hydrogen_case(cold, target, profile=True, prepared_wind=prepared[label])
                        elapsed = perf_counter() - started
                        with np.load(target, allow_pickle=False) as a:
                            values = trace_metrics(a["receptor_point_volpct"], a["volume_above_4volpct_m3"])
                        results[name][f"cold_{label}_{feedback}"] = dict(values, wall_s=elapsed,
                            mass_residual_kg=summary["balance_error_kg"],
                            cold_residual_j=summary["cold_enthalpy_balance_error_j"])
    timings["rans_max_divergence_s_1"] = float(np.abs(divergence(rans, SPACING)).max())
    write(out / f"cross_{key}.json", {"cases": results, "timings": timings})
    print(key, [(name, round(values["rans"]["site_peak_volpct"], 4)) for name, values in results.items()], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    rolls = json.loads((args.original / "cases.json").read_text())
    pairs = sorted({(r["wind_from_deg"], r["wind_ref_m_s"]) for r in rolls})
    groups = [[r for r in rolls if (r["wind_from_deg"], r["wind_ref_m_s"]) == p] for p in pairs]
    (args.output / "winds").mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(suite, [(args.original, args.output, group) for group in groups]))
    write(args.output / "run.json", {"cross_wall_s": perf_counter() - start, "groups": len(groups),
                                     "workers": args.workers})


if __name__ == "__main__":
    main()
