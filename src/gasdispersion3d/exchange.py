"""Portable wire export for the independent hydrogen diagnostic."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .receptors import _intervals, first_detection_window, first_order_response

_DIAGNOSTIC_SCHEMA = "plumeswift-dt-diagnostics-1"
_MASS_FIELDS = {
    "supplied": "release_supplied_kg",
    "direct_vapor": "direct_vapor_kg",
    "pool_vapor": "pool_vapor_kg",
    "retained_liquid": "retained_liquid_kg",
    "uncaptured_liquid": "uncaptured_liquid_kg",
    "retained_vapor": "retained_vapor_kg",
    "exited_vapor": "exited_vapor_kg",
    "balance_error": "balance_error_kg",
}


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _run_diagnostics(archive, case, summary, values, bounds, axes):
    spacing = np.asarray(case["spacing_m"], dtype=float)
    if (spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0)
            or any(not np.allclose(np.diff(axis), width, rtol=1e-9, atol=1e-12)
                   for axis, width in zip(axes, spacing, strict=True))):
        raise ValueError("Case spacing does not match exchange coordinates")
    cell_volume = float(np.prod(spacing))
    counts = (values >= 4).sum(axis=(1, 2, 3))
    volumes = cell_volume * counts
    stored_volumes = archive["volume_above_4volpct_m3"]
    if stored_volumes.shape != volumes.shape or not np.allclose(volumes, stored_volumes, rtol=1e-10, atol=1e-12):
        raise ValueError("Recorded 4 vol% volume does not match the concentration field")

    masses = {name: float(summary[key]) for name, key in _MASS_FIELDS.items()}
    if not all(np.isfinite(list(masses.values()))) or any(value < 0 for key, value in masses.items() if key != "balance_error"):
        raise ValueError("Hydrogen inventory contains an invalid mass")
    residual = masses["supplied"] - sum(masses[key] for key in
                                       ("retained_liquid", "uncaptured_liquid", "retained_vapor", "exited_vapor"))
    if not np.isclose(residual, masses["balance_error"], rtol=0., atol=1e-10 * max(1., masses["supplied"])):
        raise ValueError("Hydrogen balance is inconsistent with the recorded inventories")

    receptors = []
    stations = case.get("receptors", [])
    if stations:
        ids = archive["receptor_id"].tolist()
        sensor_values = archive["receptor_volpct"]
        coverage = archive["receptor_valid_volume_fraction"]
        if (ids != [station["id"] for station in stations] or len(set(ids)) != len(ids)
                or sensor_values.shape != (len(bounds), len(stations)) or coverage.shape != sensor_values.shape):
            raise ValueError("Receptor identifiers, lengths, or case metadata do not match")
        finite = np.isfinite(sensor_values)
        if (np.isinf(sensor_values).any() or np.any((sensor_values[finite] < 0) | (sensor_values[finite] > 100))
                or not np.isfinite(coverage).all() or np.any((coverage < 0) | (coverage > 1))
                or not np.array_equal(finite, np.isclose(coverage, 1., rtol=0., atol=1e-10))):
            raise ValueError("Receptor values or their coverage fractions are invalid")
        expected_times = np.asarray([station.get("response_t90_s", np.nan) for station in stations], dtype=float)
        has_response = np.isfinite(expected_times).any()
        if has_response:
            responses, response_times = archive["receptor_response_volpct"], archive["receptor_response_t90_s"]
            if (responses.shape != sensor_values.shape or not np.array_equal(response_times, expected_times, equal_nan=True)
                    or not np.isnan(responses[:, np.isnan(response_times)]).all()):
                raise ValueError("Receptor response metadata does not match the input")
        elif {"receptor_response_volpct", "receptor_response_t90_s"}.intersection(archive.files):
            raise ValueError("Response parameters are required for the archived receptor data")
        for index, (station, trace, fraction) in enumerate(zip(stations, sensor_values.T, coverage.T, strict=True)):
            receptor = dict(
                id=station["id"], lower_xyz_m=station["lower_xyz_m"], upper_xyz_m=station["upper_xyz_m"],
                volpct=[float(value) if np.isfinite(value) else None for value in trace],
                valid_volume_fraction=fraction.tolist(), first_4volpct_window_s=first_detection_window(trace, bounds),
            )
            if has_response and np.isfinite(expected_times[index]):
                t90 = float(expected_times[index])
                response = responses[:, index]
                if not np.array_equal(response, first_order_response(trace, bounds, t90), equal_nan=True):
                    raise ValueError("Archived response does not match the sensor trace and T90")
                receptor["response"] = dict(
                    t90_s=t90, volpct=[float(v) if np.isfinite(v) else None for v in response],
                    first_4volpct_window_s=first_detection_window(response, bounds),
                )
            receptors.append(receptor)
    elif any(key in archive for key in ("receptor_id", "receptor_volpct", "receptor_valid_volume_fraction")):
        raise ValueError("Case receptor geometry is required for the sensor data")

    diagnostic = dict(
        schema_version=_DIAGNOSTIC_SCHEMA,
        threshold=dict(volpct=4., comparison=">=", grid_cell_volume_m3=cell_volume,
                       cells_per_frame=counts.tolist(), volume_m3=volumes.tolist()),
        receptors=receptors, hydrogen_mass_kg=masses,
    )
    if "timings_s" in summary:
        diagnostic["timings_s"] = {key: float(summary["timings_s"][key])
                                   for key in ("initialization", "wind", "transport", "diagnostics", "write")}
    balances = {key: summary[key] for key in ("cold_enthalpy_balance_error_j", "momentum_balance_error_ns",
                                              "vertical_slip_impulse", "vertical_mixture_impulse") if key in summary}
    if balances:
        diagnostic["coupled_balances"] = balances
    return diagnostic


def export_diagnostic(source, destination, *, case=None, summary=None):
    """Publish core v2 arrays and optional provenance-matched run diagnostics."""
    if (case is None) != (summary is None):
        raise ValueError("Supply both the original case and the run summary for exchange diagnostics")
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    with np.load(source, allow_pickle=False) as archive:
        values = np.asarray(archive["h2_volpct_from_mean"], dtype="<f4")
        solid = archive["solid"]
        bounds = _intervals(archive["time_bounds_s"])
        axes = [np.asarray(archive[key], dtype="<f8") for key in "xyz"]
        bearing = float(archive["grid_x_bearing_deg"].item()) if "grid_x_bearing_deg" in archive else 90.
        diagnostics = _run_diagnostics(archive, case, summary, values, bounds, axes) if case is not None else None
    if (not np.isfinite(bearing) or not 0 <= bearing < 360
            or (case is not None and bearing != case.get("wind", {}).get("grid_x_bearing_deg", 90.))):
        raise ValueError("Exchange grid bearing is invalid or differs from the case")
    if any(axis.ndim != 1 or not len(axis) or not np.isfinite(axis).all()
           or np.any(np.diff(axis) <= 0) for axis in axes):
        raise ValueError("Diagnostic coordinates must be finite and increasing")
    expected = tuple(len(axis) for axis in reversed(axes))
    if (not len(bounds) or values.shape != (len(bounds), *expected)
            or solid.shape != expected or solid.dtype != np.bool_):
        raise ValueError("Diagnostic field, mask, axes and time bounds disagree")
    finite = np.isfinite(values)
    if np.any((values[finite] < 0) | (values[finite] > 100)) or np.isinf(values).any():
        raise ValueError("Concentration must be in [0,100] or NaN")
    if np.any(finite[:, solid]):
        raise ValueError("Solid cells must have masked concentration")
    arrays = {
        "concentration.f32": values, "solid.u8": solid.astype("u1"),
        "x.f64": axes[0], "y.f64": axes[1], "z.f64": axes[2],
        "t_end_s.f64": np.asarray(bounds[:, 1], dtype="<f8"),
    }
    manifest = dict(
        schema_version="plumeswift-dt-file-2", species="H2", units="vol%",
        axis_order=["time", "z", "y", "x"], shape=list(values.shape), byte_order="little",
        layout="C", coordinate_frame="local_ENU", coordinate_units="m", site_georeferencing=None,
        time_origin="simulation_start", render_smoothing=False,
        averaging=dict(kind="derived_from_interval_means", bounds_s=bounds.tolist(),
                       operation="thermodynamic conversion of mean transported fields"),
        missing_encoding=dict(solid="NaN with solid=1", invalid_fluid="NaN with solid=0"),
        invalid_fluid_samples=int(np.count_nonzero(~finite[:, ~solid])),
        source_npz_sha256=_sha256(source), files={},
    )
    if bearing != 90.:
        manifest.update(coordinate_frame="local_rotated_cartesian", grid_x_bearing_deg=bearing)
    with TemporaryDirectory(dir=destination.parent, prefix=".plumeswift-exchange-") as temp:
        work = Path(temp) / "bundle"
        work.mkdir()
        for name, array in arrays.items():
            path = work / name
            array.tofile(path)
            manifest["files"][name] = dict(dtype=array.dtype.str, shape=list(array.shape),
                                           bytes=path.stat().st_size, sha256=_sha256(path))
        if diagnostics is not None:
            path = work / "diagnostics.json"
            path.write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            manifest["diagnostics"] = dict(file=path.name, schema_version=_DIAGNOSTIC_SCHEMA,
                                           bytes=path.stat().st_size, sha256=_sha256(path))
        (work / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        if destination.exists():
            raise FileExistsError(destination)
        work.rename(destination)
    return manifest
