"""Portable wire export for the independent hydrogen diagnostic."""

import hashlib
import json
from math import isfinite, prod
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from zipfile import ZIP_STORED

import numpy as np

from .receptors import _intervals, first_detection_window, first_order_response

_DIAGNOSTIC_SCHEMA = "plumeswift-dt-diagnostics-1"
_PREVIEW_FIELDS = ("h2_volpct_from_mean", "temperature_k")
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


def _latest_preview_members(fields):
    return {f"latest_{name}": fields[name][-1] for name in _PREVIEW_FIELDS}


def _read_last_volume(archive, name):
    """Load one [z, y, x] C-order frame from a full field archive member."""
    member = archive.zip.getinfo(f"{name}.npy")
    with archive.zip.open(member) as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            return archive[name][-1].copy()
        if fortran or len(shape) != 4 or shape[0] <= 0 or dtype.kind != "f":
            return archive[name][-1].copy()
        frame_bytes = prod(shape[1:]) * dtype.itemsize
        header_bytes = stream.tell()
        if header_bytes + shape[0] * frame_bytes != member.file_size:
            raise ValueError(f"Field member size does not match its header: {name}")
        skip = (shape[0] - 1) * frame_bytes
        if member.compress_type == ZIP_STORED:
            stream.seek(skip, 1)
        else:
            # Deflate is sequential. Bound the temporary output while discarding older frames.
            while skip:
                skipped = stream.read(min(skip, 256 * 1024))
                if not skipped:
                    raise ValueError(f"Truncated field before its latest frame: {name}")
                skip -= len(skipped)
        frame = np.empty(shape[1:], dtype=dtype)
        if frame_bytes and stream.readinto(memoryview(frame).cast("B")) != frame_bytes:
            raise ValueError(f"Truncated latest field member: {name}")
        return frame


def read_latest_field(source):
    """Read the latest 3D field from a full archive or a standalone preview."""
    with np.load(source, allow_pickle=False) as archive:
        if not all(name in archive for name in (*_PREVIEW_FIELDS, "volume_above_4volpct_m3")):
            raise ValueError("Expected a SwiftFlow field or preview NPZ")
        standalone = "latest_field_schema_version" in archive
        if standalone and archive["latest_field_schema_version"].item() != 1:
            raise ValueError("Unsupported latest field preview version")
        fields = {}
        for name in _PREVIEW_FIELDS:
            preview = f"latest_{name}"
            if standalone:
                fields[name] = archive[name]
            else:
                fields[name] = archive[preview] if preview in archive else _read_last_volume(archive, name)
        fields.update({name: archive[name] for name in ("x", "y", "z", "solid")})
        bounds = archive["time_bounds_s"]
        volume = archive["volume_above_4volpct_m3"]
        fields["time_bounds_s"] = bounds if standalone else bounds[-1]
        fields["volume_above_4volpct_m3"] = float(volume if standalone else volume[-1])
        fields["grid_x_bearing_deg"] = float(archive.get("grid_x_bearing_deg", 90.))
    return fields


def export_latest_field(source, destination, *, replace_timeout_s=0.25):
    """Write a standalone preview and retry a briefly shared Windows destination.

    replace_timeout_s bounds retries after the archive is staged. A value of
    zero attempts publication once. An unsuccessful replacement leaves the
    previous preview available.
    """
    if not isfinite(replace_timeout_s) or replace_timeout_s < 0.:
        raise ValueError("Preview replacement timeout must be finite and nonnegative")
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve() or (destination.exists() and source.samefile(destination)):
        raise ValueError("The preview destination must differ from the field archive")
    frame = read_latest_field(source)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "preview.npz"
        np.savez_compressed(staged, latest_field_schema_version=1, **frame)
        deadline = monotonic() + replace_timeout_s
        while True:
            try:
                staged.replace(destination)
                break
            except PermissionError as exc:
                # The Windows runtime can report either access denied or a
                # sharing violation when a reader has the old file open.
                remaining = deadline - monotonic()
                if getattr(exc, "winerror", None) not in (5, 32, 33) or remaining <= 0.:
                    raise
                sleep(min(0.01, remaining))


def summarize_threshold_window(concentration_volpct, time_bounds_s, solid, *, threshold_volpct=4.):
    """Return the union and per-cell duration of thresholded interval means.

    The input has [time, z, y, x] order and contiguous time bounds. A saved
    interval counts for its entire duration if its mean reaches the threshold.
    The summary cannot resolve exceedances within a saved interval.
    """
    values = np.asarray(concentration_volpct)
    bounds = _intervals(time_bounds_s)
    solid = np.asarray(solid, dtype=bool)
    if values.ndim != 4 or values.shape != (len(bounds), *solid.shape) or not len(bounds):
        raise ValueError("Expected at least one concentration frame on the supplied 3D grid")
    if not np.allclose(bounds[:-1, 1], bounds[1:, 0], rtol=0., atol=1e-9):
        raise ValueError("Threshold summary requires contiguous saved intervals")
    if not np.isfinite(threshold_volpct) or not 0. < threshold_volpct <= 100.:
        raise ValueError("Expected a positive concentration threshold at most 100 vol%")
    duration = np.zeros(solid.shape)
    fluid = ~solid
    for frame, seconds in zip(values, bounds[:, 1] - bounds[:, 0], strict=True):
        known = frame[fluid]
        if not np.isfinite(known).all() or (known < 0.).any() or (known > 100.).any():
            raise ValueError("Fluid cells must contain known concentrations in vol%")
        duration += ((frame >= threshold_volpct) & fluid) * seconds
    return dict(time_bounds_s=np.array([bounds[0, 0], bounds[-1, 1]]),
                threshold_volpct=float(threshold_volpct), ever=duration > 0., duration_s=duration)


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
        if "latest_field_schema_version" in archive:
            raise ValueError("Full field history is required for diagnostic exchange; use the preview NPZ directly")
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
