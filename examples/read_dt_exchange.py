"""Read a SwiftFlow Dispersion v2 binary exchange bundle with the Python standard library."""

import argparse
from array import array
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import sys


def _read_array(directory, files, name, code, dtype, shape):
    expected_bytes = math.prod(shape) * ({"d": 8, "f": 4, "B": 1}[code])
    metadata = files[name]
    if metadata["dtype"] != dtype or tuple(metadata["shape"]) != shape or metadata["bytes"] != expected_bytes:
        raise ValueError(f"Invalid layout for {name}")
    path = directory / name
    result = array(code)
    if path.stat().st_size != expected_bytes or result.itemsize * math.prod(shape) != expected_bytes:
        raise ValueError(f"Array file or native item size is incompatible: {name}")
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != metadata["sha256"]:
            raise ValueError(f"Checksum mismatch for {name}")
        stream.seek(0)
        try:
            result.fromfile(stream, math.prod(shape))
        except EOFError as error:
            raise ValueError(f"Truncated array file {name}") from error
        if stream.read(1):
            raise ValueError(f"Trailing bytes in {name}")
    if sys.byteorder != "little":
        result.byteswap()
    return result


def read_exchange(directory):
    """Return the verified wire arrays and manifest, with no engine imports."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    expected_fields = {
        "schema_version": "plumeswift-dt-file-2", "species": "H2", "units": "vol%",
        "axis_order": ["time", "z", "y", "x"], "byte_order": "little", "layout": "C",
        "coordinate_units": "m", "time_origin": "simulation_start",
    }
    if any(manifest.get(key) != expected for key, expected in expected_fields.items()):
        raise ValueError("Unsupported exchange contract")
    frame = manifest["coordinate_frame"]
    bearing = manifest.get("grid_x_bearing_deg", 90.)
    if (not isinstance(bearing, (int, float)) or not math.isfinite(bearing) or not 0 <= bearing < 360
            or frame not in ("local_ENU", "local_rotated_cartesian")
            or (frame == "local_ENU") != (bearing == 90.)):
        raise ValueError("Invalid exchange coordinate frame or grid bearing")
    shape = tuple(manifest["shape"])
    if len(shape) != 4 or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError("Expected nonempty [time,z,y,x] dimensions")
    nt, nz, ny, nx = shape
    files = manifest["files"]
    concentration = _read_array(directory, files, "concentration.f32", "f", "<f4", shape)
    solid = _read_array(directory, files, "solid.u8", "B", "|u1", (nz, ny, nx))
    if any(value not in (0, 1) for value in solid):
        raise ValueError("Solid mask must be binary")
    axes = tuple(_read_array(directory, files, f"{key}.f64", "d", "<f8", (length,))
                 for key, length in zip("xyz", (nx, ny, nz), strict=True))
    if any(not all(map(math.isfinite, axis)) or any(a >= b for a, b in zip(axis[:-1], axis[1:]))
           for axis in axes):
        raise ValueError("Coordinates must be finite and increasing")
    ends = _read_array(directory, files, "t_end_s.f64", "d", "<f8", (nt,))
    averaging = manifest["averaging"]
    if averaging["kind"] != "derived_from_interval_means" or len(averaging["bounds_s"]) != nt:
        raise ValueError("Unsupported time average")
    previous_end = -math.inf
    for (start, end), recorded_end in zip(averaging["bounds_s"], ends, strict=True):
        if not math.isfinite(start) or not math.isfinite(end) or start < previous_end or not start < end == recorded_end:
            raise ValueError("Time bounds are invalid or inconsistent")
        previous_end = end
    missing = 0
    for index, value in enumerate(concentration):
        if solid[index % len(solid)]:
            if not math.isnan(value):
                raise ValueError("Solid cell has an unmasked concentration")
        elif math.isnan(value):
            missing += 1
        elif not 0. <= value <= 100.:
            raise ValueError("Fluid value outside 0..100 vol%")
    if missing != manifest["invalid_fluid_samples"]:
        raise ValueError("Invalid fluid sample count does not match the manifest")
    return manifest, concentration, solid, axes, ends


def read_run_diagnostics(directory, manifest, cell_counts):
    """Validate the optional v2 extension against the parsed field and time bounds."""
    entry = manifest.get("diagnostics")
    if entry is None:
        return None
    schema = "plumeswift-dt-diagnostics-1"
    if entry["file"] != "diagnostics.json" or entry["schema_version"] != schema:
        raise ValueError("Unsupported run diagnostics extension")
    payload = (Path(directory) / "diagnostics.json").read_bytes()
    if len(payload) != entry["bytes"] or sha256(payload).hexdigest() != entry["sha256"]:
        raise ValueError("Run diagnostics checksum or byte count disagrees")
    data = json.loads(payload)
    if data["schema_version"] != schema:
        raise ValueError("Unsupported diagnostics payload schema")
    threshold = data["threshold"]
    volume = threshold["grid_cell_volume_m3"]
    volumes = threshold["volume_m3"]
    if (threshold["volpct"] != 4 or threshold["comparison"] != ">=" or threshold["cells_per_frame"] != cell_counts
            or not math.isfinite(volume) or volume <= 0 or len(volumes) != len(cell_counts)
            or any(not math.isclose(v, cells * volume, rel_tol=1e-10, abs_tol=1e-12)
                   for v, cells in zip(volumes, cell_counts, strict=True))):
        raise ValueError("4 vol% diagnostics disagree with the field")

    bounds = manifest["averaging"]["bounds_s"]
    ids = set()
    for sensor in data["receptors"]:
        identifier = sensor["id"]
        low, high = sensor["lower_xyz_m"], sensor["upper_xyz_m"]
        if (not isinstance(identifier, str) or not identifier or identifier in ids
                or len(low) != 3 or len(high) != 3
                or any(not math.isfinite(a) or not math.isfinite(b) or b <= a
                       for a, b in zip(low, high, strict=True))):
            raise ValueError("Invalid receptor metadata")
        ids.add(identifier)
        trace, coverage = sensor["volpct"], sensor["valid_volume_fraction"]
        if (len(trace) != len(bounds) or len(coverage) != len(bounds)
                or any(not 0 <= f <= 1 or (value is not None) != math.isclose(f, 1., rel_tol=0, abs_tol=1e-10)
                       or (value is not None and not 0 <= value <= 100)
                       for value, f in zip(trace, coverage, strict=True))):
            raise ValueError("Invalid receptor intervals or valid fractions")
        first = next((window for value, window in zip(trace, bounds, strict=True)
                      if value is not None and value >= 4.), None)
        if first != sensor["first_4volpct_window_s"]:
            raise ValueError("Receptor detection window disagrees with its concentration trace")
        if "response" in sensor:
            response = sensor["response"]
            values = response["volpct"]
            t90 = response["t90_s"]
            if (not math.isfinite(t90) or t90 < 0 or len(values) != len(bounds)
                    or any(v is not None and not 0 <= v <= 100 for v in values)
                    or (t90 == 0 and values != trace)):
                raise ValueError("Invalid first-order receptor response")
            first_response = next((window for value, window in zip(values, bounds, strict=True)
                                   if value is not None and value >= 4.), None)
            if first_response != response["first_4volpct_window_s"]:
                raise ValueError("Response detection window disagrees with its concentration trace")

    masses = data["hydrogen_mass_kg"]
    expected = {"supplied", "direct_vapor", "pool_vapor", "retained_liquid", "uncaptured_liquid",
                "retained_vapor", "exited_vapor", "balance_error"}
    if set(masses) != expected or any(not math.isfinite(v) or (k != "balance_error" and v < 0)
                                     for k, v in masses.items()):
        raise ValueError("Hydrogen inventory is invalid")
    residual = masses["supplied"] - sum(masses[key] for key in
                                       ("retained_liquid", "uncaptured_liquid", "retained_vapor", "exited_vapor"))
    if not math.isclose(residual, masses["balance_error"], rel_tol=0., abs_tol=1e-10 * max(1., masses["supplied"])):
        raise ValueError("Hydrogen inventory balance is inconsistent")
    if "timings_s" in data and (set(data["timings_s"]) != {"initialization", "wind", "transport", "diagnostics", "write"}
                               or any(not math.isfinite(v) or v < 0 for v in data["timings_s"].values())):
        raise ValueError("Run timing fields are invalid")
    balances = data.get("coupled_balances", {})
    if "cold_enthalpy_balance_error_j" in balances and not math.isfinite(balances["cold_enthalpy_balance_error_j"]):
        raise ValueError("Cold enthalpy balance must be finite")
    if "momentum_balance_error_ns" in balances:
        error = balances["momentum_balance_error_ns"]
        if len(error) != 3 or any(not math.isfinite(v) for v in error):
            raise ValueError("Jet momentum balance must contain finite xyz components")
    for name in ("vertical_slip_impulse", "vertical_mixture_impulse"):
        if name not in balances:
            continue
        impulse = balances[name]
        fields = ("buoyancy_ns", "drag_ns", "retained_ns", "exited_ns", "balance_error_ns")
        expected = set(fields) | ({"limiter_ns"} if name == "vertical_mixture_impulse" else set())
        if set(impulse) != expected or any(not math.isfinite(v) for v in impulse.values()):
            raise ValueError("Vertical slip impulse fields are invalid")
        source, drag, retained, exited, error = (impulse[key] for key in fields)
        if not math.isclose(source - drag - retained - exited - impulse.get("limiter_ns", 0.), error,
                            rel_tol=0., abs_tol=1e-10 * max(1., abs(source))):
            raise ValueError("Vertical slip impulse balance is inconsistent")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    manifest, values, solid, _, ends = read_exchange(directory)
    stride = len(solid)
    counts = [sum(value >= 4. for value in values[start:start + stride])
              for start in range(0, len(values), stride)]
    report = dict(shape=manifest["shape"], t_end_s=list(ends), solid_cells=sum(solid),
                  invalid_fluid_samples=manifest["invalid_fluid_samples"], cells_at_or_above_4volpct=counts)
    diagnostics = read_run_diagnostics(directory, manifest, counts)
    if diagnostics is not None:
        report["diagnostics"] = diagnostics
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
