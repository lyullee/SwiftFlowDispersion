"""Run a hydrogen JSON case or a synthetic passive-scalar smoke test."""

import argparse
import json
from pathlib import Path

import numpy as np

from .transport import CartesianGrid, run_uniform_wind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output NPZ path")
    parser.add_argument("--case", type=Path, help="Hydrogen scenario JSON")
    parser.add_argument("--exchange-dir", type=Path, help="Write a new digital-twin exchange directory")
    parser.add_argument("--profile", action="store_true", help="Report phase timings for a hydrogen case")
    wind_options = parser.add_mutually_exclusive_group()
    wind_options.add_argument("--wind-cache", type=Path, help="Load a compatible stationary face wind")
    wind_options.add_argument("--save-wind-cache", type=Path, help="Build and store the case's stationary face wind")
    args = parser.parse_args()
    if args.case is None and (args.wind_cache is not None or args.save_wind_cache is not None):
        parser.error("Wind cache options require --case")
    cache_path = args.wind_cache or args.save_wind_cache
    if cache_path is not None and cache_path.resolve() in {args.output.resolve(), args.case.resolve()}:
        parser.error("The cache path must differ from the scenario and output paths")
    if args.save_wind_cache is not None and args.save_wind_cache.exists():
        parser.error("--save-wind-cache requires a new file")
    if args.profile and args.case is None:
        parser.error("--profile requires --case")
    if args.exchange_dir is not None and args.case is None:
        parser.error("--exchange-dir requires --case")
    if args.exchange_dir is not None and (args.exchange_dir.exists() or not args.exchange_dir.parent.is_dir()):
        parser.error("--exchange-dir must be a new directory under an existing parent")
    if args.case is not None:
        from .scenario import run_hydrogen_case

        case = json.loads(args.case.read_text(encoding="utf-8"))
        if "refinement" in case and (cache_path is not None or args.exchange_dir is not None):
            parser.error("Refined cases use leaf NPZ output and an internally projected wind history")
        if args.exchange_dir is not None and case.get("output_mode") == "latest":
            parser.error("--exchange-dir requires the full field history; latest NPZ is already a standalone preview")
        wind = None
        if cache_path is not None:
            from .wind_library import PreparedWind

            if args.wind_cache is not None:
                wind = PreparedWind.load(cache_path, case)
            else:
                wind = PreparedWind.build(case)
                wind.save(cache_path)
        summary = run_hydrogen_case(case, args.output, profile=args.profile, prepared_wind=wind)
        if args.exchange_dir is not None:
            from .exchange import export_diagnostic

            contract = export_diagnostic(args.output, args.exchange_dir, case=case, summary=summary)
            summary["exchange_schema_version"] = contract["schema_version"]
        print(json.dumps(summary, allow_nan=False))
        return
    result = run_uniform_wind(
        CartesianGrid((16, 8, 6), (1.0, 1.0, 1.0)),
        wind_xyz_m_s=(2.0, 0.0, 0.0),
        source_cell_xyz=(1, 3, 1),
        rate_kg_s=1.0,
        release_end_s=2.0,
        duration_s=12.0,
        output_interval_s=1.0,
        max_step_s=0.25,
    )
    x, y, z = result.centers_xyz_m
    with args.output.open("xb") as destination:
        np.savez_compressed(
            destination, mass_concentration_kg_m3=result.concentration_kg_m3,
            time_bounds_s=result.time_bounds_s, x_m=x, y_m=y, z_m=z,
        )
    print(json.dumps({
        "shape": result.concentration_kg_m3.shape,
        "emitted_kg": result.emitted_kg,
        "retained_kg": result.retained_kg,
        "exited_kg": result.exited_kg,
        "balance_error_kg": result.balance_error_kg,
    }))


if __name__ == "__main__":
    main()
