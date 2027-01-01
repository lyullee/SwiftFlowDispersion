"""Run independent hydrogen cases in separate worker processes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _load_cases(manifest):
    entries = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("The batch manifest must be a nonempty JSON array")
    cases = {}
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or entry.keys() not in ({"id", "input"}, {"id", "input", "wind_cache"}):
            raise ValueError("Each entry requires id and input, with optional wind_cache")
        name, filename = entry["id"], entry["input"]
        if (not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name) is None
                or name.casefold() in seen):
            raise ValueError(f"Invalid or duplicate batch case id: {name!r}")
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"Case {name!r} needs a JSON input path")
        case = json.loads((manifest.parent / filename).read_text(encoding="utf-8-sig"))
        if not isinstance(case, dict):
            raise ValueError(f"Case {name!r} must be a JSON object")
        path = entry.get("wind_cache")
        if "wind_cache" in entry and (not isinstance(path, str) or not path):
            raise ValueError(f"Case {name!r} needs a wind cache file path")
        cases[name] = (case, (manifest.parent / path).resolve() if path is not None else None)
        seen.add(name.casefold())
    return cases


@lru_cache(maxsize=4)
def _load_wind(path, key):
    from .wind_library import PreparedWind

    cells, spacing, boxes, weather, neutral_mixing = json.loads(key)
    return PreparedWind.load(path, dict(cells=cells, spacing_m=spacing, boxes=boxes,
                                        wind=weather, neutral_mixing=neutral_mixing))


# Every spawned worker retains the latest compatible refined setup.
_refined_setup_cache = {}


def _run_case(directory, case, export, profile, cache_path):
    from .scenario import run_hydrogen_case

    directory.mkdir()
    _write_json(directory / "case.json", case)
    if "refinement" in case:
        from .refined_scenario import run_refined_case

        if cache_path is not None or export:
            raise ValueError("Refined batch cases use leaf NPZ output and an internally projected wind history")
        summary = run_refined_case(case, directory / "field.npz", profile=profile, setup_cache=_refined_setup_cache)
    else:
        wind = None
        if cache_path is not None:
            from .wind_library import _key

            wind = _load_wind(cache_path, _key(case))
        summary = run_hydrogen_case(case, directory / "field.npz", profile=profile, prepared_wind=wind)
    timings = {}
    if export:
        from .exchange import export_diagnostic

        start = perf_counter()
        exchange = export_diagnostic(directory / "field.npz", directory / "exchange", case=case, summary=summary)
        summary["exchange_schema_version"] = exchange["schema_version"]
        if profile:
            timings["exchange"] = perf_counter() - start
    _write_json(directory / "summary.json", summary)
    return dict(summary.get("timings_s", {}), **timings)


def run_batch(manifest, destination, *, workers=1, export=False, profile=False):
    """Publish one output directory after every input case succeeds."""
    started = perf_counter()
    manifest = Path(manifest)
    destination = Path(destination)
    if type(workers) is not int or workers < 1:
        raise ValueError("Worker count must be positive")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    cases = _load_cases(manifest)
    process_count = min(workers, len(cases))
    if sys.platform == "win32":
        process_count = min(process_count, 61)
    with TemporaryDirectory(dir=destination.parent, prefix=".lh2-batch-") as stage:
        output = Path(stage) / "results"
        output.mkdir()
        with ProcessPoolExecutor(max_workers=process_count, mp_context=get_context("spawn")) as pool:
            jobs = {name: pool.submit(_run_case, output / f"case-{name}", case, export, profile, cache_path)
                    for name, (case, cache_path) in cases.items()}
            rows = {name: dict(directory=f"case-{name}", timings_s=job.result())
                    for name, job in jobs.items()}
        report = dict(workers=process_count, case_count=len(cases), exchange=export, cases=rows,
                      batch_wall_s=perf_counter() - started)
        _write_json(output / "batch.json", report)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        output.rename(destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON array of case IDs and input paths")
    parser.add_argument("destination", type=Path, help="New directory under an existing parent")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--exchange", action="store_true", help="Create digital-twin exchange data for each case")
    parser.add_argument("--profile", action="store_true", help="Record per-case phase timings")
    args = parser.parse_args()
    report = run_batch(args.manifest, args.destination, workers=args.workers, export=args.exchange,
                       profile=args.profile)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
