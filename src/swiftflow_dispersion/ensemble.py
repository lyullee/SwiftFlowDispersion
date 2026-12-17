"""Empirical joint wind scenarios for the hydrogen digital-twin interface."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .scenario import _write_field_archive, run_hydrogen_case
from .transport import CartesianGrid
from .wind import prepare_wind_projection, rasterize_boxes


@dataclass(frozen=True)
class WindMember:
    speed_m_s: float
    from_deg: float
    weight: float
    observations: int


def empirical_members(observations, count=5):
    """Partition measured vectors and use a real sample from each group.

    The documented input columns are speed and meteorological from azimuth
    at the case reference height. Sort on the main component of variation in
    the Cartesian vectors so the split accounts for both angle and speed.
    """
    values = np.asarray(observations, dtype=float)
    if (type(count) is not int or count < 1 or values.ndim != 2 or values.shape[1] != 2
            or len(values) < count or not np.isfinite(values).all()
            or (values[:, 0] < 0.).any() or ((values[:, 1] < 0.) | (values[:, 1] >= 360.)).any()):
        raise ValueError("Expected at least one finite speed/azimuth pair per wind member")
    angle = np.deg2rad(values[:, 1])
    wind = -values[:, :1] * np.column_stack((np.sin(angle), np.cos(angle)))
    centered = wind - wind.mean(axis=0)
    _, eigenvectors = np.linalg.eigh(centered.T @ centered)
    direction = eigenvectors[:, -1]
    direction = direction * np.copysign(1., direction[np.argmax(abs(direction))])
    order = np.argsort(centered @ direction, kind="stable")
    members = []
    for group in np.array_split(order, count):
        distance = np.sum((wind[group] - wind[group].mean(axis=0))**2, axis=1)
        index = group[np.argmin(distance)]
        members.append(WindMember(float(values[index, 0]), float(values[index, 1]), len(group) / len(values), len(group)))
    return tuple(members)


def ensemble_statistics(values, weights):
    """Return weighted empirical P10/P50/P90, 4 vol% probability and weight coverage."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (not values.ndim or values.shape[0] < 1 or weights.shape != values.shape[:1]
            or not np.isfinite(weights).all() or min(weights) <= 0. or not np.isclose(weights.sum(), 1.)):
        raise ValueError("Weights must be positive and sum to one along the member axis")
    weights = weights.reshape((len(weights),) + (1,) * (values.ndim - 1))
    valid = np.isfinite(values)
    available = np.sum(weights * valid, axis=0)
    chance = np.divide(np.sum(weights * (valid & (values >= 4.)), axis=0), available,
                       out=np.full_like(available, np.nan), where=available > 0.)
    order = np.argsort(np.where(valid, values, np.inf), axis=0)
    sorted_values = np.take_along_axis(values, order, axis=0)
    cumulative = np.cumsum(np.take_along_axis(weights * valid, order, axis=0), axis=0)
    quantiles = []
    for probability in (.10, .50, .90):
        index = np.argmax(cumulative >= probability * available, axis=0)
        value = np.take_along_axis(sorted_values, index[None], axis=0)[0]
        quantiles.append(np.where(available > 0., value, np.nan))
    return (*quantiles, chance, available)


def _prepare_case_plan(case):
    boxes = case.get("boxes", [])
    if not boxes:
        return None
    grid = CartesianGrid(tuple(case["cells"]), tuple(case["spacing_m"]))
    return prepare_wind_projection(grid, rasterize_boxes(grid, boxes))


_worker_plan = None


def _prepare_worker(case, reuse):
    global _worker_plan
    _worker_plan = _prepare_case_plan(case) if reuse else None


def _run_member(case, member, output, wind_plan):
    model = dict(case)
    weather = dict(case["wind"])
    weather.pop("periods", None)
    weather.pop("lower_observation", None)
    weather.update(speed_m_s=member.speed_m_s, from_deg=member.from_deg)
    model["wind"] = weather
    return run_hydrogen_case(model, output, profile=True, wind_plan=wind_plan)["timings_s"]


def _run_worker(case, member, output):
    return _run_member(case, member, output, _worker_plan)


class WindEnsembleSession:
    """Reuse workers and wind plans across observed-wind updates for one site."""

    def __init__(self, case, *, workers=1, reuse_projection=True):
        if type(workers) is not int or workers < 1:
            raise ValueError("Worker count must be positive")
        self.case = deepcopy(case)
        self.workers = min(workers, 61)
        self.reuse_projection = reuse_projection
        self._active = False
        self._executor = None
        self._plan = None

    def __enter__(self):
        if self._active:
            raise RuntimeError("Wind ensemble session is already active")
        if self.workers == 1 and self.reuse_projection:
            self._plan = _prepare_case_plan(self.case)
        if self.workers > 1:
            self._executor = ProcessPoolExecutor(max_workers=self.workers, mp_context=get_context("spawn"),
                                                 initializer=_prepare_worker,
                                                 initargs=(self.case, self.reuse_projection))
        self._active = True
        return self

    def __exit__(self, *_):
        if self._executor is not None:
            self._executor.shutdown(cancel_futures=True)
        self._executor = self._plan = None
        self._active = False

    def refresh(self, observations, output, *, count=5, output_mode=None):
        """Write a new update using the supplied recent measurements."""
        if not self._active:
            raise RuntimeError("Enter the wind ensemble session before refreshing it")
        case = self.case if output_mode is None else dict(self.case, output_mode=output_mode)
        return _execute_ensemble(case, observations, output, count, self.workers, self._executor, self._plan)


def run_wind_ensemble(case, observations, output, *, count=5, workers=1, reuse_projection=True):
    """Run the unchanged hydrogen source for each recent observed wind scenario."""
    if type(count) is not int or count < 1:
        raise ValueError("Wind member count must be positive")
    if type(workers) is not int or workers < 1:
        raise ValueError("Worker count must be positive")
    with WindEnsembleSession(case, workers=min(workers, count), reuse_projection=reuse_projection) as session:
        return session.refresh(observations, output, count=count)


def _execute_ensemble(case, observations, output, count, workers, executor, wind_plan):
    members = empirical_members(observations, count)
    weights = np.array([member.weight for member in members])
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    started = perf_counter()
    with TemporaryDirectory(dir=output.parent, prefix=".wind-ensemble-") as temporary:
        paths = [Path(temporary) / f"member-{i}.npz" for i in range(count)]
        if executor is None:
            timings = [_run_member(case, member, path, wind_plan) for member, path in zip(members, paths, strict=True)]
        else:
            futures = [executor.submit(_run_worker, case, member, path)
                       for member, path in zip(members, paths, strict=True)]
            try:
                timings = [job.result() for job in futures]
            except BaseException:
                for job in futures:
                    job.cancel()
                # Keep the temporary directory alive until running workers finish.
                from concurrent.futures import wait

                wait(futures)
                raise
        aggregation_started = perf_counter()
        with np.load(paths[0], allow_pickle=False) as first:
            coordinates = [name for name in ("time_bounds_s", "receptor_time_bounds_s", "receptor_id",
                                             "x", "y", "z", "solid", "x_m", "y_m", "z_m",
                                             "grid_x_bearing_deg", "solid_mask") if name in first]
            result = {name: first[name] for name in coordinates}
            fields = [name for name in ("h2_volpct_from_mean", "receptor_volpct", "receptor_point_volpct",
                                       "receptor_response_volpct", "receptor_with_jet_volpct",
                                       "receptor_with_jet_response_volpct") if name in first]
        for field in fields:
            arrays = []
            for path in paths:
                with np.load(path, allow_pickle=False) as sample:
                    for name in coordinates:
                        np.testing.assert_array_equal(sample[name], result[name])
                    arrays.append(sample[field])
            keys = ("p10_volpct", "p50_volpct", "p90_volpct", "probability_at_least_4volpct", "weight_coverage")
            result.update({f"{field}__{key}": value.astype(np.float32)
                           for key, value in zip(keys, ensemble_statistics(arrays, weights), strict=True)})
        result.update(member_weights=weights, member_speed_m_s=[m.speed_m_s for m in members],
                      member_from_deg=[m.from_deg for m in members], member_observations=[m.observations for m in members])
        _write_field_archive(output, case.get("output_compression_level", 6), **result)
    return dict(workers=min(workers, count), count=count, wall_s=perf_counter() - started,
                aggregation_s=perf_counter() - aggregation_started, modeled_fields=fields, member_timings_s=timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Hydrogen scenario JSON")
    parser.add_argument("observations", type=Path, help="JSON rows [speed in m/s, from azimuth in degrees]")
    parser.add_argument("output", type=Path, help="New percentile and exceedance NPZ archive")
    parser.add_argument("--members", default=5, type=int)
    parser.add_argument("--workers", default=1, type=int)
    args = parser.parse_args()
    case = json.loads(args.case.read_text(encoding="utf-8-sig"))
    observations = json.loads(args.observations.read_text(encoding="utf-8-sig"))
    print(json.dumps(run_wind_ensemble(case, observations, args.output, count=args.members, workers=args.workers),
                     allow_nan=False))


if __name__ == "__main__":
    main()
