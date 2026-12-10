"""Cell-based continuous-time random walks for conservative passive transport."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .transport import TransportResult, face_exchange_rates


@dataclass(frozen=True)
class ParticleTransport:
    """Interval-mean hydrogen mass and signed sensible enthalpy deficit."""

    mass: TransportResult
    cold_content_j_m3: np.ndarray
    count: int
    emitted_cold_j: float
    retained_cold_j: float
    exited_cold_j: float


def _launch_segments(grid, solid, sources, duration, budget):
    segments = []
    for cell, history, cold_per_kg in sources:
        if (len(cell) != 3 or any(not isinstance(i, Integral) or not 0 <= i < n
                                  for i, n in zip(cell, grid.cells, strict=True))):
            raise ValueError("Particle source needs a valid cell index")
        indices = tuple(reversed(cell))
        if solid[indices] or history.edges_s[-1] > duration or not np.isfinite(cold_per_kg):
            raise ValueError("Particle source must be in fluid with valid timing and enthalpy")
        flat = np.ravel_multi_index(indices, solid.shape)
        for start, end, rate in zip(history.edges_s[:-1], history.edges_s[1:], history.rates_kg_s, strict=True):
            if rate > 0:
                segments.append((flat, start, end, rate * (end - start), cold_per_kg))
    if not segments:
        return np.empty(0, dtype=np.int64), np.empty((0, 4)), np.empty(0, dtype=np.int64)
    if len(segments) > budget:
        raise ValueError("Particle budget is smaller than the number of active source intervals")
    cells = np.array([segment[0] for segment in segments], dtype=np.int64)
    release = np.array([segment[1:] for segment in segments])
    masses = release[:, 2]
    total_mass = masses.sum()
    if not np.isfinite(total_mass) or np.any(masses <= 0):
        raise ValueError("Source interval masses must be finite and positive")
    proportional = (budget - len(segments)) * (masses / total_mass)
    counts = np.floor(proportional).astype(np.int64) + 1
    extra = budget - counts.sum()
    remainder_order = np.argsort(-(proportional - np.floor(proportional)), kind="stable")
    counts[remainder_order[:extra]] += 1
    return cells, release, counts


def _jump_tables(grid, periods, solid):
    """Flatten face rates and their neighbors. A neighbor of −1 is exterior."""
    neighbors = np.full((solid.size, 6), -1, dtype=np.int64)
    ids = np.arange(solid.size).reshape(solid.shape)
    for component, axis in enumerate((2, 1, 0)):
        along = np.moveaxis(ids, axis, 0)
        neighbors[along[:-1], 2 * component] = along[1:]
        neighbors[along[1:], 2 * component + 1] = along[:-1]
    tables = np.empty((len(periods), solid.size, 6))
    for index, (_, wind, diffusivity) in enumerate(periods):
        faces, _ = face_exchange_rates(grid, wind, solid, diffusivity)
        for component, (axis, outgoing_high, outgoing_low) in enumerate(faces):
            tables[index, :, 2 * component] = np.moveaxis(outgoing_high[1:], 0, axis).ravel()
            tables[index, :, 2 * component + 1] = np.moveaxis(outgoing_low[:-1], 0, axis).ravel()
    np.cumsum(tables, axis=-1, out=tables)
    if not np.isfinite(tables).all():
        raise ValueError("Particle transition rates must be finite")
    return neighbors, tables


def run_particles(grid, wind_periods, solid, sources, *, duration_s, output_interval_s,
                  count, seed=0):
    """Release mass-weighted walkers with exponential cell residence times.

    Each source is (cell_xyz, ReleaseHistory, sensible_deficit_j_kg).
    Each wind period is (end_s, FaceWind, diffusivity_xyz_m2_s). At a wind
    change, draw a new wait from the new rates. At a reporting boundary,
    split the residence integral without changing the trajectory.
    """
    if (not np.isfinite([duration_s, output_interval_s]).all() or min(duration_s, output_interval_s) <= 0
            or not isinstance(count, Integral) or isinstance(count, bool) or count <= 0):
        raise ValueError("Invalid particle count or output schedule")
    periods = tuple(wind_periods)
    ends = np.array([period[0] for period in periods], dtype=float)
    if not len(ends) or not np.isfinite(ends).all() or ends[0] <= 0 or np.any(np.diff(ends) <= 0) or ends[-1] < duration_s:
        raise ValueError("Wind periods must be increasing and cover the run")
    if solid.shape != grid.cells[::-1] or solid.dtype != np.bool_:
        raise ValueError("Expected a Boolean solid mask matching the grid")

    cells, segments, allocation = _launch_segments(grid, solid, sources, duration_s, count)
    neighbors, cumulative = _jump_tables(grid, periods, solid)
    endpoints = np.r_[np.arange(output_interval_s, duration_s, output_interval_s), duration_s]
    starts = np.r_[0., endpoints[:-1]]
    from .particle_kernel import walk

    fields, retained_mass, exited_mass, retained_cold, exited_cold = walk(
        cells, segments, allocation, neighbors, cumulative, ends, endpoints, np.random.default_rng(seed),
    )
    fields /= ((endpoints - starts) * np.prod(grid.spacing_m))[:, None, None]
    fields = fields.reshape(len(endpoints), 2, *solid.shape)
    fields[:, :, solid] = np.nan
    emitted = segments[:, 2].sum()
    cold = segments[:, 2] @ segments[:, 3]
    mass = TransportResult(fields[:, 0], np.column_stack((starts, endpoints)), grid.centers_xyz_m,
                           float(emitted), float(retained_mass), float(exited_mass))
    return ParticleTransport(mass, fields[:, 1], int(allocation.sum()),
                             float(cold), float(retained_cold), float(exited_cold))
