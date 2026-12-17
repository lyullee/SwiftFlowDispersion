"""Finite-volume receptor sampling and measurement-window validation."""

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class ReceptorTrace:
    concentration_volpct: np.ndarray
    valid_volume_fraction: np.ndarray


def _box_overlap(grid, lower_xyz_m, upper_xyz_m):
    low, high = np.asarray(lower_xyz_m, dtype=float), np.asarray(upper_xyz_m, dtype=float)
    if (low.shape != (3,) or high.shape != (3,) or not np.isfinite([low, high]).all() or np.any(high <= low)):
        raise ValueError("Invalid receptor bounds")
    cropped = []
    for count, width, lo, hi in zip(grid.cells, grid.spacing_m, low, high):
        edges = np.arange(count + 1) * width
        overlaps = np.maximum(0., np.minimum(hi, edges[1:]) - np.maximum(lo, edges[:-1]))
        occupied = np.flatnonzero(overlaps)
        if not occupied.size:
            return None, 0.
        first, last = int(occupied[0]), int(occupied[-1]) + 1
        cropped.append((slice(first, last), overlaps[first:last]))
    return cropped, float(np.prod(high - low))


def receptor_support_mask(grid, stations):
    """Mark the union of cells needed for finite-volume receptors."""
    mask = np.zeros(grid.cells[::-1], dtype=bool)
    for station in stations:
        cropped, _ = _box_overlap(grid, station["lower_xyz_m"], station["upper_xyz_m"])
        if cropped is not None:
            mask[tuple(indices for indices, _ in reversed(cropped))] = True
    return mask


def sample_box(field_tzyx, grid, lower_xyz_m, upper_xyz_m):
    """Volume-weighted receptor mean over its axis-aligned sensor support.

    NaN grid values and any volume outside the calculation domain count as
    uncovered. Only fully covered time samples have a concentration estimate.
    """
    field = np.asarray(field_tzyx)
    if field.ndim != 4 or field.shape[1:] != grid.cells[::-1]:
        raise ValueError("Invalid receptor grid field")
    cropped, requested_volume = _box_overlap(grid, lower_xyz_m, upper_xyz_m)
    if cropped is None:
        return ReceptorTrace(np.full(len(field), np.nan), np.zeros(len(field)))
    (xs, _), (ys, _), (zs, _) = cropped
    return _box_trace(field[:, zs, ys, xs], cropped, requested_volume)


def sample_compact_box(field, grid, cell_index, lower_xyz_m, upper_xyz_m):
    """Sample box means from columns indexed by the grid, with -1 for missing cells."""
    cropped, requested_volume = _box_overlap(grid, lower_xyz_m, upper_xyz_m)
    if cropped is None:
        return ReceptorTrace(np.full(len(field), np.nan), np.zeros(len(field)))
    slices = tuple(region for region, _ in reversed(cropped))
    columns = cell_index[slices]
    covered = columns >= 0
    values = np.full((len(field), *columns.shape), np.nan, dtype=field.dtype)
    values[:, covered] = field[:, columns[covered]]
    return _box_trace(values, cropped, requested_volume)


def _box_trace(values, cropped, requested_volume):
    (_, x), (_, y), (_, z) = cropped
    weights = z[:, None, None] * y[None, :, None] * x[None, None, :]
    valid = np.isfinite(values)
    covered_volume = (weights * valid).sum(axis=(1, 2, 3))
    completeness = covered_volume / requested_volume
    weighted = (weights * np.where(valid, values, 0.)).sum(axis=(1, 2, 3))
    means = np.divide(weighted, covered_volume, out=np.full(len(values), np.nan),
                      where=(covered_volume > 0) & np.isclose(completeness, 1., rtol=0, atol=1e-10))
    return ReceptorTrace(means, np.minimum(completeness, 1.))


def point_receptor_stencil(grid, xyz_m):
    """Return the positive cell-center interpolation weights in xyz order."""
    xyz = np.asarray(xyz_m, dtype=float)
    cells = np.asarray(grid.cells)
    spacing = np.asarray(grid.spacing_m)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("Invalid point receptor")
    if np.any((xyz < 0.) | (xyz > spacing * cells)):
        return ()
    fractional = np.clip(xyz / spacing - .5, 0., cells - 1)
    lower = fractional.astype(int)
    upper = np.minimum(lower + 1, cells - 1)
    local = fractional - lower
    choices = [((lo, 1 - weight), (hi, weight)) for lo, hi, weight in zip(lower, upper, local, strict=True)]
    weights = []
    for (x, wx), (y, wy), (z, wz) in product(*choices):
        weight = wx * wy * wz
        if weight > 0.:
            weights.append(((x, y, z), weight))
    return tuple(weights)


def sample_point(field_tzyx, grid, xyz_m):
    """Trilinearly interpolate cell means at a point without spanning invalid cells.

    Inside the domain, the outer half-cell uses its boundary cell-center value.
    An invalid corner with positive weight makes that time sample unavailable.
    """
    field = np.asarray(field_tzyx)
    if field.ndim != 4 or field.shape[1:] != grid.cells[::-1]:
        raise ValueError("Invalid point receptor grid field")
    stencil = point_receptor_stencil(grid, xyz_m)
    if not stencil:
        return ReceptorTrace(np.full(len(field), np.nan), np.zeros(len(field)))
    values = np.zeros(len(field))
    coverage = np.zeros(len(field))
    complete = np.ones(len(field), dtype=bool)
    for (x, y, z), weight in stencil:
        corner = field[:, z, y, x]
        valid = np.isfinite(corner)
        values += weight * np.where(valid, corner, 0.)
        coverage += weight * valid
        complete &= valid
    return ReceptorTrace(np.where(complete, values, np.nan), np.minimum(coverage, 1.))


def _intervals(bounds):
    values = np.asarray(bounds, dtype=float)
    if (values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all()
            or np.any(values[:, 1] <= values[:, 0])
            or np.any(values[1:, 0] < values[:-1, 1])):
        raise ValueError("Expected sorted, disjoint averaging intervals")
    return values


def average_to_windows(values, model_bounds_s, requested_bounds_s):
    """Align model interval means using overlap time, with no gap imputation."""
    model, requested = _intervals(model_bounds_s), _intervals(requested_bounds_s)
    series = np.asarray(values, dtype=float)
    if series.shape != (len(model),):
        raise ValueError("Trace must match model time bounds")
    valid = np.isfinite(series)
    output = np.full(len(requested), np.nan)
    for i, (lo, hi) in enumerate(requested):
        start = np.searchsorted(model[:, 1], lo, side="right")
        end = np.searchsorted(model[:, 0], hi, side="left")
        overlap = np.maximum(0., np.minimum(hi, model[start:end, 1]) - np.maximum(lo, model[start:end, 0]))
        keep = valid[start:end]
        covered = overlap[keep].sum()
        if covered > 0 and np.isclose(covered, hi - lo, rtol=0, atol=1e-9 * (hi - lo)):
            output[i] = np.dot(series[start:end][keep], overlap[keep]) / covered
    return output


def paired_scores(observed, predicted, threshold_volpct=4.):
    """Count only finite observed/predicted pairs on the same windows."""
    obs, pred = np.asarray(observed, dtype=float), np.asarray(predicted, dtype=float)
    if obs.shape != pred.shape or not np.isfinite(threshold_volpct) or threshold_volpct < 0:
        raise ValueError("Invalid paired series or detection threshold")
    valid = np.isfinite(obs) & np.isfinite(pred)
    o, p = obs[valid], pred[valid]
    error = p - o
    positive_o, positive_p = o >= threshold_volpct, p >= threshold_volpct
    return dict(valid_pairs=int(valid.sum()), excluded_pairs=int(valid.size - valid.sum()),
                mae_volpct_points=float(np.abs(error).mean()) if error.size else None,
                rmse_volpct_points=float(np.sqrt(np.mean(error**2))) if error.size else None,
                bias_volpct_points=float(error.mean()) if error.size else None,
                true_positive=int(np.count_nonzero(positive_o & positive_p)),
                false_negative=int(np.count_nonzero(positive_o & ~positive_p)),
                false_positive=int(np.count_nonzero(~positive_o & positive_p)),
                true_negative=int(np.count_nonzero(~positive_o & ~positive_p)))


def first_detection_window(values, time_bounds_s, threshold_volpct=4.):
    """Return the first observed above-threshold interval, retaining time resolution."""
    bounds = _intervals(time_bounds_s)
    series = np.asarray(values, dtype=float)
    if series.shape != (len(bounds),) or not np.isfinite(threshold_volpct) or threshold_volpct < 0:
        raise ValueError("Invalid detection trace or threshold")
    found = np.flatnonzero(np.isfinite(series) & (series >= threshold_volpct))
    return tuple(map(float, bounds[found[0]])) if found.size else None


def first_order_response(values, time_bounds_s, t90_s, *, initial_volpct=0.,
                         maximum_uncertainty_volpct=0.05):
    """Return exact interval means for a first-order response to interval inputs.

    Unknown intervals propagate lower/upper sensor states for inputs between
    0 and 100 vol%. Return NaN while the mean response remains uncertain.
    The initial state applies at the start of the first provided interval.
    """
    series = np.asarray(values, dtype=float)
    bounds = _intervals(time_bounds_s)
    finite = series[np.isfinite(series)]
    if (series.shape != (len(bounds),) or not np.isfinite([t90_s, initial_volpct, maximum_uncertainty_volpct]).all()
            or t90_s < 0 or not 0 <= initial_volpct <= 100 or maximum_uncertainty_volpct < 0
            or np.any((finite < 0) | (finite > 100))):
        raise ValueError("Invalid sensor response parameters")
    if t90_s == 0 or not len(series):
        return np.where(np.isfinite(series), series, np.nan)
    rate = np.log(10.) / t90_s
    state = np.array([initial_volpct, initial_volpct])
    estimate = np.full(len(series), np.nan)
    last = bounds[0, 0]
    unknown = np.array([0., 100.])
    for i, (lo, hi) in enumerate(bounds):
        if lo > last:
            fraction = -np.expm1(-rate * (lo - last))
            state = (1 - fraction) * state + fraction * unknown
        value = series[i]
        valid = np.isfinite(value)
        target = value if valid else unknown
        scaled = rate * (hi - lo)
        alpha = -np.expm1(-scaled)
        mean = target + (state - target) * (alpha / scaled)
        if valid and mean[1] - mean[0] <= maximum_uncertainty_volpct:
            estimate[i] = mean.mean()
        state = (1 - alpha) * state + alpha * target
        last = hi
    return estimate
