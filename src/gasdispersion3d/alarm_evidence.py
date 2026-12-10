"""Optional independent temperature evidence for modeled cold-plume alerts."""

import numpy as np


def _thermal_inputs(current_volpct, prior_grid_volpct, prior_model_drop_k,
                    prior_observed_drop_upper_k, jet_time_fraction, threshold_volpct):
    current, grid, modeled, observed, jet = np.broadcast_arrays(
        np.asarray(current_volpct, dtype=float), np.asarray(prior_grid_volpct, dtype=float),
        np.asarray(prior_model_drop_k, dtype=float), np.asarray(prior_observed_drop_upper_k, dtype=float),
        np.asarray(jet_time_fraction, dtype=float),
    )
    if not np.isfinite(threshold_volpct) or threshold_volpct <= 0.:
        raise ValueError("The concentration threshold must be finite and positive")
    eligible = (np.isfinite(current) & np.isfinite(grid) & np.isfinite(modeled) & np.isfinite(observed)
                & (grid >= threshold_volpct) & (modeled > 0.) & (observed >= 0.) & (jet == 0.))
    return current, grid, modeled, observed, eligible


def thermal_alarm_disagreement(current_volpct, prior_grid_volpct, prior_model_drop_k,
                               prior_observed_drop_upper_k, jet_time_fraction, *, threshold_volpct=4.):
    """Flag a model exceedance with less measured cooling than its local model implies.

    A true flag identifies an unresolved model/sensor disagreement. A false
    flag includes absent evidence and must not be interpreted as confirmation.
    Inputs use the same units and the three 'prior' traces describe the same
    preceding interval. The caller supplies the observed uncertainty bound.
    """
    current, grid, modeled, observed, eligible = _thermal_inputs(
        current_volpct, prior_grid_volpct, prior_model_drop_k, prior_observed_drop_upper_k,
        jet_time_fraction, threshold_volpct,
    )
    return eligible & (current >= threshold_volpct) & (observed * grid < threshold_volpct * modeled)


def thermal_receptor_estimate(current_volpct, prior_grid_volpct, prior_model_drop_k,
                              prior_observed_drop_upper_k, jet_time_fraction, *, threshold_volpct=4.):
    """Estimate receptor concentration conditioned on prior local cooling.

    The ratio of modeled cooling to grid concentration in the preceding
    interval projects the observed cooling upper bound into concentration.
    This one-sided estimate assumes the local cold plume composition persists
    over one interval. It does not replace the forecast field or establish
    clearance. Missing evidence, pre-handoff jet occupancy and a prior plume
    below the threshold all leave the input receptor prediction as supplied.
    """
    current, grid, modeled, observed, eligible = _thermal_inputs(
        current_volpct, prior_grid_volpct, prior_model_drop_k, prior_observed_drop_upper_k,
        jet_time_fraction, threshold_volpct,
    )
    upper = np.full(current.shape, np.inf)
    np.divide(grid * observed, modeled, out=upper, where=eligible)
    return np.minimum(current, upper)


def thermal_pair_estimate(left_volpct, right_volpct, left_cooling_bounds_k, right_cooling_bounds_k,
                          left_jet_fraction, right_jet_fraction, *, direction_only=False):
    """Constrain the predicted split across a matched lateral receptor pair.

    The bounds describe observed cooling in the preceding window. The
    projection assumes the two receptors sample the same cold mixture at the
    same downwind distance and height. It preserves the pair's concentration
    sum and applies only when neither sensor is occupied by the integral jet.
    In direction-only mode, nonoverlapping cooling bounds constrain which side
    may have the higher concentration without estimating the concentration ratio.
    """
    left_low, left_high = left_cooling_bounds_k
    right_low, right_high = right_cooling_bounds_k
    inputs = (left_volpct, right_volpct, left_low, left_high, right_low, right_high,
              left_jet_fraction, right_jet_fraction)
    left, right, left_low, left_high, right_low, right_high, jet_left, jet_right = np.broadcast_arrays(
        *(np.asarray(value, dtype=float) for value in inputs),
    )
    valid = (np.isfinite(left) & np.isfinite(right) & (left >= 0.) & (left <= 100.)
             & (right >= 0.) & (right <= 100.) & np.isfinite(left_high) & np.isfinite(right_high)
             & (left_low >= 0.) & (right_low >= 0.) & (left_low <= left_high) & (right_low <= right_high)
             & ((left_low > 0.) | (right_low > 0.)) & (jet_left == 0.) & (jet_right == 0.))
    if direction_only:
        minimum_share = np.where(left_low > right_high, .5, 0.)
        maximum_share = np.where(right_low > left_high, .5, 1.)
    else:
        low_sum, high_sum = left_low + right_high, left_high + right_low
        minimum_share = np.divide(left_low, low_sum, out=np.zeros_like(left), where=valid & (low_sum > 0.))
        maximum_share = np.divide(left_high, high_sum, out=np.ones_like(left), where=valid & (high_sum > 0.))
    total = left + right
    lower = np.maximum(total - 100., 0.)
    upper = np.minimum(total, 100.)
    adjusted = np.clip(np.clip(left, total * minimum_share, total * maximum_share), lower, upper)
    return np.where(valid, adjusted, left), np.where(valid, total - adjusted, right)


def thermal_column_estimate(current_volpct, prior_cooling_bounds_k, jet_time_fraction):
    """Use prior cooling contrast within a column of colocated vertical receptors.

    The final axis orders sensors at the same horizontal position. An equal
    cooling offset across eligible sensors supplies no directional evidence.
    Redistribute the existing concentration sum in proportion to the cooling
    above that common offset. This is a receptor estimate, not a field update.
    """
    lower, upper = prior_cooling_bounds_k
    current, lower, upper, jet = np.broadcast_arrays(
        *(np.asarray(value, dtype=float) for value in (current_volpct, lower, upper, jet_time_fraction)),
    )
    if current.ndim == 0 or current.shape[-1] < 3:
        return current.copy()
    valid = (np.isfinite(current) & (0. <= current) & (current <= 100.) & np.isfinite(lower)
             & np.isfinite(upper) & (0. <= lower) & (lower <= upper) & (jet == 0.))
    cooling = .5 * np.where(valid, lower, 0.) + .5 * np.where(valid, upper, 0.)
    background_cooling = np.min(np.where(valid, cooling, np.inf), axis=-1, keepdims=True)
    contrast = np.maximum(cooling - background_cooling, 0.)
    contrast = np.where(valid, contrast, 0.)
    total_contrast = contrast.sum(axis=-1, keepdims=True)
    total_concentration = np.where(valid, current, 0.).sum(axis=-1, keepdims=True)
    shares = np.divide(contrast, total_contrast, out=np.zeros_like(contrast), where=total_contrast > 0.)
    proposed = total_concentration * shares
    enabled = ((valid.sum(axis=-1, keepdims=True) >= 3) & (total_contrast > 0.)
               & np.all(proposed <= 100., axis=-1, keepdims=True))
    return np.where(valid & enabled, proposed, current)
