"""Rank facility scenarios with explicit local exposure and ensemble disagreement."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Exposure:
    """An ensemble's peak cloud volume and window-averaged receptor exposures."""
    max_cloud_m3: float
    peak_bounds_volpct: tuple
    duration_bounds_s: tuple
    unresolved: bool

    @property
    def needs_review(self):
        return self.unresolved or self.duration_bounds_s[1] > 0.


def exposure_summary(volume_m3, concentrations_volpct, bounds_s, *, threshold_volpct=4.):
    """Reduce arrays with axes (ensemble, time, receptor) to a screening summary.

    Duration is the sum of windows with one or more receptor averages at or above
    threshold, irrespective of whether the exceedances are contiguous.
    """
    volume, values, bounds = (np.asarray(a, dtype=float) for a in
                              (volume_m3, concentrations_volpct, bounds_s))
    if (values.ndim != 3 or min(values.shape) == 0 or volume.shape != values.shape[:2]
            or bounds.shape != (values.shape[1], 2)):
        raise ValueError("Expected matching ensemble and time dimensions, plus at least one receptor")
    length = bounds[:, 1] - bounds[:, 0]
    if (not np.isfinite(volume).all() or np.any(volume < 0.) or not np.isfinite(bounds).all()
            or np.any(length <= 0.) or np.any(bounds[1:, 0] < bounds[:-1, 1])
            or not 0. < threshold_volpct <= 100.):
        raise ValueError("Invalid cloud volume, time windows, or concentration threshold")
    finite = np.isfinite(values)
    if np.any(finite & ((values < 0.) | (values > 100.))):
        raise ValueError("Receptor concentrations must be between 0 and 100 vol%")
    valid = np.where(finite, values, 0.)
    peak = valid.max(axis=(1, 2))
    time_above = ((valid >= threshold_volpct).any(axis=2) * length).sum(axis=1)
    trigger = (valid >= threshold_volpct).any(axis=1)
    different_members = bool(np.any(trigger.any(axis=0) != trigger.all(axis=0)))
    return Exposure(float(volume.max()), (float(peak.min()), float(peak.max())),
                    (float(time_above.min()), float(time_above.max())),
                    bool(not finite.all() or different_members))


def screen_exposures(scenarios, budget):
    """Return scenario IDs for higher fidelity without discarding flagged cases.

    The requested budget is a minimum allocation when review cases overflow.
    Ties are deterministic and labels must be stable unique strings.
    """
    if type(budget) is not int or not 0 <= budget <= len(scenarios):
        raise ValueError("Screening budget must be a valid nonnegative case count")
    ranked = sorted(scenarios, key=lambda label: (
        not scenarios[label].needs_review, -scenarios[label].max_cloud_m3,
        -scenarios[label].duration_bounds_s[1], -scenarios[label].peak_bounds_volpct[1], label))
    required = sum(s.needs_review for s in scenarios.values())
    return ranked[:max(budget, required)]
