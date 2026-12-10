"""Observation operators for the unresolved, pre-handoff integral jet."""

import numpy as np


def jet_probe_hits(sections, probes_xyz_m):
    """Return interpolated flight time and top-hat gas concentration at each probe."""
    if len(sections) < 2:
        return [None] * len(probes_xyz_m)
    centers = np.asarray([section.xyz_m for section in sections])
    delta = np.diff(centers, axis=0)
    length2 = np.einsum("ij,ij->i", delta, delta)
    age = np.asarray([section.flight_s for section in sections])
    radius = np.asarray([section.radius_m for section in sections])
    volpct = np.asarray([section.hydrogen_volpct for section in sections])
    hits = []
    for probe in probes_xyz_m:
        relative = np.asarray(probe) - centers[:-1]
        along = np.divide(np.einsum("ij,ij->i", relative, delta), length2,
                          out=np.full_like(length2, np.nan), where=length2 > 0.)
        cross = relative - along[:, None] * delta
        local_radius = radius[:-1] + along * np.diff(radius)
        valid_segments = (along >= 0.) & (along <= 1.) & (local_radius > 0.) & (np.diff(age) > 0.)
        distance = np.divide(np.linalg.norm(cross, axis=1), local_radius,
                             out=np.full_like(length2, np.inf), where=valid_segments)
        closest = int(np.argmin(distance))
        if distance[closest] <= 1.:
            weight = along[closest]
            hits.append((float(age[closest] + weight * (age[closest+1] - age[closest])),
                         float(volpct[closest] + weight * (volpct[closest+1] - volpct[closest]))))
        else:
            hits.append(None)
    return hits


def combine_jet_probe(exposures, time_bounds_s, background_volpct):
    """Replace the background during an occupied interval without summing overlapping jets."""
    bounds = np.asarray(time_bounds_s)
    background = np.asarray(background_volpct)
    footprint = np.zeros(len(bounds))
    jet_contribution = np.zeros(len(bounds))
    merged = background.copy()
    if not exposures:
        return merged, jet_contribution, footprint
    events = np.asarray(exposures)
    edges = np.unique(np.r_[bounds.ravel(), events[:, :2].ravel()])
    start, end = edges[:-1], edges[1:]
    middle = start + (end - start) / 2
    output = np.searchsorted(bounds[:, 1], middle, side="right")
    inside = (output < len(bounds)) & (middle >= bounds[np.minimum(output, len(bounds)-1), 0])
    for i in np.flatnonzero(inside):
        active = (events[:, 0] <= middle[i]) & (middle[i] < events[:, 1])
        if active.any():
            index = output[i]
            fraction = (end[i] - start[i]) / (bounds[index, 1] - bounds[index, 0])
            footprint[index] += fraction
            jet_contribution[index] += fraction * np.max(events[active, 2])
    footprint = np.clip(footprint, 0., 1.)
    fully_occupied = np.isclose(footprint, 1., rtol=0, atol=1e-12)
    merged = np.where(fully_occupied, jet_contribution, jet_contribution + (1. - footprint) * background)
    return merged, jet_contribution, footprint
