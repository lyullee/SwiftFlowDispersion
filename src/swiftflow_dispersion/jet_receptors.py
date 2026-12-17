"""Observation operators for the unresolved, pre-handoff integral jet."""

import numpy as np

from .moisture import CP_AIR, CP_H2, M_AIR, M_H2


def jet_probe_hits(sections, probes_xyz_m, *, include_temperature=False,
                   join_continuous_sections=False, include_radial_weight=False, smooth_handoff=False,
                   include_vapor_mass_fraction=False):
    """Sample the unresolved jet, optionally appending its bulk hydrogen vapor fraction.

    The phase sample uses the selected segment and its interpolation weight.
    It describes the jet section, with no assumption about radial droplet loading.
    """
    if len(sections) < 2:
        return [None] * len(probes_xyz_m)
    centers = np.asarray([section.xyz_m for section in sections])
    delta = np.diff(centers, axis=0)
    length2 = np.einsum("ij,ij->i", delta, delta)
    if smooth_handoff:
        remaining = np.r_[np.cumsum(np.sqrt(length2)[::-1])[::-1], 0.]
    age = np.asarray([section.flight_s for section in sections])
    radius = np.asarray([section.radius_m for section in sections])
    traversed = (length2 > 0.) & (np.diff(age) > 0.)
    connected_joint = traversed[:-1] & traversed[1:] & (radius[1:-1] > 0.)
    volpct = np.asarray([section.hydrogen_volpct for section in sections])
    temperatures = np.asarray([section.temperature_k for section in sections]) if include_temperature else None
    vapor = (np.asarray([section.vapor_mass_fraction for section in sections])
             if include_vapor_mass_fraction else None)
    hits = []
    for probe in probes_xyz_m:
        relative = np.asarray(probe) - centers[:-1]
        along = np.divide(np.einsum("ij,ij->i", relative, delta), length2,
                          out=np.full_like(length2, np.nan), where=length2 > 0.)
        cross = relative - along[:, None] * delta
        local_radius = radius[:-1] + along * np.diff(radius)
        valid_segments = traversed & (along >= 0.) & (along <= 1.) & (local_radius > 0.)
        distance = np.divide(np.linalg.norm(cross, axis=1), local_radius,
                             out=np.full_like(length2, np.inf), where=valid_segments)
        closest = int(np.argmin(distance))
        weight = along[closest]
        radial_distance = distance[closest]
        if distance[closest] > 1.:
            if not join_continuous_sections:
                hits.append(None)
                continue
            # Perpendicular projections leave a wedge at a bend. Use the
            # shared section for the gap between two continuous segments.
            joints = np.flatnonzero(connected_joint & (along[:-1] > 1.) & (along[1:] < 0.))
            if not joints.size:
                hits.append(None)
                continue
            joint_distance = np.linalg.norm(relative[joints + 1], axis=1) / radius[joints + 1]
            nearest = int(np.argmin(joint_distance))
            if joint_distance[nearest] > 1.:
                hits.append(None)
                continue
            closest = int(joints[nearest])
            weight = 1.
            radial_distance = joint_distance[nearest]
        first, last = sections[closest].radial_zones, sections[closest + 1].radial_zones
        edge_first = sections[closest].edge_profile
        edge_last = sections[closest + 1].edge_profile
        if edge_first is not None and edge_last is not None:
            first_c, first_t = edge_first.sample(radial_distance)
            last_c, last_t = edge_last.sample(radial_distance)
            concentration = first_c + weight * (last_c - first_c)
            temperature = first_t + weight * (last_t - first_t)
        elif first is None or last is None:
            concentration = volpct[closest] + weight * (volpct[closest + 1] - volpct[closest])
            if temperatures is not None:
                temperature = temperatures[closest] + weight * (temperatures[closest + 1] - temperatures[closest])
        else:
            interface = first.core_radius_fraction + weight * (last.core_radius_fraction - first.core_radius_fraction)
            if radial_distance <= interface:
                concentration = first.core_volpct + weight * (last.core_volpct - first.core_volpct)
                temperature = first.core_temperature_k + weight * (last.core_temperature_k - first.core_temperature_k)
            else:
                concentration = first.annulus_volpct + weight * (last.annulus_volpct - first.annulus_volpct)
                temperature = first.annulus_temperature_k + weight * (last.annulus_temperature_k - first.annulus_temperature_k)
        hit = (float(age[closest] + weight * (age[closest + 1] - age[closest])), float(concentration))
        if temperatures is not None:
            hit += (float(temperature),)
        if smooth_handoff:
            radial = np.clip(1. - radial_distance**2, 0., 1.)
            # Fade over one terminal radius measured along the integrated path.
            distance_to_end = (1. - weight) * remaining[closest] + weight * remaining[closest + 1]
            axial = min(1., distance_to_end / radius[-1]) if radius[-1] > 0. else 1.
            hit += (float(_smooth_weight(radial) * _smooth_weight(axial)),)
        elif include_radial_weight:
            hit += (max(0., 1. - radial_distance**2),)
        if vapor is not None:
            hit += (float(np.interp(weight, (0., 1.), vapor[closest:closest + 2])),)
        hits.append(hit)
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
    weighted = events.shape[1] == 4
    for index, fraction, active in _active_probe_intervals(events, bounds):
        if weighted:
            # Both scalars use the same exposure where parcels overlap.
            _, _, value, weight = active[np.argmax(active[:, 3])]
            fraction *= weight
        else:
            value = np.max(active[:, 2])
        footprint[index] += fraction
        jet_contribution[index] += fraction * value
    footprint = np.clip(footprint, 0., 1.)
    fully_occupied = np.isclose(footprint, 1., rtol=0, atol=1e-12)
    merged = np.where(fully_occupied, jet_contribution, jet_contribution + (1. - footprint) * background)
    return merged, jet_contribution, footprint


def _smooth_weight(fraction):
    return fraction * fraction * (3. - 2. * fraction)


def _active_probe_intervals(events, bounds):
    """Sweep sorted event edges while preserving the original overlap priority."""
    events = events[(events[:, 1] > events[:, 0]) & np.isfinite(events[:, :2]).all(axis=1)]
    if not len(events) or not len(bounds):
        return
    edges = np.unique(np.r_[bounds.ravel(), events[:, :2].ravel()])
    start, end = edges[:-1], edges[1:]
    middle = start + (end - start) / 2.
    output = np.searchsorted(bounds[:, 1], middle, side="right")
    inside = (output < len(bounds)) & (middle >= bounds[np.minimum(output, len(bounds)-1), 0])
    started = np.argsort(events[:, 0])
    finished = np.argsort(events[:, 1])
    next_start = next_end = 0
    active = set()
    for i in np.flatnonzero(inside):
        time = middle[i]
        while next_start < len(events) and events[started[next_start], 0] <= time:
            active.add(started[next_start])
            next_start += 1
        while next_end < len(events) and events[finished[next_end], 1] <= time:
            active.remove(finished[next_end])
            next_end += 1
        if active:
            index = output[i]
            fraction = (end[i] - start[i]) / (bounds[index, 1] - bounds[index, 0])
            yield index, fraction, events[sorted(active)]


def combine_jet_probe_pair(exposures, time_bounds_s, grid_volpct, grid_temperature_k):
    """Blend the same parcel's mole fraction and sensible enthalpy at a point.

    The local dry-mixture heat capacity is molar. Time averaging occurs
    after the local temperature is recovered, as for a point thermometer.
    """
    bounds = np.asarray(time_bounds_s)
    grid_c = np.asarray(grid_volpct)
    grid_t = np.asarray(grid_temperature_k)
    if not exposures:
        return grid_c.copy(), grid_t.copy()
    events = np.asarray(exposures)
    coverage = np.zeros(len(bounds))
    local_temperature = np.zeros(len(bounds))
    jet_gas = np.zeros(len(bounds))
    gas_coverage = np.zeros(len(bounds))
    molar_air = CP_AIR * M_AIR
    molar_span = CP_H2 * M_H2 - molar_air
    for index, fraction, active in _active_probe_intervals(events, bounds):
        _, _, jet_c, jet_t, weight = active[np.argmax(active[:, 4])]
        if weight <= 0.:
            continue
        if weight >= 1.:
            local_t = jet_t
        else:
            jet_capacity = weight * (molar_air + .01 * molar_span * jet_c)
            grid_capacity = (1. - weight) * (molar_air + .01 * molar_span * grid_c[index])
            local_t = (jet_capacity * jet_t + grid_capacity * grid_t[index]) / (jet_capacity + grid_capacity)
        coverage[index] += fraction
        exposed = fraction * weight
        jet_gas[index] += exposed * jet_c
        gas_coverage[index] += exposed
        local_temperature[index] += fraction * local_t
    uncovered = 1. - np.clip(coverage, 0., 1.)
    mixed_temperature = np.where(uncovered <= 1e-12, local_temperature,
                                 local_temperature + uncovered * grid_t)
    grid_share = 1. - np.clip(gas_coverage, 0., 1.)
    concentration = np.where(grid_share <= 1e-12, jet_gas, jet_gas + grid_share * grid_c)
    return concentration, mixed_temperature
