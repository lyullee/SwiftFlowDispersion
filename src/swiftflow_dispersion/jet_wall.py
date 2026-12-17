"""Constant-area circular jet sections bounded by a horizontal wall."""

from math import asin, hypot, pi, sqrt

import numpy as np
from scipy.optimize import brentq


RADIAL_WALL_JET_HALF_HEIGHT_SLOPE = .09


def _wall_jet_strength(handoff, ambient_density, *, liquid_normal_momentum_share=0.):
    """Return the product of radial wall-jet speed and radius."""
    vapor = handoff.hydrogen_kg_s * handoff.vapor_mass_fraction
    flow = vapor + handoff.entrained_air_kg_s
    flow += liquid_normal_momentum_share * handoff.carried_liquid_kg_s
    momentum = flow * handoff.speed_m_s * abs(handoff.direction_xyz[2])
    # Use the wall-jet half-height as the effective momentum thickness.
    return sqrt(momentum / (2 * pi * ambient_density * RADIAL_WALL_JET_HALF_HEIGHT_SLOPE))


def _wall_clearance(handoff, domain_xy, boxes):
    x, y, _ = handoff.position_xyz_m
    clearance = min(x, y, domain_xy[0] - x, domain_xy[1] - y)
    for x0, y0, length, width, _ in boxes:
        clearance = min(clearance, hypot(max(x0 - x, x - x0 - length, 0.),
                                         max(y0 - y, y - y0 - width, 0.)))
    return clearance


def impact_spread_radius(handoff, crossflow, ambient_density, domain_xy, boxes):
    """Estimate the exposed radial wall-jet radius at crossflow takeover."""
    speed = hypot(crossflow[0], crossflow[1])
    if not speed or not handoff.ground_impact:
        return handoff.radius_m
    radius = _wall_jet_strength(handoff, ambient_density) / speed
    return max(handoff.radius_m, min(radius, _wall_clearance(handoff, domain_xy, boxes)))


def impact_sector_samples(handoff, crossflow, ambient_density, domain_xy, boxes, *, liquid_normal_momentum_share=0.):
    """Return the planar takeover points, mass weights and surface travel times.

    A radial sheet with linearly growing thickness has a radial speed K/r.
    The incident tangential velocity biases angular momentum shares without
    changing their sum. Background wind translates each sector during travel.
    The optional share bounds how much co-moving liquid normal momentum
    reaches the gas sheet. It does not add transported gas mass.
    """
    ambient = np.asarray(crossflow[:2], dtype=float)
    ambient_speed = np.linalg.norm(ambient)
    if not np.isfinite(liquid_normal_momentum_share) or not 0. <= liquid_normal_momentum_share <= 1.:
        raise ValueError("The liquid normal momentum share must be between 0 and 1")
    strength = _wall_jet_strength(handoff, ambient_density,
                                 liquid_normal_momentum_share=liquid_normal_momentum_share)
    clearance = _wall_clearance(handoff, domain_xy, boxes)
    if not handoff.ground_impact or not ambient_speed or not strength or clearance <= handoff.radius_m:
        return None
    # One common azimuthal quadrature, independent of sensor locations.
    angles = 2. * pi * (np.arange(32) + .5) / 32.
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    incident = np.asarray(handoff.direction_xyz)
    shares = (1. + directions @ incident[:2])**2
    specific = strength * np.sqrt(shares / shares.mean())
    # Limit radial growth so even the furthest advected point stays within
    # the fluid disk around the impact. U*t <= r/2 up to takeover.
    initial = handoff.radius_m
    # The positive root of r + (r²-r0²)/(2*r) = clearance.
    max_radius = (clearance + hypot(clearance, sqrt(3.) * initial)) / 3.
    radius = np.clip(specific / ambient_speed, initial, max_radius)
    times = np.divide(radius**2 - initial**2, 2. * specific, out=np.zeros_like(radius), where=specific > 0.)
    offsets = radius[:, None] * directions + times[:, None] * ambient
    return offsets, shares / shares.sum(), times


def wall_radius(radius, height_in_plane):
    """Recover the radius whose portion above the wall has area pi*radius**2."""
    if height_in_plane >= radius:
        return radius
    if height_in_plane <= 0.:
        return sqrt(2.) * radius
    gap = height_in_plane / radius

    def residual(r):
        q = gap / r
        return r * r * (pi / 2. + asin(q) + q * sqrt(1. - q*q)) - pi

    return radius * brentq(residual, 1., sqrt(2.))


def exposed_perimeter_ratio(radius, height_in_plane):
    """Express exposed arc length relative to the equal-area free disk."""
    if height_in_plane >= radius:
        return 1.
    effective = wall_radius(radius, height_in_plane)
    q = max(0., height_in_plane) / effective
    return effective / radius * (.5 + asin(q) / pi)


def above_wall_moments(radius, height, vertical_projection):
    """Return the support top, area centroid, RMS height and fluid area fraction."""
    if vertical_projection <= 0.:
        return height, height, 0., 1.
    q = min(1., max(0., height) / (vertical_projection * radius))
    t = sqrt(1. - q*q)
    angle = pi / 2. + asin(q)
    area_factor = angle + q*t
    first = 2. * radius * t**3 / (3. * area_factor)
    second = radius**2 * (angle - q*t*(1. - 2.*q*q)) / (4. * area_factor)
    return (height + vertical_projection * radius,
            height + vertical_projection * first,
            vertical_projection * sqrt(max(0., second - first*first)),
            area_factor / pi)
