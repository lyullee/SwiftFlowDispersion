"""Air entrainment on the exposed ground-facing and upper jet arcs."""

from dataclasses import dataclass
from math import asin, log1p, pi

import numpy as np

from .jet_wall import above_wall_moments, wall_radius


_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(6)


@dataclass(frozen=True)
class JetMixingBudget:
    lower_air_kg_s: float
    upper_air_kg_s: float
    below_ground_air_kg_s: float
    inlet_vapor_kg_s: float
    evaporated_hydrogen_kg_s: float
    liquid_hydrogen_kg_s: float
    evaporation_power_w: float


def divide_arc(radius, clearance, projection, preserve_area):
    """Divide a circular section at its exposed-area centroid."""
    clearance = max(0., clearance)
    gap = clearance / projection if projection > 0. else np.inf
    radius = wall_radius(radius, gap) if preserve_area else radius
    low = -asin(min(1., gap / radius))
    _, centroid, _, _ = above_wall_moments(radius, clearance, projection)
    relative = (centroid - clearance) / (radius * projection) if projection > 0. else 0.
    return radius, low, asin(min(1., max(0., relative)))


def audit_uniform_arc(radius, clearance, projection, attached, preserve_area):
    """Attribute uniform legacy perimeter intake, including buried arc."""
    effective, low, split = divide_arc(radius, clearance, projection, preserve_area)
    ground_closed = attached or preserve_area
    denominator = pi / 2. - low if ground_closed else pi
    upper = (pi / 2. - split) / denominator
    lower = (split - low) / denominator
    return np.array((lower, upper, max(0., 1. - lower - upper)))


def log_wind_arc_exchange(radius, clearance, projection, velocity, nozzle_wind,
                          roughness, nozzle_height, *, return_heat=False):
    """Return exposed arc shear integrals and their entrained momentum.

    The boundary is mirrored about its vertical plane. Quadrature on each
    half-arc uses the same neutral log wind profile as the specified inflow.
    """
    effective, low, split = divide_arc(radius, clearance, projection, True)
    starts, stops = np.array((low, split)), np.array((split, pi / 2.))
    half_width = (stops - starts) / 2.
    angles = (stops + starts)[:, None] / 2. + half_width[:, None] * _NODES
    z = np.maximum(0., clearance + effective * projection * np.sin(angles))
    winds = np.broadcast_to(nozzle_wind, (*z.shape, 3)).copy()
    winds[..., :2] *= (np.log1p(z / roughness) / log1p(nozzle_height / roughness))[..., None]
    slip = np.linalg.norm(velocity - winds, axis=-1)
    weighted = 2. * effective * half_width[:, None] * _WEIGHTS * slip
    result = weighted.sum(axis=1), np.einsum("ij,ijk->k", weighted, winds)
    return (*result, .5 * float(np.sum(weighted * slip**2))) if return_heat else result
