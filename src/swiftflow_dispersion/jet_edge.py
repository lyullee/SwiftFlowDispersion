"""Conservative compact scalar profiles for wall-bounded integral jets."""

from dataclasses import dataclass
from math import asin, pi, sqrt

from .moisture import CP_AIR, CP_H2, M_AIR, M_H2

# Equal radial second moment for a disk and a compact parabolic profile.
PARABOLIC_SUPPORT_SCALE = sqrt(3. / 2.)


@dataclass(frozen=True)
class JetEdgeProfile:
    mean_shape: float
    hydrogen_kg_s: float
    air_kg_s: float
    ambient_temperature_k: float
    cold_power_w: float
    cold_shape_fraction: float
    cold_uniform_fraction: float

    def sample(self, radius_fraction):
        shape = max(0., 1. - radius_fraction**2) / self.mean_shape
        hydrogen = self.hydrogen_kg_s * shape
        h2_mol = hydrogen / M_H2
        moles = h2_mol + self.air_kg_s / M_AIR
        capacity = hydrogen * CP_H2 + self.air_kg_s * CP_AIR
        cold = self.cold_power_w * (self.cold_shape_fraction * shape + self.cold_uniform_fraction)
        temperature = self.ambient_temperature_k - cold / capacity if capacity else self.ambient_temperature_k
        return 100. * h2_mol / moles if moles else 0., temperature


def reconstruct_edge(hydrogen, air, ambient, inlet, bulk, gap_over_radius):
    """Normalize scalar fluxes over the section of disk above the ground."""
    q = min(1., max(0., gap_over_radius))
    chord = q * sqrt(1. - q*q)
    half_angle = pi / 2. + asin(q)
    area = half_angle + chord
    mean_r_squared = (.5 * half_angle + chord * (1. + 2.*q*q) / 6.) / area
    mean_shape = 1. - mean_r_squared
    h2_capacity, air_capacity = hydrogen * CP_H2, air * CP_AIR
    total_capacity = h2_capacity + air_capacity
    cold = total_capacity * max(0., ambient - bulk)
    max_gap = ambient - min(inlet, bulk)
    fraction = 1.
    if cold > 0.:
        # At the center, limit cold enthalpy to the available sensible
        # capacity above the inlet temperature. The remaining share is
        # uniform. Both power weights still integrate to one.
        peak = 1. / mean_shape
        bound = ((air_capacity + h2_capacity * peak) * max_gap / cold - 1.) / (peak - 1.)
        fraction = min(1., max(0., bound))
    return JetEdgeProfile(mean_shape, hydrogen, air, ambient, cold, fraction, 1. - fraction)
