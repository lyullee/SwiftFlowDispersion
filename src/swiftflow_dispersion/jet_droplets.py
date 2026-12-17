"""Interfacial heat transfer and entrainment in an integral two-phase jet."""

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from .moisture import CP_AIR, M_AIR, M_H2, R
from .spray import droplet_drag_rate, droplet_nusselt


@lru_cache(maxsize=8)
def drop_mass_quadrature(geometric_sigma):
    """Represent a mass-weighted lognormal spectrum at unit Sauter diameter."""
    if not np.isfinite(geometric_sigma) or not 1. <= geometric_sigma <= 3.:
        raise ValueError("Droplet geometric standard deviation must be in [1, 3]")
    nodes, weights = np.polynomial.hermite.hermgauss(12)
    mass_fraction = weights / weights.sum()
    diameter = np.exp(np.sqrt(2.) * np.log(geometric_sigma) * nodes)
    diameter *= np.dot(mass_fraction, 1. / diameter)
    return diameter**2, mass_fraction


def polydisperse_evaporated_fraction(ratio_sq, diameter_sq, mass_fraction):
    """Convert the common d² exposure into loss of the initial liquid mass."""
    remaining = np.clip(1. - max(0., 1. - ratio_sq) / diameter_sq, 0., 1.)
    return float(np.dot(mass_fraction, 1. - remaining**1.5))



def residual_drop_classes(initial_diameter_m, geometric_sigma, remaining_fraction):
    """Recover the diameter and residual-mass share of each live size bin.

    Invert the co-moving d² exposure at the actual residual liquid mass so
    that the class masses agree with the heat-limited integral handoff.
    """
    diameter_sq, mass_fractions = drop_mass_quadrature(geometric_sigma)

    def state(exposure):
        diameter_ratio_sq = np.maximum(0., diameter_sq - exposure)
        mass = mass_fractions * (diameter_ratio_sq / diameter_sq)**1.5
        return diameter_ratio_sq, mass

    if not 0. < remaining_fraction <= 1.:
        raise ValueError("Residual drop classes require a positive retained fraction")
    exposure = 0.
    if remaining_fraction < 1.:
        exposure = brentq(lambda x: state(x)[1].sum() - remaining_fraction, 0., diameter_sq[-1])
    diameter_ratio_sq, mass = state(exposure)
    live = mass > 0.
    return tuple(zip(initial_diameter_m * np.sqrt(diameter_ratio_sq[live]), mass[live] / mass.sum(), strict=True))


def coupled_droplet_exchange(gas_k, saturation_k, pressure_pa, initial_diameter_m, diameter_ratio_sq,
                             liquid_density, latent_heat, hydrogen_rate, vapor_fraction, air_rate,
                             mixture_velocity, ambient_velocity, intake):
    """Return air entrainment per unit flight time and the normalized d² rate.

    Close the relative velocity by balancing droplet drag with the momentum
    needed to entrain ambient air. Feed the resulting gas velocity to intake
    and the interphase velocity to the droplet heat transfer. The resolved
    flight follows the mass-weighted mixture velocity.
    """
    vapor_rate = hydrogen_rate * vapor_fraction
    gas_rate = air_rate + vapor_rate
    total_rate = hydrogen_rate + air_rate
    liquid_share = hydrogen_rate * (1. - vapor_fraction) / total_rate
    film_k = .5 * (gas_k + saturation_k)
    gas_moles = air_rate / M_AIR + vapor_rate / M_H2
    molecular_weight = gas_rate / gas_moles if gas_moles > 0. else M_AIR
    density = pressure_pa * molecular_weight / (R * film_k)
    viscosity = 1.716e-5 * (film_k / 273.15)**1.5 * (273.15 + 110.4) / (film_k + 110.4)
    prandtl = .71
    conductivity = viscosity * CP_AIR / prandtl
    diameter = initial_diameter_m * np.sqrt(diameter_ratio_sq)
    reynolds_per_speed = density * diameter / viscosity
    excess = mixture_velocity - ambient_velocity
    speed = np.linalg.norm(excess)
    slip = 0.
    gas_velocity = mixture_velocity
    if speed > 0. and intake(mixture_velocity) > 0.:
        direction = excess / speed

        def balance(slip_speed):
            gas = mixture_velocity - liquid_share * slip_speed * direction
            drag = droplet_drag_rate(reynolds_per_speed * slip_speed, viscosity, liquid_density,
                                     diameter, density, slip_speed)
            return drag * slip_speed - intake(gas) / total_rate * (speed - liquid_share * slip_speed)

        # Gas entrainment contributes no axial acceleration at the upper
        # bracket, where its velocity equals the ambient wind.
        slip = brentq(balance, 0., speed / liquid_share)
        gas_velocity = mixture_velocity - liquid_share * slip * direction

    nusselt = droplet_nusselt(reynolds_per_speed * slip, prandtl)
    shrink = (-4. * nusselt * conductivity * max(0., gas_k - saturation_k)
              / (liquid_density * latent_heat * initial_diameter_m**2))
    return intake(gas_velocity), shrink
