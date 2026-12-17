"""Conservative radial reconstructions of a dry integral jet section."""

from dataclasses import dataclass
from math import exp, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre

from .moisture import CP_AIR, CP_H2, M_AIR, M_H2, R

_NODES, _WEIGHTS = roots_legendre(96)
_VELOCITY_WEIGHTS = .5 * (_NODES + 1.)
_AREA_WEIGHTS = .5 * _WEIGHTS


@dataclass(frozen=True)
class GaussianDryJetSection:
    """An axisymmetric gas-only radial diagnostic with conserved through-flow.

    The total mass flux density has a Gaussian shape with the integral disk's
    second radial moment. Hydrogen and its sensible enthalpy anomaly share the
    same shape when plotted per unit of mixed gas. The rich-core limit uses a
    bounded continuation through pure hydrogen. Radius is measured from the axis.
    """

    radius_m: float
    vapor_kg_s: float
    air_kg_s: float
    bulk_temperature_k: float
    ambient_temperature_k: float

    def __post_init__(self):
        thermals = (self.radius_m, self.bulk_temperature_k, self.ambient_temperature_k)
        amounts = (self.vapor_kg_s, self.air_kg_s)
        if (not np.isfinite((*thermals, *amounts)).all() or min(thermals) <= 0.
                or self.vapor_kg_s <= 0. or self.air_kg_s < 0.):
            raise ValueError("The dry jet section requires positive radius, vapor and temperatures, and nonnegative air")
        if self.sample(0.)[1] <= 0.:
            raise ValueError("The supplied bulk sensible deficit would imply a nonpositive centerline temperature")

    def _profiles(self, radius_m):
        shape = np.exp(-2. * (np.asarray(radius_m, dtype=float) / self.radius_m)**2)
        total = self.vapor_kg_s + self.air_kg_s
        mean = self.vapor_kg_s / total
        if mean == 1.:
            fraction = np.ones_like(shape)
        elif mean <= .5:
            fraction = 2. * mean * shape
        else:
            # Over the through-flow measure, shape is uniform on [0, 1].
            # The mean of 1 - (1 - shape)**(vapor / air) is vapor / total.
            with np.errstate(divide="ignore"):
                fraction = -np.expm1((self.vapor_kg_s / self.air_kg_s) * np.log1p(-shape))
        mass_density = (2. * total / (np.pi * self.radius_m**2)) * shape
        bulk_cold_power = ((self.vapor_kg_s * CP_H2 + self.air_kg_s * CP_AIR)
                           * (self.ambient_temperature_k - self.bulk_temperature_k))
        sensible = (bulk_cold_power / self.vapor_kg_s) * fraction
        return mass_density, fraction, sensible

    def flux_densities(self, radius_m):
        """Return hydrogen and air mass flux densities, and sensible cold power per area."""
        mass, fraction, sensible = self._profiles(radius_m)
        hydrogen = mass * fraction
        return hydrogen, mass - hydrogen, mass * sensible

    def sample(self, radius_m):
        """Return hydrogen vol% and dry gas temperature after recovering mixture heat capacity."""
        _, fraction, sensible = self._profiles(radius_m)
        h2_moles = fraction / M_H2
        total_moles = h2_moles + (1. - fraction) / M_AIR
        heat_capacity = fraction * CP_H2 + (1. - fraction) * CP_AIR
        return 100. * h2_moles / total_moles, self.ambient_temperature_k - sensible / heat_capacity


@dataclass(frozen=True)
class CoupledDryJetSection:
    """Pressure-matched dry Gaussian profiles with closed mass, momentum and sensible heat."""

    velocity_width_m: float
    scalar_to_velocity_width: float
    center_velocity_m_s: float
    center_hydrogen_fraction: float
    ambient_temperature_k: float
    pressure_pa: float
    sensible_deficit_per_kg_hydrogen: float
    thermal_to_velocity_width: float | None = None
    center_sensible_deficit_j_kg: float | None = None

    @classmethod
    def reconstruct(cls, vapor_kg_s, air_kg_s, bulk_velocity_m_s, bulk_temperature_k,
                    ambient_temperature_k, pressure_pa, *, scalar_to_velocity_width,
                    thermal_to_velocity_width=None):
        inputs = (vapor_kg_s, air_kg_s, bulk_velocity_m_s, bulk_temperature_k,
                  ambient_temperature_k, pressure_pa, scalar_to_velocity_width)
        if not np.isfinite(inputs).all() or min(inputs) <= 0.:
            raise ValueError("The coupled section requires positive state variables and nonzero entrained air")

        total = vapor_kg_s + air_kg_s
        bulk_fraction = vapor_kg_s / total
        sensible_per_hydrogen = ((vapor_kg_s * CP_H2 + air_kg_s * CP_AIR)
                                 * (ambient_temperature_k - bulk_temperature_k) / vapor_kg_s)
        if thermal_to_velocity_width is not None and thermal_to_velocity_width != scalar_to_velocity_width:
            return cls._independent_thermal_section(
                total, bulk_fraction, bulk_velocity_m_s, ambient_temperature_k, pressure_pa,
                scalar_to_velocity_width, thermal_to_velocity_width, sensible_per_hydrogen,
            )
        scalar_shape = _VELOCITY_WEIGHTS ** (1. / scalar_to_velocity_width**2)

        def density_weights(center_fraction):
            hydrogen = center_fraction * scalar_shape
            _, density = _dry_section_thermo(hydrogen, ambient_temperature_k, pressure_pa,
                                             sensible_per_hydrogen * hydrogen)
            return hydrogen, _AREA_WEIGHTS * density

        def fraction_error(center_fraction):
            hydrogen, weights = density_weights(center_fraction)
            return np.dot(weights, hydrogen) / weights.sum() - bulk_fraction

        # A Gaussian cannot represent every hydrogen-rich or cold section with bounded composition.
        limit = 1.
        if sensible_per_hydrogen > ambient_temperature_k * CP_H2:
            limit = ambient_temperature_k * CP_AIR / (
                sensible_per_hydrogen - ambient_temperature_k * (CP_H2 - CP_AIR)
            )
            limit = np.nextafter(limit, 0.)
        if fraction_error(limit) < 0.:
            raise ValueError("No bounded dry Gaussian section reproduces the specified bulk composition")
        center_fraction = brentq(fraction_error, 0., limit, xtol=1e-14)
        _, density_weight = density_weights(center_fraction)
        # With g=exp(-r²/B²), velocity and the cylindrical area Jacobian cancel one power of g.
        mass_factor = density_weight.sum()
        momentum_factor = np.dot(density_weight, _VELOCITY_WEIGHTS)
        center_velocity = bulk_velocity_m_s * mass_factor / momentum_factor
        width = sqrt(total / (np.pi * center_velocity * mass_factor))
        return cls(width, scalar_to_velocity_width, center_velocity, center_fraction, ambient_temperature_k,
                   pressure_pa, sensible_per_hydrogen)

    @classmethod
    def _independent_thermal_section(cls, total, bulk_fraction, bulk_velocity, ambient_temperature, pressure,
                                     scalar_width, thermal_width, sensible_per_hydrogen):
        if not np.isfinite(thermal_width) or thermal_width <= 0.:
            raise ValueError("The thermal-to-velocity width ratio must be finite and positive")
        scalar_power = 1. / scalar_width**2
        heat_power = 1. / thermal_width**2
        scalar_shape = _VELOCITY_WEIGHTS**scalar_power
        heat_shape = _VELOCITY_WEIGHTS**heat_power
        target_sensible = sensible_per_hydrogen * bulk_fraction

        def density_weights(center_fraction, deficit):
            hydrogen = center_fraction * scalar_shape
            _, rho = _dry_section_thermo(hydrogen, ambient_temperature, pressure, deficit * heat_shape)
            return hydrogen, _AREA_WEIGHTS * rho

        def deficit_limit(center_fraction):
            peak_capacity_gain = (CP_H2 - CP_AIR) * center_fraction
            # The smallest cp/thermal_shape bounds the admissible positive sensible deficit.
            # Check its interior stationary point as well as the centerline.
            power_gain = (scalar_power - heat_power) * peak_capacity_gain
            g = (heat_power * CP_AIR / power_gain)**(1. / scalar_power) if power_gain > heat_power*CP_AIR else 1.
            return .999 * ambient_temperature * (CP_AIR + peak_capacity_gain*g**scalar_power) / g**heat_power

        def sensible_error(center_fraction, deficit):
            _, w = density_weights(center_fraction, deficit)
            return deficit * np.dot(w, heat_shape) / w.sum() - target_sensible

        def profile(center_fraction):
            if target_sensible > 0.:
                limit = deficit_limit(center_fraction)
                center_deficit = limit if abs(sensible_error(center_fraction, limit)) < 1e-7 else brentq(
                    lambda h: sensible_error(center_fraction, h), 0., limit, xtol=1e-8
                )
            elif target_sensible < 0.:
                lower = 2. * target_sensible / np.mean(heat_shape)
                while sensible_error(center_fraction, lower) > 0.:
                    lower *= 2.
                center_deficit = brentq(lambda h: sensible_error(center_fraction, h), lower, 0., xtol=1e-8)
            else:
                center_deficit = 0.
            hydrogen, w = density_weights(center_fraction, center_deficit)
            return hydrogen, w, center_deficit

        def fraction_error(center_fraction):
            hydrogen, w, _ = profile(center_fraction)
            return np.dot(w, hydrogen) / w.sum() - bulk_fraction

        lower_fraction = 0.
        if target_sensible > 0.:
            def maximum_sensible_error(fraction):
                return sensible_error(fraction, deficit_limit(fraction))

            if maximum_sensible_error(1.) < 0.:
                raise ValueError("No positive-temperature dry Gaussian closes the specified sensible deficit")
            if maximum_sensible_error(0.) < 0.:
                lower_fraction = brentq(maximum_sensible_error, 0., 1., xtol=1e-14)
        if fraction_error(lower_fraction) > 0. or fraction_error(1.) < 0.:
            raise ValueError("No bounded dry Gaussian section reproduces the specified bulk composition")
        center_fraction = brentq(fraction_error, lower_fraction, 1., xtol=1e-14)
        _, weights, center_deficit = profile(center_fraction)
        mass_factor = weights.sum()
        center_velocity = bulk_velocity * mass_factor / np.dot(weights, _VELOCITY_WEIGHTS)
        width = sqrt(total / (np.pi * center_velocity * mass_factor))
        return cls(width, scalar_width, center_velocity, center_fraction, ambient_temperature, pressure,
                   sensible_per_hydrogen, thermal_width, center_deficit)

    def sample(self, radius_m):
        """Return axial speed (m/s), hydrogen mass fraction, temperature (K) and density (kg/m³)."""
        r = np.asarray(radius_m, dtype=float) / self.velocity_width_m
        hydrogen = self.center_hydrogen_fraction * np.exp(-(r / self.scalar_to_velocity_width)**2)
        speed = self.center_velocity_m_s * np.exp(-r**2)
        sensible = self.sensible_deficit_per_kg_hydrogen * hydrogen
        if self.thermal_to_velocity_width is not None:
            sensible = self.center_sensible_deficit_j_kg * np.exp(-(r / self.thermal_to_velocity_width)**2)
        temperature, density = _dry_section_thermo(hydrogen, self.ambient_temperature_k, self.pressure_pa, sensible)
        return speed, hydrogen, temperature, density

    def flux_densities(self, radius_m):
        """Return hydrogen, air, axial momentum and sensible deficit fluxes per square metre."""
        speed, hydrogen, temperature, density = self.sample(radius_m)
        mass = speed * density
        hydrogen_flux = mass * hydrogen
        cp = hydrogen * CP_H2 + (1. - hydrogen) * CP_AIR
        return hydrogen_flux, mass - hydrogen_flux, mass * speed, mass * cp * (self.ambient_temperature_k-temperature)


def _dry_section_thermo(hydrogen, ambient_temperature_k, pressure_pa, sensible_deficit):
    cp = hydrogen * CP_H2 + (1. - hydrogen) * CP_AIR
    mol_per_kg = hydrogen / M_H2 + (1. - hydrogen) / M_AIR
    t = ambient_temperature_k - sensible_deficit / cp
    return t, pressure_pa / (R * t * mol_per_kg)


@dataclass(frozen=True)
class JetRadialZones:
    core_radius_fraction: float
    core_vapor_share: float
    core_cold_share: float
    core_volpct: float
    annulus_volpct: float
    core_temperature_k: float
    annulus_temperature_k: float


def reconstruct_radial_zones(vapor_rate, liquid_volume, air_rate, temperature_k,
                             inlet_k, ambient_k, pressure_pa):
    # Integrate exp(-2 r^2/R^2) over the inner and outer equal-area bands.
    # Ambient air occupies an equal share in each band. No measured
    # concentration enters either partition.
    vapor_share = 1. / (1. + exp(-1.))
    gas_core = vapor_rate * vapor_share
    gas_outer = vapor_rate - gas_core
    air = air_rate / 2.
    cp_core = gas_core * CP_H2 + air * CP_AIR
    cp_outer = gas_outer * CP_H2 + air * CP_AIR
    total_deficit = (cp_core + cp_outer) * (ambient_k - temperature_k)
    core_deficit = total_deficit * vapor_share
    if total_deficit > 0.:
        # Preserve the summed sensible enthalpy with both temperatures
        # bounded by the bulk temperature range supported at the inlet.
        capacity = ambient_k - min(inlet_k, temperature_k)
        core_deficit = min(cp_core * capacity, max(total_deficit - cp_outer * capacity, core_deficit))
    core_k = ambient_k - core_deficit / cp_core if cp_core else temperature_k
    outer_k = ambient_k - (total_deficit - core_deficit) / cp_outer if cp_outer else temperature_k
    mole_core = gas_core / M_H2 + air / M_AIR
    mole_outer = gas_outer / M_H2 + air / M_AIR
    # A shared axial velocity makes cross-sectional area proportional to
    # the local volumetric flow, including the unresolved liquid volume.
    core_volume = mole_core * R * core_k / pressure_pa + liquid_volume * vapor_share
    outer_volume = mole_outer * R * outer_k / pressure_pa + liquid_volume * (1. - vapor_share)
    return JetRadialZones(
        sqrt(core_volume / (core_volume + outer_volume)),
        vapor_share, core_deficit / total_deficit if total_deficit else vapor_share,
        100. * gas_core / (M_H2 * mole_core) if mole_core else 0.,
        100. * gas_outer / (M_H2 * mole_outer) if mole_outer else 0.,
        core_k, outer_k,
    )
