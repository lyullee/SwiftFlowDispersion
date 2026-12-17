"""Ideal moist-air equilibrium diagnostics for the independent LH2 solver."""

from math import exp

import numpy as np
from scipy.optimize import brentq

R = 8.314462618
M_H2, M_AIR, M_WATER = 0.00201588, 0.02896546, 0.01801528
CP_H2, CP_AIR, CP_VAPOR, CP_LIQUID, CP_ICE = 14300., 1005., 1850., 4180., 2100.
TRIPLE_K, TRIPLE_PA = 273.16, 611.657
VAPORIZATION_J_KG, FUSION_J_KG = 2.501e6, 333550.


def saturation_pressure(temperature):
    """Constant-latent-heat Clausius–Clapeyron approximation anchored at the triple point."""
    latent = VAPORIZATION_J_KG + FUSION_J_KG * (temperature < TRIPLE_K)
    return TRIPLE_PA * np.exp(latent * M_WATER / R * (1 / TRIPLE_K - 1 / temperature))


class JetMoistAir:
    """Pressure-matched equilibrium with prescribed entrained mass flow."""

    def __init__(self, ambient_k, pressure_pa, relative_humidity):
        water_fraction = relative_humidity * float(saturation_pressure(ambient_k)) / pressure_pa
        if not 0. <= water_fraction < 1.:
            raise ValueError("Ambient water partial pressure must be below total pressure")
        molar_mass = (1. - water_fraction) * M_AIR + water_fraction * M_WATER
        self.density_kg_m3 = pressure_pa * molar_mass / (R * ambient_k)
        self.dry_moles_per_kg = (1. - water_fraction) / molar_mass
        self.water_moles_per_kg = water_fraction / molar_mass
        self.ambient_k = ambient_k
        self.pressure_pa = pressure_pa
        self.ambient_water_enthalpy = VAPORIZATION_J_KG + CP_VAPOR * (ambient_k - TRIPLE_K)

    def state(self, temperature, air_kg_s, hydrogen_kg_s, ice):
        """Return gas molar flow, air enthalpy deficit and condensate mass flow."""
        dry = air_kg_s * self.dry_moles_per_kg
        water = air_kg_s * self.water_moles_per_kg
        nonwater = hydrogen_kg_s / M_H2 + dry
        latent = VAPORIZATION_J_KG + FUSION_J_KG * (temperature < TRIPLE_K)
        saturation = TRIPLE_PA * exp(latent * M_WATER / R * (1. / TRIPLE_K - 1. / temperature))
        if water * self.pressure_pa > saturation * (nonwater + water):
            vapor = saturation * nonwater / (self.pressure_pa - saturation)
        else:
            vapor = water
        condensate = (water - vapor) * M_WATER
        capacity = dry * M_AIR * CP_AIR + vapor * M_WATER * CP_VAPOR
        condensed_enthalpy = (CP_ICE if ice else CP_LIQUID) * (temperature - TRIPLE_K) - FUSION_J_KG * ice
        deficit = capacity * (self.ambient_k - temperature) + condensate * (
            self.ambient_water_enthalpy - condensed_enthalpy)
        return nonwater + vapor, deficit, condensate

    def mix(self, inlet_k, air_kg_s, hydrogen_kg_s, heat_power_w, evaporation_w):
        """Solve gas temperature and the air enthalpy deficit for an open section."""
        def balance(temperature, ice):
            deficit = self.state(temperature, air_kg_s, hydrogen_kg_s, ice)[1]
            return deficit + heat_power_w - evaporation_w - CP_H2 * hydrogen_kg_s * (temperature - inlet_k)

        lower, upper = inlet_k, self.ambient_k
        if lower <= TRIPLE_K <= upper:
            ice_balance = balance(TRIPLE_K, True)
            water_balance = balance(TRIPLE_K, False)
            if water_balance <= 0. <= ice_balance:
                moles, _, condensate = self.state(TRIPLE_K, air_kg_s, hydrogen_kg_s, False)
                deficit = evaporation_w - heat_power_w + CP_H2 * hydrogen_kg_s * (TRIPLE_K - inlet_k)
                return TRIPLE_K, moles, deficit, condensate
            if ice_balance < 0.:
                upper = TRIPLE_K
            else:
                lower = TRIPLE_K
        ice = upper <= TRIPLE_K
        if balance(lower, ice) <= 0.:
            temperature = lower
        elif balance(upper, ice) >= 0.:
            temperature = upper
        else:
            temperature = brentq(balance, lower, upper, args=(ice,), xtol=1e-7)
        return (temperature, *self.state(temperature, air_kg_s, hydrogen_kg_s, ice))


def _moist_state(temperature, ice, saturation_pa, h2, h2_moles, cold, ambient_k, pressure_pa,
                 ambient_fraction, mixing_ratio, ambient_vapor_enthalpy):
    remainder = np.maximum(pressure_pa / (R * temperature) - h2_moles, 0.)
    vapor_moles = np.minimum(remainder * ambient_fraction,
                             saturation_pa / (R * temperature))
    dry_moles = remainder - vapor_moles
    vapor = M_WATER * vapor_moles
    condensate = M_WATER * np.maximum(dry_moles * mixing_ratio - vapor_moles, 0.)
    phase_heat_capacity = CP_LIQUID + (CP_ICE - CP_LIQUID) * ice
    condensed_enthalpy = phase_heat_capacity * (temperature - TRIPLE_K) - FUSION_J_KG * ice
    water_cooling = (vapor * CP_VAPOR * (ambient_k - temperature)
                     + condensate * (ambient_vapor_enthalpy - condensed_enthalpy))
    residual = ((ambient_k - temperature) * (CP_H2 * h2 + CP_AIR * M_AIR * dry_moles)
                + water_cooling - cold)
    density = h2 + dry_moles * M_AIR + vapor + condensate
    return residual, density, vapor, condensate


def ideal_moist_mixture(direct, pool, flash, ambient_k, pressure_pa, relative_humidity, *,
                        cold_content_j_m3=None, compile_equilibrium=False, parallel_equilibrium=False):
    """Solve local isobaric moisture and sensible/latent enthalpy equilibrium.

    RH is a fraction measured relative to the equilibrium surface at ambient
    temperature. Condensate is at the local temperature and occupies
    negligible volume. This is a diagnostic from mean hydrogen mass fields.
    """
    settings = (ambient_k, pressure_pa, relative_humidity, flash.vapor_temperature_k,
                flash.saturation_temperature_k)
    if (not np.isfinite(settings).all() or not 200 <= ambient_k <= 330 or pressure_pa <= 0
            or not 0 <= relative_humidity <= 1
            or min(settings[3:]) <= 0 or max(settings[3:]) > ambient_k):
        raise ValueError("Moist diagnostic requires cold hydrogen, ambient 200–330 K, and RH in [0,1]")
    ambient_partial = float(relative_humidity * saturation_pressure(ambient_k))
    if ambient_partial >= pressure_pa:
        raise ValueError("Ambient water partial pressure must be below total pressure")
    mixing_ratio = ambient_partial / (pressure_pa - ambient_partial)
    direct, pool = np.broadcast_arrays(np.asarray(direct, dtype=float), np.asarray(pool, dtype=float))
    hydrogen = direct + pool
    active = np.isfinite(hydrogen) & (direct >= 0) & (pool >= 0) & (hydrogen > 0)
    clear = (direct == 0) & (pool == 0)
    if cold_content_j_m3 is not None:
        cold_content = np.broadcast_to(cold_content_j_m3, hydrogen.shape)
        active |= clear & np.isfinite(cold_content) & (cold_content > 0.)
        clear &= ~active
    ambient_water = ambient_partial * M_WATER / (R * ambient_k)
    ambient_density = (pressure_pa - ambient_partial) * M_AIR / (R * ambient_k) + ambient_water
    outputs = [np.where(clear, value, np.nan) for value in
               (0., ambient_k, ambient_density, ambient_water, 0., 0.)]
    if not active.any():
        return tuple(outputs)
    h2 = hydrogen[active]
    h2_moles = h2 / M_H2
    cold = CP_H2 * ((ambient_k - flash.vapor_temperature_k) * direct[active]
                     + (ambient_k - flash.saturation_temperature_k) * pool[active])
    if cold_content_j_m3 is not None:
        cold = cold_content[active]
    ambient_vapor_enthalpy = VAPORIZATION_J_KG + CP_VAPOR * (ambient_k - TRIPLE_K)
    minimum_k = min(flash.vapor_temperature_k, flash.saturation_temperature_k)
    arguments = (h2, h2_moles, cold, ambient_k, pressure_pa, ambient_partial / pressure_pa,
                 mixing_ratio, ambient_vapor_enthalpy)
    if compile_equilibrium:
        from numba import get_num_threads

        from .fast_moisture import solve_equilibrium, solve_equilibrium_parallel

        # Hydrogen displaces ambient gas, so its addition can only lower
        # the unsaturated water partial pressure below the ambient value.
        if ambient_partial > 0.:
            latent = VAPORIZATION_J_KG + FUSION_J_KG * (ambient_partial < TRIPLE_PA)
            log_pressure_ratio = np.log(ambient_partial) - np.log(TRIPLE_PA)
            dew_point = 1 / (1 / TRIPLE_K - R * log_pressure_ratio / (latent * M_WATER))
            # Keep roundoff at saturation on the full calculation path.
            guaranteed_unsaturated_k = dew_point + 1e-8
        else:
            guaranteed_unsaturated_k = 0.
        threads = get_num_threads() if parallel_equilibrium else 1
        solve = solve_equilibrium_parallel if threads > 1 and h2.size >= max(1024, 256 * threads) else solve_equilibrium
        values = solve(minimum_k, guaranteed_unsaturated_k, *arguments)
    else:
        values = _numpy_equilibrium(minimum_k, *arguments)
    for output, values_for_field in zip(outputs, values, strict=True):
        output[active] = values_for_field
    return tuple(outputs)


def _numpy_equilibrium(minimum_k, h2, h2_moles, cold, ambient_k, pressure_pa,
                       ambient_fraction, mixing_ratio, ambient_vapor_enthalpy):
    def state(temperature, ice):
        return _moist_state(temperature, ice, saturation_pressure(temperature),
                            h2, h2_moles, cold, ambient_k, pressure_pa,
                            ambient_fraction, mixing_ratio, ambient_vapor_enthalpy)

    low = np.full_like(h2, minimum_k)
    high = np.full_like(h2, ambient_k)
    for _ in range(40):
        midpoint = (low + high) / 2
        residual = state(midpoint, midpoint < TRIPLE_K)[0]
        low = np.where(residual > 0, midpoint, low)
        high = np.where(residual > 0, high, midpoint)
    temperature = (low + high) / 2
    ice = temperature < TRIPLE_K
    _, density, vapor, condensate = state(temperature, ice)
    ice_fraction = ice.astype(float)
    if minimum_k <= TRIPLE_K <= ambient_k:
        liquid_residual, triple_density, triple_vapor, triple_condensate = state(TRIPLE_K, False)
        ice_residual = state(TRIPLE_K, True)[0]
        coexist = (liquid_residual < 0) & (ice_residual > 0)
        fraction = np.divide(-liquid_residual, ice_residual - liquid_residual,
                             out=np.zeros_like(h2), where=coexist)
        ice_fraction = np.where(coexist, fraction, ice_fraction)
        temperature = np.where(coexist, TRIPLE_K, temperature)
        density = np.where(coexist, triple_density, density)
        vapor = np.where(coexist, triple_vapor, vapor)
        condensate = np.where(coexist, triple_condensate, condensate)
    h2_fraction = h2_moles * (R * temperature) / pressure_pa
    valid = h2_fraction <= 1 + 1e-8
    fields = (100 * np.minimum(h2_fraction, 1.), temperature, density, vapor, condensate,
              condensate * ice_fraction)
    return tuple(np.where(valid, values, np.nan) for values in fields)
