"""Optional compiled execution of the shared moist equilibrium equations."""

import numpy as np
from numba import njit, prange
from numba.extending import register_jitable

from .moisture import CP_AIR, CP_H2, CP_VAPOR, M_AIR, M_WATER, R, TRIPLE_K, _moist_state, saturation_pressure

register_jitable(saturation_pressure)
register_jitable(_moist_state)


@register_jitable
def _saturation_cap(temperature, guaranteed_unsaturated_k):
    return np.inf if temperature >= guaranteed_unsaturated_k else saturation_pressure(temperature)


@register_jitable
def _solve_cells(fields, start, stop, minimum_k, guaranteed_unsaturated_k, hydrogen, moles, cold,
                 ambient_k, pressure_pa, ambient_fraction, mixing_ratio, ambient_vapor_enthalpy):
    contains_triple = minimum_k <= TRIPLE_K <= ambient_k
    mixture_molar_cp = CP_AIR * M_AIR * (1. - ambient_fraction) + CP_VAPOR * M_WATER * ambient_fraction
    pressure_over_r = pressure_pa / R
    pressure_heat = mixture_molar_cp * pressure_over_r
    for i in range(start, stop):
        state_args = (hydrogen[i], moles[i], cold[i], ambient_k, pressure_pa,
                      ambient_fraction, mixing_ratio, ambient_vapor_enthalpy)
        low, high = minimum_k, ambient_k
        # Above the ambient dew point no participating water can condense.
        # Multiplying the sensible heat balance by T gives a quadratic.
        # Use its rationalized solution to avoid cancellation when the
        # hydrogen and moist-air molar heat capacities are nearly equal.
        heat_capacity_offset = CP_H2 * hydrogen[i] - mixture_molar_cp * moles[i]
        linear = pressure_heat + cold[i] - ambient_k * heat_capacity_offset
        discriminant = linear * linear + 4. * heat_capacity_offset * ambient_k * pressure_heat
        if discriminant > 0.:
            denominator = linear + np.sqrt(discriminant)
            if denominator > 0.:
                temperature = 2. * ambient_k * pressure_heat / denominator
                h2_fraction = moles[i] * temperature / pressure_over_r
                if max(minimum_k, guaranteed_unsaturated_k) <= temperature <= ambient_k and h2_fraction <= 1.:
                    _, density, vapor, condensate = _moist_state(temperature, False, np.inf, *state_args)
                    fields[0, i] = 100. * h2_fraction
                    fields[1, i] = temperature
                    fields[2, i] = density
                    fields[3, i] = vapor
                    fields[4, i] = condensate
                    fields[5, i] = 0.
                    continue
        for _ in range(40):
            midpoint = (low + high) / 2
            saturation = _saturation_cap(midpoint, guaranteed_unsaturated_k)
            residual = _moist_state(midpoint, midpoint < TRIPLE_K, saturation, *state_args)[0]
            if residual > 0:
                low = midpoint
            else:
                high = midpoint
        temperature = (low + high) / 2
        ice = temperature < TRIPLE_K
        saturation = _saturation_cap(temperature, guaranteed_unsaturated_k)
        _, density, vapor, condensate = _moist_state(temperature, ice, saturation, *state_args)
        ice_fraction = 1. if ice else 0.
        if contains_triple:
            triple_saturation = _saturation_cap(TRIPLE_K, guaranteed_unsaturated_k)
            liquid_residual, triple_density, triple_vapor, triple_condensate = _moist_state(
                TRIPLE_K, False, triple_saturation, *state_args,
            )
            ice_residual = _moist_state(TRIPLE_K, True, triple_saturation, *state_args)[0]
            if liquid_residual < 0 < ice_residual:
                ice_fraction = -liquid_residual / (ice_residual - liquid_residual)
                temperature = TRIPLE_K
                density, vapor, condensate = triple_density, triple_vapor, triple_condensate
        h2_fraction = moles[i] * (R * temperature) / pressure_pa
        if h2_fraction <= 1 + 1e-8:
            fields[0, i] = 100 * min(h2_fraction, 1.)
            fields[1, i] = temperature
            fields[2, i] = density
            fields[3, i] = vapor
            fields[4, i] = condensate
            fields[5, i] = condensate * ice_fraction


@njit(cache=True, nogil=True)
def solve_equilibrium(minimum_k, guaranteed_unsaturated_k, hydrogen, moles, cold, ambient_k, pressure_pa,
                      ambient_fraction, mixing_ratio, ambient_vapor_enthalpy):
    """Evaluate each cell in a scalar loop without allocating bisection arrays."""
    fields = np.full((6, hydrogen.size), np.nan)
    _solve_cells(fields, 0, hydrogen.size, minimum_k, guaranteed_unsaturated_k, hydrogen, moles, cold,
                 ambient_k, pressure_pa, ambient_fraction, mixing_ratio, ambient_vapor_enthalpy)
    return fields


@njit(cache=True, nogil=True, parallel=True)
def solve_equilibrium_parallel(minimum_k, guaranteed_unsaturated_k, hydrogen, moles, cold, ambient_k,
                               pressure_pa, ambient_fraction, mixing_ratio, ambient_vapor_enthalpy):
    """Evaluate fixed batches of independent cells with the same arithmetic."""
    fields = np.full((6, hydrogen.size), np.nan)
    batch_size = 256
    for batch in prange((hydrogen.size + batch_size - 1) // batch_size):
        start = np.int64(batch) * batch_size
        stop = min(start + batch_size, hydrogen.size)
        _solve_cells(fields, start, stop, minimum_k, guaranteed_unsaturated_k, hydrogen, moles, cold,
                     ambient_k, pressure_pa, ambient_fraction, mixing_ratio, ambient_vapor_enthalpy)
    return fields
