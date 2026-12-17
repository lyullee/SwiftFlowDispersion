"""Ideal-gas hydrogen sensible enthalpy for a dry jet section."""

from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq


@lru_cache(maxsize=2)
def hydrogen_sensible_table(fluid):
    """Return the ideal-gas enthalpy table for the selected spin composition."""
    from CoolProp.CoolProp import PropsSI

    if fluid not in ("Hydrogen", "ParaHydrogen"):
        raise ValueError("Sensible enthalpy supports Hydrogen or ParaHydrogen")
    temperatures = np.linspace(15., 600., 11701)
    cp = PropsSI("CP0MASS", "T|gas", temperatures, "P", 100., fluid)
    if not np.all(np.isfinite(cp) & (cp > 0.)):
        raise ValueError("Invalid hydrogen ideal-gas heat capacity")
    enthalpies = cumulative_trapezoid(cp, temperatures, initial=0.)
    return temperatures, enthalpies


def dry_jet_sensible_temperature(table, inlet_k, vapor_rate, air_capacity, heat_power_w):
    """Invert the gas sensible gain above the inlet after evaporation."""
    if heat_power_w <= 0.:
        return inlet_k
    temperatures, enthalpies = table
    inlet_enthalpy = np.interp(inlet_k, temperatures, enthalpies)

    def residual(temperature):
        vapor_gain = vapor_rate * (np.interp(temperature, temperatures, enthalpies) - inlet_enthalpy)
        return vapor_gain + air_capacity * (temperature - inlet_k) - heat_power_w

    if residual(temperatures[-1]) < 0.:
        raise ValueError("Dry jet section exceeds the hydrogen sensible enthalpy table")
    return brentq(residual, inlet_k, temperatures[-1], xtol=1e-8)
