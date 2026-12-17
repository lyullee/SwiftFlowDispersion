"""Pressure-bounded hydrogen nozzle states for integral-jet initialization."""

from dataclasses import dataclass
from math import pi, sqrt

import numpy as np

from .cryogenic import FlashState, hydrogen_flash


@dataclass(frozen=True)
class NozzleState:
    """Ambient-pressure effective source and its upstream energy ledger."""

    flash: FlashState
    feed_density_kg_m3: float
    feed_speed_m_s: float
    exit_speed_m_s: float
    feed_static_enthalpy_j_kg: float
    feed_stagnation_enthalpy_j_kg: float
    exit_static_enthalpy_j_kg: float
    exit_area_m2: float


def resolve_liquid_nozzle(rate_kg_s, pressure_pa, temperature_k, diameter_m, ambient_pressure_pa,
                          *, expansion_kinetics="feed_momentum", fluid="Hydrogen"):
    """Bound a measured liquid feed by two energy-consistent velocity models.

    Feed momentum retains the measured-flow velocity at the upstream liquid
    density. Reversible expansion converts the isentropic enthalpy drop to
    axial kinetic energy. The latter is an ideal expansion bound and does not
    model wall friction, slip, or an independently verified discharge coefficient.
    The effective ambient-pressure area follows from continuity.
    """
    if (not np.isfinite([rate_kg_s, pressure_pa, diameter_m, ambient_pressure_pa]).all()
            or min(rate_kg_s, diameter_m, ambient_pressure_pa) <= 0.
            or pressure_pa < ambient_pressure_pa):
        raise ValueError("Require positive flow, bore, and pressure above or equal to ambient")
    if expansion_kinetics not in ("feed_momentum", "reversible"):
        raise ValueError("Unknown nozzle expansion kinetics")
    from CoolProp.CoolProp import PhaseSI, PropsSI

    if temperature_k is not None and (
            not np.isfinite(temperature_k) or temperature_k <= 0.
            or PhaseSI("P", pressure_pa, "T", temperature_k, fluid) != "liquid"):
        raise ValueError("Explicit feed temperature must identify a liquid state")
    key, value = ("Q", 0.) if temperature_k is None else ("T", temperature_k)
    density = PropsSI("Dmass", "P", pressure_pa, key, value, fluid)
    static = PropsSI("Hmass", "P", pressure_pa, key, value, fluid)
    speed_in = rate_kg_s / (density * pi * diameter_m**2 / 4.)
    stagnation = static + .5 * speed_in**2
    if expansion_kinetics == "reversible":
        entropy = PropsSI("Smass", "P", pressure_pa, key, value, fluid)
        static_out = min(static, PropsSI("Hmass", "P", ambient_pressure_pa, "Smass", entropy, fluid))
        speed_out = sqrt(2. * (stagnation - static_out))
    else:
        static_out, speed_out = static, speed_in
    flash = hydrogen_flash(ambient_pressure_pa, None, ambient_pressure_pa, fluid=fluid,
                           upstream_enthalpy_j_kg=static_out)
    mixture_density = PropsSI("Dmass", "P", ambient_pressure_pa, "Hmass", static_out, fluid)
    return NozzleState(flash, density, speed_in, speed_out, static, stagnation, static_out,
                       rate_kg_s / (mixture_density * speed_out))
