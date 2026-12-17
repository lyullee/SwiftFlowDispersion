"""Independent pressure, continuity and energy checks for the nozzle boundary."""

from math import pi

import pytest

from swiftflow_dispersion.nozzle import resolve_liquid_nozzle

coolprop = pytest.importorskip("CoolProp.CoolProp")


@pytest.mark.parametrize("option", ["feed_momentum", "reversible"])
def test_nozzle_keeps_measured_mass_flow_and_stagnation_enthalpy(option):
    rate, pressure, diameter, ambient = .8317, 1101325., .0254, 101325.
    state = resolve_liquid_nozzle(rate, pressure, None, diameter, ambient, expansion_kinetics=option)
    feed_mass = state.feed_density_kg_m3 * state.feed_speed_m_s * pi * diameter**2 / 4
    density = coolprop.PropsSI("Dmass", "P", ambient, "Hmass", state.exit_static_enthalpy_j_kg, "Hydrogen")
    exhaust_mass = density * state.exit_speed_m_s * state.exit_area_m2
    assert feed_mass == pytest.approx(rate, abs=1e-12)
    assert exhaust_mass == pytest.approx(rate, abs=1e-12)
    assert state.exit_static_enthalpy_j_kg + .5 * state.exit_speed_m_s**2 == pytest.approx(
        state.feed_stagnation_enthalpy_j_kg, abs=1e-8)
    assert 0. < state.flash.vapor_mass_fraction < 1.


def test_reversible_boundary_reduces_static_enthalpy_and_increases_momentum():
    fixed = resolve_liquid_nozzle(.8317, 1101325., None, .0254, 101325.)
    ideal = resolve_liquid_nozzle(.8317, 1101325., None, .0254, 101325., expansion_kinetics="reversible")
    assert ideal.exit_speed_m_s > fixed.exit_speed_m_s
    assert ideal.flash.vapor_mass_fraction < fixed.flash.vapor_mass_fraction
