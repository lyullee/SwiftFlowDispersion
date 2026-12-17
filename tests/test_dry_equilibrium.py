"""Checks of the closed-form dry enthalpy inversion."""

import unittest

import numpy as np
import pytest

from swiftflow_dispersion.cryogenic import FlashState, ideal_dry_mixture
from swiftflow_dispersion.moisture import CP_AIR, CP_H2, M_AIR, M_H2, R


def bracketed_temperature(mass, cold_j_m3, ambient, pressure, low, high):
    """Independent monotone inversion of the fixed-volume energy equation."""
    lower, upper = np.full_like(mass, low), np.full_like(mass, high)
    for _ in range(48):
        trial = (lower + upper) / 2
        air_moles = np.maximum(pressure / (R * trial) - mass / M_H2, 0.)
        trial_energy = (ambient - trial) * (CP_H2 * mass + CP_AIR * M_AIR * air_moles)
        lower = np.where(trial_energy > cold_j_m3, trial, lower)
        upper = np.where(trial_energy <= cold_j_m3, trial, upper)
    return (lower + upper) / 2


class DryEquilibriumTests(unittest.TestCase):
    def test_compiled_override_matches_numpy_across_phase_limits(self):
        pytest.importorskip("numba")
        ambient, pressure, low = 285., 100_000., 20.37
        flash = FlashState(1., 410., low, 1.)
        ambient_limit = pressure * M_H2 / (R * ambient)
        cold_limit = pressure * M_H2 / (R * low)
        rng = np.random.default_rng(2026)
        samples = np.r_[-.1, 0., .001, ambient_limit, cold_limit,
                        np.nextafter(cold_limit, np.inf), cold_limit * 1.001, np.nan, np.inf,
                        np.power(10., rng.uniform(-14., .3, 256))]
        mass, cold = np.meshgrid(samples, [-1e10, -2000., 0., 2000., 1e10, np.nan])
        with np.errstate(invalid="ignore"):
            expected = ideal_dry_mixture(mass, np.zeros_like(mass), flash, ambient, pressure,
                                         cold_content_j_m3=cold)
        actual = ideal_dry_mixture(mass, np.zeros_like(mass), flash, ambient, pressure,
                                   cold_content_j_m3=cold, compile_equilibrium=True)
        np.testing.assert_array_equal(actual, expected)

    def test_cold_air_without_hydrogen(self):
        ambient, pressure, target = 285., 101325., 220.
        flash = FlashState(1., 25., 20., 1.)
        density = pressure * M_AIR / (R * target)
        volpct, temperature, result_density = ideal_dry_mixture(
            np.zeros(1), np.zeros(1), flash, ambient, pressure,
            cold_content_j_m3=np.array([density * CP_AIR * (ambient - target)]),
        )
        np.testing.assert_allclose([volpct[0], temperature[0], result_density[0]], [0., target, density])

    def test_matches_enthalpy_inversion_for_cold_and_hot_sources(self):
        rng = np.random.default_rng(2026)
        mass = np.power(10., rng.uniform(-9., .3, 4000))
        ambient, pressure, lower, upper = 285., 100_000., 20.4, 410.
        heat = mass * CP_H2 * (ambient - rng.uniform(lower, upper, mass.size))
        flash = FlashState(1., upper, lower, 1.)
        expected_temperature = bracketed_temperature(mass, heat, ambient, pressure, lower, upper)
        expected_fraction = (mass / M_H2) / (pressure / (R * expected_temperature))
        valid = expected_fraction <= 1 + 1e-8
        volpct, temp, density = ideal_dry_mixture(mass, np.zeros_like(mass), flash, ambient, pressure,
                                                 cold_content_j_m3=heat)
        np.testing.assert_array_equal(np.isfinite(volpct), valid)
        np.testing.assert_allclose(temp[valid], expected_temperature[valid], atol=1e-9, rtol=0)
        np.testing.assert_allclose(volpct[valid], 100 * expected_fraction[valid], atol=1e-9, rtol=0)
        expected_density = mass + M_AIR * (pressure / (R * expected_temperature) - mass / M_H2)
        np.testing.assert_allclose(density[valid], expected_density[valid], atol=1e-11, rtol=0)

    def test_air_saturated_hydrogen_and_finite_volume_limit(self):
        ambient, pressure, cold = 290., 101325., 20.37
        saturation = pressure * M_H2 / (R * cold)
        flash = FlashState(1., cold, cold, 1.)
        masses = np.array([0., saturation, 1.001 * saturation])
        volpct, temp, density = ideal_dry_mixture(masses, np.zeros(3), flash, ambient, pressure)
        np.testing.assert_allclose(volpct, [0., 100., np.nan], atol=1e-12)
        np.testing.assert_allclose(temp, [ambient, cold, np.nan], atol=1e-12)
        np.testing.assert_allclose(density, [pressure * M_AIR / (R * ambient), saturation, np.nan], atol=1e-12)

    def test_cold_content_override_is_bounded(self):
        ambient, pressure, cold = 285., 100_000., 20.37
        flash = FlashState(1., cold, cold, 1.)
        mass = np.full(3, .005)
        volpct, temperature, _ = ideal_dry_mixture(mass, np.zeros(3), flash, ambient, pressure,
                                                  cold_content_j_m3=[-1e10, 1e10, np.nan])
        np.testing.assert_allclose(temperature, [ambient, cold, np.nan], atol=1e-12)
        self.assertTrue(np.isnan(volpct[-1]))


if __name__ == "__main__":
    unittest.main()
