"""Check compiled humid diagnostics across the condensation and freezing branches."""

import importlib.util
from types import SimpleNamespace
import unittest

import numpy as np

from swiftflow_dispersion.moisture import (
    CP_H2, CP_VAPOR, M_H2, TRIPLE_K, VAPORIZATION_J_KG, _moist_state,
    ideal_moist_mixture, saturation_pressure,
)


@unittest.skipUnless(importlib.util.find_spec("numba"), "Requires the fast extra")
class MoistureEquilibriumTests(unittest.TestCase):
    def test_compiled_matches_vectorized_with_invalid_and_frozen_cells(self):
        flash = SimpleNamespace(vapor_temperature_k=23., saturation_temperature_k=21.)
        ambient, pressure, humidity = 293.15, 101325., .95
        vapor_pressure = humidity * saturation_pressure(ambient)
        vapor_enthalpy = VAPORIZATION_J_KG + CP_VAPOR * (ambient - TRIPLE_K)
        h2 = .035
        args = (h2, h2 / M_H2, 0., ambient, pressure, vapor_pressure / pressure,
                vapor_pressure / (pressure - vapor_pressure), vapor_enthalpy)
        liquid = _moist_state(TRIPLE_K, False, saturation_pressure(TRIPLE_K), *args)[0]
        ice = _moist_state(TRIPLE_K, True, saturation_pressure(TRIPLE_K), *args)[0]
        coexist_cold = (liquid + ice) / 2
        self.assertGreater(ice, liquid)

        inputs = (np.array([0., -.1, np.nan, h2, h2, h2, 20., 0.]), 0., flash, ambient, pressure, humidity)
        cold = np.array([0., 0., np.nan, 0., coexist_cold, CP_H2 * h2 * (ambient - 21.), 0., 50_000.])
        reference = ideal_moist_mixture(*inputs, cold_content_j_m3=cold)
        result = ideal_moist_mixture(*inputs, cold_content_j_m3=cold, compile_equilibrium=True)
        for actual, expected in zip(result, reference, strict=True):
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        concentration, temperature, _, _, condensate, frozen = result
        self.assertEqual(concentration[0], 0.)
        self.assertTrue(np.isnan(concentration[[1, 2, 6]]).all())
        self.assertEqual(temperature[4], TRIPLE_K)
        self.assertGreater(condensate[4], 0.)
        self.assertAlmostEqual(frozen[4] / condensate[4], .5)
        self.assertGreater(frozen[5], 0.)
        self.assertEqual(concentration[-1], 0.)
        self.assertLess(temperature[-1], ambient)

    def test_prescribed_source_temperatures_reproduce_reference(self):
        flash = SimpleNamespace(vapor_temperature_k=40., saturation_temperature_k=22.)
        direct = np.geomspace(1e-12, .5, 96).reshape(12, 8)
        pool = np.geomspace(1e-11, .3, 12)[:, None]
        args = (direct, pool, flash, 310., 88000., .75)
        reference = ideal_moist_mixture(*args)
        result = ideal_moist_mixture(*args, compile_equilibrium=True)
        for actual, expected in zip(result, reference, strict=True):
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
