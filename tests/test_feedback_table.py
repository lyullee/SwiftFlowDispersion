"""Check that compiled interpolation uses the same table and fallback cells."""

import importlib.util
import unittest

import numpy as np

from swiftflow_dispersion.feedback_table import make_feedback_lookup
from swiftflow_dispersion.moisture import CP_H2, M_H2, R


@unittest.skipUnless(importlib.util.find_spec("numba"), "Requires the fast extra")
class FeedbackTableTests(unittest.TestCase):
    def test_exact_interpolation_and_fallback(self):
        ambient, pressure, minimum = 293.15, 101325., 22.
        limit = 1.05 * pressure * M_H2 / (R * minimum)
        calls = []

        def diagnose(mass, cold):
            calls.append(mass.copy())
            temperature = ambient - .042 * cold
            density = np.where((mass > .48) & (mass < .66), np.nan, 1.2 - mass)
            return None, temperature, density

        plain = make_feedback_lookup(diagnose, ambient, pressure, minimum)
        compiled = make_feedback_lookup(diagnose, ambient, pressure, minimum, compile_lookup=True)
        rng = np.random.default_rng(33)
        mass = np.concatenate((np.geomspace(limit * 1e-9, limit, 1024), [0., limit, 2 * limit, -.01, np.nan]))
        inlet = np.concatenate((rng.uniform(minimum, ambient, 1024), [ambient, minimum, 15., 55., 55.]))
        cold = CP_H2 * mass * (ambient - inlet)
        expected = plain(mass, cold)
        actual = compiled(mass, cold)
        self.assertEqual(len(calls), 4)
        np.testing.assert_array_equal(calls[2], calls[3])
        for reference, result in zip(expected[1:], actual[1:], strict=True):
            np.testing.assert_array_equal(reference, result)

        knots = calls[0][:, 0]
        mass = np.concatenate((knots, np.nextafter(knots, 0.), np.nextafter(knots, np.inf)))
        inlet = np.resize(np.linspace(minimum, ambient, 96), mass.shape)
        cold = CP_H2 * mass * (ambient - inlet)
        for reference, result in zip(plain(mass, cold)[1:], compiled(mass, cold)[1:], strict=True):
            np.testing.assert_array_equal(reference, result)

    def test_extension_accepts_cold_content_below_physical_inlet_temperature(self):
        ambient, pressure, minimum = 289.73, 101325., 20.37
        calls = []

        def diagnose(mass, cold):
            calls.append(mass.shape)
            return None, ambient - cold, 1.2 - mass

        settings = dict(maximum_cold_j_kg=4.3e6)
        plain = make_feedback_lookup(diagnose, ambient, pressure, minimum, **settings)
        compiled = make_feedback_lookup(diagnose, ambient, pressure, minimum, compile_lookup=True, **settings)
        mass = np.array([.004, .005, .012])
        cold = mass * np.array([3.8e6, 4.0e6, 4.3e6])
        for expected, actual in zip(plain(mass, cold)[1:], compiled(mass, cold)[1:], strict=True):
            np.testing.assert_array_equal(expected, actual)
        self.assertEqual(len(calls), 2, "Queries in the extended range should not invoke the EOS")


if __name__ == "__main__":
    unittest.main()
