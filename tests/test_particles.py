"""Independent checks of particle sampling, reporting, and wall fluxes."""

import unittest

import numpy as np
from scipy.integrate import dblquad
from scipy.stats import poisson

from swiftflow_dispersion import CartesianGrid, ReleaseHistory, run_particles
from swiftflow_dispersion.wind import FaceWind, inflow_field, obstacle_wind, rasterize_boxes


class ParticleTests(unittest.TestCase):
    def test_uniform_wind_and_reporting_clock(self):
        grid = CartesianGrid((15, 1, 1), (1., 1., 1.))
        solid = np.zeros((1, 1, 15), dtype=bool)
        wind = FaceWind(np.ones((1, 1, 16)), np.zeros((1, 2, 15)), np.zeros((2, 1, 15)))
        sources = [((0, 0, 0), ReleaseHistory((0., .125), (8.,)), 75.)]

        def run(interval):
            return run_particles(grid, [(3., wind, None)], solid, sources, duration_s=3.,
                                 output_interval_s=interval, count=100_000, seed=42)

        result = run(1.)
        refined = run(.25)
        field = result.mass.concentration_kg_m3
        np.testing.assert_array_equal(field, run(1.).mass.concentration_kg_m3)
        regrouped = refined.mass.concentration_kg_m3.reshape(3, 4, 1, 1, 15).mean(axis=1)
        np.testing.assert_allclose(regrouped, field, atol=2e-13, rtol=0)
        # Unit jump rate implies Poisson displacement for any fixed launch time.
        expected = [8 * dblquad(lambda launch, t: poisson.pmf(cell, t - launch),
                              2., 3., 0., .125)[0] for cell in range(15)]
        np.testing.assert_allclose(field[2, 0, 0], expected, atol=.003, rtol=0)
        np.testing.assert_allclose(result.cold_content_j_m3, 75 * field, atol=2e-11)
        self.assertAlmostEqual(result.mass.balance_error_kg, 0., places=12)

    def test_time_varying_diffusion_stays_inside_closed_chamber(self):
        grid = CartesianGrid((8, 5, 2), (1., 1., 1.))
        boxes = [(3, 0, 1, 5, 2)]
        solid = rasterize_boxes(grid, boxes)
        still, direction = inflow_field(grid, 0, 270, 10, .1)
        wind = obstacle_wind(grid, solid, still, direction, boxes)
        sources = [((1, 2, 0), ReleaseHistory((0., 1., 2., 3.), (.5, 0., .25)), 100.)]
        periods = [(2., wind, None), (4., wind, (1., .4, .1))]
        result = run_particles(grid, periods, solid, sources, duration_s=4., output_interval_s=1.,
                               count=40_000)
        field = result.mass.concentration_kg_m3
        self.assertEqual(result.mass.exited_kg, 0.)
        self.assertAlmostEqual(result.mass.retained_kg, .75, places=12)
        self.assertTrue(np.isnan(field[:, solid]).all())
        self.assertFalse(np.any(field[..., 4:]))
        self.assertAlmostEqual(field[0, 0, 2, 1], .25, places=5)
        self.assertEqual(field[1, 0, 2, 2], 0.)
        self.assertGreater(field[-1, 0, 2, 2], 0.)

    def test_one_cell_absorbing_outflow(self):
        grid = CartesianGrid((1, 1, 1), (1., 1., 1.))
        solid = np.zeros((1, 1, 1), dtype=bool)
        u = np.full((1, 1, 2), 10.)
        wind = FaceWind(u, np.zeros((1, 2, 1)), np.zeros((2, 1, 1)))
        sources = [((0, 0, 0), ReleaseHistory((0., .5), (2.,)), -10.)]
        result = run_particles(grid, [(3., wind, None)], solid, sources, duration_s=3.,
                               output_interval_s=.5, count=5000, seed=42)
        self.assertEqual(result.mass.retained_kg, 0.)
        self.assertAlmostEqual(result.mass.exited_kg, 1.)
        self.assertAlmostEqual(result.exited_cold_j, -10.)


if __name__ == "__main__":
    unittest.main()
