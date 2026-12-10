"""Check coupled-transport clocks across off-grid weather changes."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from swiftflow_dispersion import CartesianGrid, ReleaseHistory, run_face_wind_history
from swiftflow_dispersion.plume import PlumeCoupling, run_plume
from swiftflow_dispersion.transport import face_transport_operator
from swiftflow_dispersion.wind import FaceWind, inflow_field, obstacle_wind, rasterize_boxes


class PlumeWindHistoryTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("numba"), "Requires the fast extra")
    def test_background_substeps_preserve_courant_limit_and_boundary_ledger(self):
        grid = CartesianGrid((5, 1, 1), (1., 1., 1.))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        wind = FaceWind(np.ones((1, 1, 6)), np.zeros((1, 2, 5)), np.zeros((2, 1, 5)))
        step, rate = face_transport_operator(grid, wind, solid, None, compile_flux=True, parallel_flux=True)
        mass = np.zeros(solid.shape)
        mass[0, 0, 1] = 2.
        mass[0, 0, 4] = 3.
        updated, exited = step(mass, 2., substeps=2)
        np.testing.assert_array_equal(updated.ravel(), [0., 0., 0., 2., 0.])
        self.assertEqual(exited, 3.)
        self.assertEqual(rate, 1.)

    def test_weather_periods_rebuild_operator_without_changing_transport(self):
        grid = CartesianGrid((8, 7, 4), (1., .8, .75))
        boxes = [(3., 2., 1., 1., 1.5)]
        solid = rasterize_boxes(grid, boxes)
        periods = []
        for end, speed, bearing in ((.83, .5, 270), (1.65, 1.7, 225), (3.7, .8, 45)):
            ambient, direction = inflow_field(grid, speed, bearing, 3., .03)
            wind = obstacle_wind(grid, solid, ambient, direction, boxes)
            periods.append((end, wind, (.05, .1, .08)))
        cell = (2, 3, 0)
        source = ReleaseHistory((0., .87, 2.1), (.5, .25))
        settings = dict(duration_s=3.7, output_interval_s=.6, max_step_s=.17)
        reference = run_face_wind_history(grid, periods, solid, source_cell_xyz=cell,
                                          release_history=source, **settings)
        with patch("swiftflow_dispersion.plume.face_transport_operator",
                   wraps=face_transport_operator) as build_operator:
            plume = run_plume(grid, None, solid, [(cell, source, 290.)], diagnose=None,
                              ambient_density_kg_m3=1.2, ambient_temperature_k=290.,
                              coupling=PlumeCoupling(), wind_periods=periods, **settings)
        self.assertEqual(build_operator.call_count, len(periods))
        np.testing.assert_array_equal(plume.time_bounds_s, reference.time_bounds_s)
        np.testing.assert_allclose(plume.means[..., 0], reference.concentration_kg_m3,
                                   atol=1e-8, rtol=1e-7)
        self.assertAlmostEqual(plume.retained[0], reference.retained_kg, places=12)
        self.assertAlmostEqual(plume.exited[0], reference.exited_kg, places=12)

    @unittest.skipUnless(importlib.util.find_spec("numba"), "Requires the fast extra")
    def test_implicit_diffusion_matches_a_closed_column_on_each_grid_axis(self):
        expected = np.linalg.solve(np.array([[5., -4., 0.], [-4., 9., -4.], [0., -4., 5.]]), [1., 0., 0.])
        for component, label in enumerate("xyz"):
            cells = tuple(4 if i == component else 1 for i in range(3))
            grid = CartesianGrid(cells, (.5, .5, .5))
            solid = np.zeros(grid.cells[::-1], dtype=bool)
            solid.ravel()[-1] = True
            nz, ny, nx = solid.shape
            wind = FaceWind(np.zeros((nz, ny, nx+1)), np.zeros((nz, ny+1, nx)), np.zeros((nz+1, ny, nx)))
            mass = np.array([1., 0., 0., 0.]).reshape(solid.shape)
            mixing = tuple(float(i == component) for i in range(3))
            for advection in ("upwind", "muscl"):
                with self.subTest(axis=label, advection=advection):
                    step, rate = face_transport_operator(grid, wind, solid, mixing, compile_flux=True,
                                                         parallel_flux=True, implicit_diffusion_axes=label,
                                                         advection=advection)
                    updated, exited = step(mass, 1.)
                    self.assertEqual(rate, 0.)
                    self.assertEqual(exited, 0.)
                    self.assertEqual(updated.ravel()[-1], 0.)
                    np.testing.assert_allclose(updated.ravel()[:3], expected, rtol=1e-13)


if __name__ == "__main__":
    unittest.main()
