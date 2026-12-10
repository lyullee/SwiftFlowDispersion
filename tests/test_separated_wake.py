"""Check separated obstacle wakes on the shared conservative face grid."""

import unittest

import numpy as np

from swiftflow_dispersion import CartesianGrid
from swiftflow_dispersion.wind import (
    _box_wake_coordinates, divergence, inflow_field, obstacle_wind, rasterize_boxes,
)


class SeparatedWakeTests(unittest.TestCase):
    def test_return_flow_and_impermeable_faces(self):
        grid = CartesianGrid((30, 18, 18), (1., 1., .75))
        boxes = [(8., 4., 2., 10., 3.)]
        solid = rasterize_boxes(grid, boxes)
        ambient, direction = inflow_field(grid, 4., 270., 10., .02)
        wind = obstacle_wind(grid, solid, ambient, direction, boxes, wake_model="separated")
        baseline = obstacle_wind(grid, solid, ambient, direction, boxes, wake_model="weighted_deficit")
        centered = wind.centered()
        self.assertLess(centered[1:3, 7:11, 11:15, 0].min(), -.05)
        self.assertGreater((centered - baseline.centered())[5:8, 7:11, 11:15, 0].mean(), 0.)
        self.assertLess(np.abs(divergence(wind, grid.spacing_m)[~solid]).max(), 1e-7)
        np.testing.assert_array_equal(wind.u[..., [0, -1]], baseline.u[..., [0, -1]])
        np.testing.assert_array_equal(wind.v[:, [0, -1]], baseline.v[:, [0, -1]])
        self.assertTrue(np.all(wind.u[..., 1:-1][solid[..., :-1] | solid[..., 1:]] == 0.))
        self.assertTrue(np.all(wind.v[:, 1:-1][solid[:, :-1] | solid[:, 1:]] == 0.))
        self.assertTrue(np.all(wind.w[1:-1][solid[:-1] | solid[1:]] == 0.))
        self.assertTrue(np.all(wind.w[[0, -1]] == 0.))

    def test_open_and_calm_wind_remain_unchanged(self):
        grid = CartesianGrid((12, 10, 8), (1., 1., 1.))
        for speed, boxes in ((3., []), (0., [(4., 3., 2., 1., 3.)])):
            with self.subTest(speed=speed):
                solid = rasterize_boxes(grid, boxes)
                ambient, direction = inflow_field(grid, speed, 225., 6., .02)
                actual = obstacle_wind(grid, solid, ambient, direction, boxes, wake_model="separated")
                expected = obstacle_wind(grid, solid, ambient, direction, boxes)
                np.testing.assert_array_equal(actual.centered(), expected.centered())

    def test_oblique_multiple_obstacles_are_invariant_to_swapping_horizontal_axes(self):
        grid = CartesianGrid((30, 22, 18), (1., .8, .75))
        swapped_grid = CartesianGrid((22, 30, 18), (.8, 1., .75))
        boxes = [(8., 4., 2., 4., 3.), (12., 7., 4., 2., 4.)]
        swapped_boxes = [(y, x, width, length, h) for x, y, length, width, h in boxes]
        solid = rasterize_boxes(grid, boxes)
        swapped_solid = rasterize_boxes(swapped_grid, swapped_boxes)
        ambient, direction = inflow_field(grid, 4., 250., 10., .02)
        swapped_ambient, swapped_direction = inflow_field(swapped_grid, 4., 200., 10., .02)
        wind = obstacle_wind(grid, solid, ambient, direction, boxes, wake_model="separated")
        swapped = obstacle_wind(swapped_grid, swapped_solid, swapped_ambient, swapped_direction,
                                swapped_boxes, wake_model="separated")
        np.testing.assert_array_equal(solid.swapaxes(1, 2), swapped_solid)
        np.testing.assert_allclose(wind.u.swapaxes(1, 2), swapped.v, rtol=0, atol=1e-8)
        np.testing.assert_allclose(wind.v.swapaxes(1, 2), swapped.u, rtol=0, atol=1e-8)
        np.testing.assert_allclose(wind.w.swapaxes(1, 2), swapped.w, rtol=0, atol=1e-8)
        self.assertLess(np.abs(divergence(wind, grid.spacing_m)[~solid]).max(), 1e-7)

    def test_oblique_origin_follows_the_downstream_side_intersected_by_each_ray(self):
        grid = CartesianGrid((16, 16, 8), (1., 1., 1.))
        _, direction = inflow_field(grid, 4., 225., 10., .02)
        box = (0., 0., 4., 2., 2.5)
        x = np.array([2.8])
        y = np.array([1.95, 2.05])
        local, _, _ = _box_wake_coordinates(x, y, direction, box, local_exit=True)
        projected_corner, _, _ = _box_wake_coordinates(x, y, direction, box, local_exit=False)
        np.testing.assert_allclose(local.ravel(), (y - 2.) / direction[1], atol=1e-14, rtol=0)
        self.assertLess(projected_corner.ravel()[1], 0.)


if __name__ == "__main__":
    unittest.main()
