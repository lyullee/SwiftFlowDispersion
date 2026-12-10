"""Point interpolation follows the cell-center grid and respects missing data."""

import numpy as np

from swiftflow_dispersion import CartesianGrid
from swiftflow_dispersion.receptors import sample_point


def test_point_receptor_on_noncubic_grid():
    grid = CartesianGrid((2, 2, 2), (2., 1., .5))
    x, y, z = grid.centers_xyz_m
    affine = x[None, None, :] + 2 * y[None, :, None] - 3 * z[:, None, None]
    incomplete = affine.copy()
    incomplete[1, 1, 1] = np.nan
    field = np.stack((affine, incomplete))

    center = sample_point(field, grid, (2., 1., .5))
    np.testing.assert_allclose(center.concentration_volpct, [2.5, np.nan])
    np.testing.assert_allclose(center.valid_volume_fraction, [1., .875])

    # The missing upper corner has zero weight at this cell center.
    anchored = sample_point(field, grid, (1., .5, .25))
    np.testing.assert_array_equal(anchored.concentration_volpct, [1.25, 1.25])
    np.testing.assert_array_equal(sample_point(field, grid, (0., .5, .25)).concentration_volpct,
                                  anchored.concentration_volpct)
    outside = sample_point(field, grid, (-.01, .5, .25))
    assert np.isnan(outside.concentration_volpct).all()
    assert not outside.valid_volume_fraction.any()
