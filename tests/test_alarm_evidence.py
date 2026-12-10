import numpy as np

from swiftflow_dispersion.alarm_evidence import (
    thermal_alarm_disagreement,
    thermal_column_estimate,
    thermal_pair_estimate,
    thermal_receptor_estimate,
)


def test_thermal_disagreement_requires_a_persistent_grid_exceedance_and_valid_evidence():
    # First record disagrees. The remainder have excess cooling, a pre-handoff
    # jet, a subthreshold prior, a missing reading, or a subthreshold current.
    flags = thermal_alarm_disagreement(
        [8., 8., 8., 8., 8., 3.], [8., 8., 8., 3., 8., 8.],
        6., [2., 3., 2., 2., np.nan, 2.], [0., 0., .2, 0., 0., 0.],
    )
    np.testing.assert_array_equal(flags, [True, False, False, False, False, False])


def test_thermal_receptor_estimate_lowers_only_supported_grid_concentrations():
    corrected = thermal_receptor_estimate(
        [8., 3., 8., 8., 8., 8., 8., np.nan],
        [8., 8., 8., 3., 8., 8., 8., 8.],
        [8., 8., 8., 8., 0., 8., 8., 8.],
        [2., 6., 2., 2., 2., np.nan, 9., 2.],
        [0., 0., .2, 0., 0., 0., 0., 0.],
    )
    np.testing.assert_array_equal(corrected, [2., 3., 8., 8., 8., 8., 8., np.nan])


def test_thermal_pair_transfers_concentration_only_with_valid_lateral_evidence():
    left = np.array([8., 5., 8., 8., 80., 8., 0.])
    right = np.array([2., 5., 2., 2., 60., 2., 0.])
    adjusted_left, adjusted_right = thermal_pair_estimate(
        left, right, ([0., 3., 0., 0., 0., 4., 0.], [2., 6., np.nan, 2., 0., 3., 2.]),
        (8., 12.), [0., 0., 0., .5, 0., 0., 0.], 0.,
    )
    np.testing.assert_allclose(adjusted_left, [2., 60/14, 8., 8., 40., 8., 0.])
    np.testing.assert_allclose(adjusted_left + adjusted_right, left + right)


def test_direction_only_pair_changes_order_without_using_cooling_magnitude():
    left, right = thermal_pair_estimate(
        [8., 8., 1., 8.], [2., 2., 9., 2.], [0., 2.], ([8., 1., 8., 8.], 12.),
        0., [0., 0., 0., .5], direction_only=True,
    )
    np.testing.assert_array_equal(left, [5., 8., 1., 8.])
    np.testing.assert_array_equal(right, [5., 2., 9., 2.])


def test_thermal_column_keeps_the_sum_and_removes_a_shared_cooling_offset():
    current = np.array([[8., 5., 2., 7.], [8., 5., 2., 7.]])
    lower = np.array([[3., 5., 7., 30.], [13., 15., 17., 40.]])
    jet = [0., 0., 0., .2]
    adjusted = thermal_column_estimate(current, (lower, lower + 2.), jet)
    np.testing.assert_allclose(adjusted, [[0., 5., 10., 7.], [0., 5., 10., 7.]])
    np.testing.assert_allclose(adjusted.sum(axis=1), current.sum(axis=1))


def test_thermal_column_leaves_unresolved_or_out_of_range_estimates_as_supplied():
    current = np.array([[8., 5., 2.], [8., 5., 2.], [70., 10., 40.]])
    lower = [[3., 3., 3.], [3., np.nan, 7.], [5., 5., 6.]]
    np.testing.assert_array_equal(thermal_column_estimate(current, (lower, lower), 0.), current)
