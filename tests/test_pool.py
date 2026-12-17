"""Checks of the conservative variable-footprint pool source."""

from math import expm1, pi

import numpy as np

from swiftflow_dispersion.cryogenic import FlashState, PoolSettings, partition_release
from swiftflow_dispersion.pool import PoolSpreading
from swiftflow_dispersion.transport import ReleaseHistory


def test_spreading_pool_heat_flux_and_retreat():
    flash = FlashState(0., 20., 20., 445000.)
    feed = ReleaseHistory((0., 10.), (.05,))
    settings = dict(spreading=PoolSpreading(.005, max_step_s=.1), liquid_density_kg_m3=71.)
    weak = partition_release(feed, flash, PoolSettings(pi, 500., 285., 1.), 30., .1, **settings)
    strong = partition_release(feed, flash, PoolSettings(pi, 1700., 285., 1.), 30., .1, **settings)
    assert strong.pool_vapor.supplied_mass_kg > weak.pool_vapor.supplied_mass_kg
    for result in (weak, strong):
        movement = result.pool_evolution
        assert movement.radius_m[0] == 0.
        assert movement.radius_m[-1] < max(movement.radius_m) <= 1.
        assert min(movement.inventory_kg) >= 0.
        np.testing.assert_allclose(result.balance_error_kg, 0., atol=1e-13)
        np.testing.assert_allclose(result.pool_heat_used_j,
                                   result.pool_vapor.supplied_mass_kg * flash.latent_heat_j_kg)


def test_a_zero_heat_pool_keeps_collected_inventory_inside_containment():
    feed = ReleaseHistory((0., 1., 3.), (0., .30))
    flash = FlashState(.5, 20., 20., 445000.)
    pool = PoolSettings(.10, 0., 285., .75)
    result = partition_release(feed, flash, pool, 10., .1,
                               spreading=PoolSpreading(.005), liquid_density_kg_m3=71.)
    assert result.pool_vapor.supplied_mass_kg == 0.
    np.testing.assert_allclose(result.retained_liquid_kg, .225)
    np.testing.assert_allclose(result.pool_evolution.radius_m[-1], np.sqrt(.1 / pi))
    np.testing.assert_allclose(result.balance_error_kg, 0., atol=1e-13)


def test_isolated_finite_plate_matches_lumped_film_energy_and_mass_balance():
    flash = FlashState(0., 20., 20., 445000.)
    feed = ReleaseHistory((0., 10.), (1.,))
    capacity, coefficient, area = 4000., 500., 2.
    pool = PoolSettings(area, 1000., 285., 1., film_coefficient_w_m2_k=coefficient,
                        plate_areal_heat_capacity_j_m2_k=capacity)
    expected = area * capacity * 265. * -expm1(-coefficient * 10. / capacity)
    for dt in (.5, .1):
        result = partition_release(feed, flash, pool, 10., dt)
        np.testing.assert_allclose(result.pool_heat_used_j, expected, rtol=1e-13)
        np.testing.assert_allclose(result.pool_vapor.supplied_mass_kg * flash.latent_heat_j_kg, expected, rtol=1e-13)
        np.testing.assert_allclose(result.balance_error_kg, 0., atol=1e-13)
