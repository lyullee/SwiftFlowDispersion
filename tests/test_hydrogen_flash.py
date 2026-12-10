"""Check the independent equilibrium expansion options against saturation properties."""

import unittest

from swiftflow_dispersion.cryogenic import FlashState, PoolSettings, hydrogen_flash, partition_release
from swiftflow_dispersion.moisture import FUSION_J_KG, TRIPLE_K
from swiftflow_dispersion.transport import ReleaseHistory

try:
    from CoolProp.CoolProp import PropsSI
except ImportError:
    PropsSI = None


@unittest.skipUnless(PropsSI is not None, "CoolProp is required for the cryogenic extra")
class FlashTests(unittest.TestCase):
    def test_isentropic_flash_preserves_saturated_inlet_entropy(self):
        upstream, downstream = 326325., 101325.
        flash = hydrogen_flash(upstream, None, downstream, expansion="isentropic")
        s0 = PropsSI("Smass", "P", upstream, "Q", 0., "Hydrogen")
        sl = PropsSI("Smass", "P", downstream, "Q", 0., "Hydrogen")
        sv = PropsSI("Smass", "P", downstream, "Q", 1., "Hydrogen")
        self.assertAlmostEqual(flash.vapor_mass_fraction, (s0 - sl) / (sv - sl), places=10)
        self.assertEqual(flash.vapor_temperature_k, flash.saturation_temperature_k)

    def test_isenthalpic_is_default(self):
        args = (326325., 22., 101325.)
        self.assertEqual(hydrogen_flash(*args), hydrogen_flash(*args, expansion="isenthalpic"))
        with self.assertRaisesRegex(ValueError, "Unsupported hydrogen expansion"):
            hydrogen_flash(*args, expansion="unsupported")

    def test_specified_enthalpy_yields_equilibrium_vapor_fraction(self):
        upstream, downstream = 180000., 101325.
        enthalpy = PropsSI("Hmass", "P", downstream, "Q", .08, "Hydrogen")
        flash = hydrogen_flash(upstream, None, downstream, upstream_enthalpy_j_kg=enthalpy)
        self.assertAlmostEqual(flash.vapor_mass_fraction, .08, places=10)
        self.assertEqual(flash.vapor_temperature_k, flash.saturation_temperature_k)
        for temperature, method, invalid in (
            (22., "isenthalpic", enthalpy), (None, "isentropic", enthalpy), (None, "isenthalpic", float("nan")),
        ):
            with self.subTest(temperature=temperature, method=method, enthalpy=invalid):
                with self.assertRaisesRegex(ValueError, "Specified upstream enthalpy"):
                    hydrogen_flash(upstream, temperature, downstream, expansion=method,
                                   upstream_enthalpy_j_kg=invalid)


class PoolHeatTests(unittest.TestCase):
    def test_film_limits_heat_and_preserves_pool_inventory(self):
        feed = ReleaseHistory((0., 10.), (1.,))
        flash = FlashState(0., 20., 20., 450_000.)
        direct = PoolSettings(1., 1600., 280., 1.)
        film = PoolSettings(1., 1600., 280., 1., film_coefficient_w_m2_k=200.)
        base = partition_release(feed, flash, direct, 10., .1)
        capped = partition_release(feed, flash, film, 10., .1)
        first_step_heat = capped.pool_vapor.rates_kg_s[0] * flash.latent_heat_j_kg
        self.assertGreater(first_step_heat, 0.)
        self.assertLess(first_step_heat, 200. * (280. - 20.))
        self.assertLess(capped.pool_vapor.supplied_mass_kg, base.pool_vapor.supplied_mass_kg)
        self.assertAlmostEqual(capped.balance_error_kg, 0., places=11)

    def test_rain_energy_begins_at_liquid_arrival_and_is_limited_by_inventory(self):
        feed = ReleaseHistory((2., 3.), (.8,))
        flash = FlashState(0., 20., 20., 2 * FUSION_J_KG)
        pool = PoolSettings(1., 0., TRIPLE_K, 1., rainfall_mm_h=3600.)
        result = partition_release(feed, flash, pool, 5., .25)
        self.assertAlmostEqual(result.pool_vapor.supplied_mass_kg, .8)
        self.assertAlmostEqual(result.pool_heat_used_j, .8 * flash.latent_heat_j_kg)
        self.assertAlmostEqual(result.pool_rain_heat_used_j, result.pool_heat_used_j)
        self.assertAlmostEqual(result.balance_error_kg, 0.)
        self.assertEqual(result.pool_vapor.rates_kg_s[:8], (0.,) * 8)

    def test_zero_rain_does_not_change_conduction_budget(self):
        feed = ReleaseHistory((0., 2.), (1.,))
        flash = FlashState(.1, 21., 21., 450000.)
        dry = PoolSettings(.5, 1000., 275., 1.)
        rain = PoolSettings(.5, 1000., 275., 1., rainfall_mm_h=0., rain_temperature_k=280.)
        self.assertEqual(partition_release(feed, flash, dry, 2., .1),
                         partition_release(feed, flash, rain, 2., .1))


if __name__ == "__main__":
    unittest.main()
