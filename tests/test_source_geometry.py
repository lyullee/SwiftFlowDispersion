"""Conservation and wall handling for a volume-distributed vapor source."""

import unittest
from dataclasses import replace

import numpy as np

from swiftflow_dispersion import CartesianGrid
from swiftflow_dispersion.jet import check_clear_centerline, integrate_gas_jet, source_footprint
from swiftflow_dispersion.source_geometry import box_source_weights


class SourceGeometryTests(unittest.TestCase):
    def test_jet_handoff_uses_slip_and_respects_ground_and_path_limit(self):
        props = dict(hydrogen_kg_s=.4, exit_speed_m_s=25., inlet_temperature_k=25.,
                     ambient_temperature_k=280., ambient_pressure_pa=101325.,
                     ambient_velocity_xyz_m_s=(1., .5, 0.), entrainment_coefficient=.075)
        result = integrate_gas_jet((1., 1., .5), (1., 0., 0.), path_limit_m=100.,
                                   handoff_slip_ratio=1., **props)
        absolute_velocity = result.speed_m_s * np.asarray(result.direction_xyz)
        ambient_velocity = np.asarray(props["ambient_velocity_xyz_m_s"])
        self.assertEqual(result.handoff_reason, "crossflow")
        self.assertAlmostEqual(np.linalg.norm(absolute_velocity - ambient_velocity),
                               np.linalg.norm(ambient_velocity), places=7)
        fixed = integrate_gas_jet((1., 1., .5), (1., 0., 0.), path_limit_m=.5, **props)
        self.assertEqual(fixed.handoff_reason, "path_limit")
        self.assertAlmostEqual(fixed.path_m, .5)
        ground = integrate_gas_jet((1., 1., .5), (0., 0., -1.), path_limit_m=100.,
                                   handoff_slip_ratio=1., **props)
        self.assertEqual(ground.handoff_reason, "ground_impact")
        self.assertEqual(ground.position_xyz_m[2], 0.)
        props["entrainment_coefficient"] = 0.
        flight = integrate_gas_jet((1., 1., .5), (1., 0., 0.), path_limit_m=5.,
                                   compute_travel_time=True, **props)
        self.assertAlmostEqual(flight.travel_time_s, .2, places=9)

    def test_linear_handoff_deposition_preserves_an_interior_centroid(self):
        grid = CartesianGrid((5, 5, 5), (1., 1., 1.))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        handoff = integrate_gas_jet((1., 1.2, 1.4), (1., 0., 0.), .03, 15., 80., 285., 101325.,
                                    (0., 0., 0.), .2, entrainment_coefficient=0.)
        point = replace(handoff, radius_m=0.)
        weights, clipped = source_footprint(grid, solid, point, deposition="linear")
        centroid = sum(fraction * (np.asarray(cell) + .5) for cell, fraction in weights)
        np.testing.assert_allclose(centroid, point.position_xyz_m, atol=1e-15)
        self.assertEqual(clipped, 0.)
        # Losing a neighboring fluid cell must not remove or bury emitted gas.
        solid[1, 1, 0] = True
        weights, clipped = source_footprint(grid, solid, point, deposition="linear")
        self.assertAlmostEqual(sum(fraction for _, fraction in weights), 1.)
        self.assertFalse(any(solid[cell[::-1]] for cell, _ in weights))
        self.assertEqual(clipped, 0.)

    def test_parabolic_handoff_profile_concentrates_flux_with_same_total(self):
        grid = CartesianGrid((16, 16, 16), (.25, .25, .25))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        handoff = integrate_gas_jet((1., 2., 2.), (1., 0., 0.), .03, 15., 80., 285., 101325.,
                                    (0., 0., 0.), .5, entrainment_coefficient=0.)
        handoff = replace(handoff, radius_m=1.)
        second_moments = []
        for profile in ("uniform", "parabolic"):
            weights, clipped = source_footprint(grid, solid, handoff, flux_profile=profile)
            self.assertAlmostEqual(sum(fraction for _, fraction in weights), 1.)
            self.assertEqual(clipped, 0.)
            second_moments.append(sum(fraction * np.sum(((np.asarray(cell[1:]) + .5) * .25 - 2.)**2)
                                      for cell, fraction in weights))
        self.assertLess(second_moments[1], .8 * second_moments[0])

    def test_carried_liquid_changes_handoff_without_creating_gas(self):
        parameters = dict(hydrogen_kg_s=.36, exit_speed_m_s=25., inlet_temperature_k=20.,
                          ambient_temperature_k=280., ambient_pressure_pa=101325.,
                          ambient_velocity_xyz_m_s=(1., .5, 0.), entrainment_coefficient=.075,
                          path_limit_m=100., handoff_slip_ratio=1.)
        gas = integrate_gas_jet((1., 1., .5), (1., 0., 0.), **parameters)
        carried = integrate_gas_jet((1., 1., .5), (1., 0., 0.), carried_liquid_kg_s=.44,
                                    liquid_density_kg_m3=71., **parameters)
        self.assertGreater(carried.path_m, gas.path_m)
        self.assertEqual(carried.hydrogen_kg_s, gas.hydrogen_kg_s)
        self.assertEqual(carried.vapor_mass_fraction, gas.vapor_mass_fraction)
        self.assertEqual(carried.carried_liquid_kg_s, .44)
        self.assertEqual(carried.evaporation_power_w, 0.)

    def test_jet_can_handoff_at_an_in_flight_weather_change(self):
        kwargs = dict(hydrogen_kg_s=.4, exit_speed_m_s=25., inlet_temperature_k=25.,
                      ambient_temperature_k=280., ambient_pressure_pa=101325.,
                      ambient_velocity_xyz_m_s=(0., 0., 0.), entrainment_coefficient=0.,
                      path_limit_m=10., handoff_slip_ratio=1.)
        result = integrate_gas_jet((1., 1., .5), (1., 0., 0.), departure_s=.05,
                                   weather_in_flight=[(.1, (0., 0., 0.)), (1., (25., 0., 0.))], **kwargs)
        self.assertEqual(result.handoff_reason, "crossflow")
        self.assertAlmostEqual(result.travel_time_s, .05)
        self.assertAlmostEqual(result.path_m, 1.25)
        self.assertAlmostEqual(result.position_xyz_m[0], 2.25)
        kwargs["ambient_velocity_xyz_m_s"] = (25., 0., 0.)
        at_nozzle = integrate_gas_jet((1., 1., .5), (1., 0., 0.), **kwargs)
        self.assertEqual(at_nozzle.handoff_reason, "crossflow")
        self.assertEqual(at_nozzle.path_m, 0.)

    def test_jet_droplet_rate_respects_available_heat_and_size_order(self):
        properties = dict(hydrogen_kg_s=.4, exit_speed_m_s=10., inlet_temperature_k=20.,
                          ambient_temperature_k=280., ambient_pressure_pa=101325.,
                          ambient_velocity_xyz_m_s=(1., 0., 0.), path_limit_m=1.,
                          entrainment_coefficient=.075, initial_vapor_fraction=.2,
                          latent_heat_j_kg=448_000., liquid_density_kg_m3=71.,
                          weather_in_flight=[(5., (1., 0., 0.))])
        start = ((1., 1., .5), (1., 0., 0.))
        equilibrium = integrate_gas_jet(*start, **properties)
        fine = integrate_gas_jet(*start, **properties, interfacial_drop_diameter_m=.0001)
        coarse = integrate_gas_jet(*start, **properties, interfacial_drop_diameter_m=.001)
        self.assertGreater(coarse.vapor_mass_fraction, properties["initial_vapor_fraction"])
        self.assertGreater(fine.vapor_mass_fraction, coarse.vapor_mass_fraction)
        self.assertGreater(equilibrium.vapor_mass_fraction, fine.vapor_mass_fraction)
        for result in (fine, coarse):
            self.assertAlmostEqual(result.evaporation_power_w,
                                   (.4 * (result.vapor_mass_fraction - .2)) * 448_000., places=8)
            self.assertGreaterEqual(result.temperature_k, properties["inlet_temperature_k"])
        properties["initial_vapor_fraction"] = 0.
        liquid = integrate_gas_jet(*start, **properties, interfacial_drop_diameter_m=.001)
        self.assertGreater(liquid.vapor_mass_fraction, 0.)
        self.assertTrue(np.isfinite(liquid.temperature_k))

    def test_jet_buoyancy_and_ground_attachment(self):
        properties = dict(hydrogen_kg_s=.1, exit_speed_m_s=10., inlet_temperature_k=20.,
                          ambient_temperature_k=280., ambient_pressure_pa=101325.,
                          ambient_velocity_xyz_m_s=(0., 0., 0.), path_limit_m=10.,
                          entrainment_coefficient=.075, carried_liquid_kg_s=.9, liquid_density_kg_m3=71.,
                          integral_buoyancy=True, weather_in_flight=[(5., (0., 0., 0.))])
        start = ((1., 4., .5), (1., 0., 0.))
        hit = integrate_gas_jet(*start, **properties)
        retained = integrate_gas_jet(*start, **properties, retain_ground_jet=True)
        finite = integrate_gas_jet(*start, **properties, retain_ground_jet=True, finite_ground_contact=True)
        self.assertTrue(hit.ground_impact)
        self.assertTrue(retained.ground_attached)
        self.assertEqual(retained.handoff_reason, "path_limit")
        self.assertEqual(retained.position_xyz_m[2], 0.)
        self.assertGreater(retained.position_xyz_m[0], hit.position_xyz_m[0])
        self.assertGreater(finite.ground_contact_xyz_m[2], 0.)
        self.assertLess(finite.ground_contact_xyz_m[0], retained.ground_contact_xyz_m[0])
        self.assertTrue(finite.ground_attached)
        with self.assertRaisesRegex(ValueError, "intersects a building"):
            check_clear_centerline(retained, [(hit.position_xyz_m[0] + .1, 3.8, 1., .4, 1.)])
        grid = CartesianGrid((30, 16, 8), (.5, .5, .5))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        weights, clipped = source_footprint(grid, solid, retained)
        self.assertEqual(clipped, 0.)
        self.assertAlmostEqual(sum(fraction for _, fraction in weights), 1.)
        properties.update(inlet_temperature_k=200., carried_liquid_kg_s=0.,
                          path_limit_m=1., entrainment_coefficient=0.)
        buoyant = integrate_gas_jet(*start, **properties)
        self.assertGreater(buoyant.position_xyz_m[2], .5)

    def test_attached_jet_ground_heat_enters_latent_and_sensible_budget(self):
        properties = dict(hydrogen_kg_s=.4, exit_speed_m_s=10., inlet_temperature_k=20.,
                          ambient_temperature_k=280., ambient_pressure_pa=101325.,
                          ambient_velocity_xyz_m_s=(0., 0., 0.), path_limit_m=10.,
                          entrainment_coefficient=.075, initial_vapor_fraction=.2,
                          latent_heat_j_kg=448_000., liquid_density_kg_m3=71.,
                          interfacial_drop_diameter_m=.005, integral_buoyancy=True,
                          retain_ground_jet=True, weather_in_flight=[(10., (0., 0., 0.))])
        start = ((1., 4., .05), (1., 0., 0.))
        cold = integrate_gas_jet(*start, **properties)
        heated = integrate_gas_jet(*start, **properties, ground_heat_w_m2_k=20.)
        heated_drag = integrate_gas_jet(*start, **properties, ground_heat_w_m2_k=20.,
                                       ground_drag_roughness_m=.03)
        self.assertTrue(heated.ground_attached)
        self.assertGreater(heated.ground_heat_power_w, 0.)
        self.assertGreater(heated.vapor_mass_fraction, cold.vapor_mass_fraction)
        self.assertAlmostEqual(heated.evaporation_power_w,
                               .4 * (heated.vapor_mass_fraction - .2) * 448_000., places=7)
        self.assertTrue(heated_drag.ground_attached)
        self.assertGreater(heated_drag.ground_drag_force_n, 0.)
        self.assertGreater(heated_drag.ground_heat_power_w, 0.)
        self.assertLess(heated_drag.speed_m_s, heated.speed_m_s)
        self.assertEqual(heated_drag.hydrogen_kg_s, heated.hydrogen_kg_s)

    def test_spatial_jet_wind_responds_to_far_anchor_along_its_flight(self):
        properties = dict(hydrogen_kg_s=.3, exit_speed_m_s=15., inlet_temperature_k=200.,
                          ambient_temperature_k=285., ambient_pressure_pa=101325.,
                          ambient_velocity_xyz_m_s=(0., -2., 0.), path_limit_m=3.,
                          entrainment_coefficient=.075, weather_in_flight=[(10., (0., 2., 0.))])
        start = ((1., 4., 1.), (1., 0., 0.))
        far = integrate_gas_jet(*start, **properties)
        near = integrate_gas_jet(*start, **properties, crossflow_blend_xy_m=[[10., 4.], [20., 4.]])
        blended = integrate_gas_jet(*start, **properties, crossflow_blend_xy_m=[[1., 4.], [2., 4.]])
        self.assertLess(near.position_xyz_m[1], 4.)
        self.assertGreater(far.position_xyz_m[1], 4.)
        self.assertLess(near.position_xyz_m[1], blended.position_xyz_m[1])
        self.assertLess(blended.position_xyz_m[1], far.position_xyz_m[1])

    def test_nested_mesh_restriction_conserves_source_weights(self):
        lower, upper = (.3, .7, 0.), (2.1, 1.8, .65)
        coarse = CartesianGrid((3, 3, 2), (1., 1., .75))
        fine = CartesianGrid((6, 6, 4), (.5, .5, .375))

        def weights_on(grid):
            solid = np.zeros(grid.cells[::-1], dtype=bool)
            weights = np.zeros_like(solid, dtype=float)
            for xyz, fraction in box_source_weights(grid, solid, lower, upper):
                weights[xyz[::-1]] = fraction
            return weights

        coarser = weights_on(coarse)
        finer = weights_on(fine)
        np.testing.assert_allclose(coarser, finer.reshape(2, 2, 3, 2, 3, 2).sum(axis=(1, 3, 5)),
                                   atol=1e-15, rtol=0)
        self.assertAlmostEqual(finer.sum(), 1.)

    def test_rejects_box_that_partly_overlaps_solid_or_exterior(self):
        grid = CartesianGrid((2, 2, 2), (1., 1., 1.))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        solid[0, 0, 1] = True
        with self.assertRaisesRegex(ValueError, "solid"):
            box_source_weights(grid, solid, (.9, .1, .1), (1.1, .5, .5))
        with self.assertRaisesRegex(ValueError, "inside"):
            box_source_weights(grid, solid, (-.1, .1, .1), (.2, .5, .5))


if __name__ == "__main__":
    unittest.main()
