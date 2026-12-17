"""Conservation and wall handling for a volume-distributed vapor source."""

import unittest
from dataclasses import replace

import numpy as np

from swiftflow_dispersion import CartesianGrid
from swiftflow_dispersion.jet import check_clear_centerline, integrate_gas_jet, source_footprint
from swiftflow_dispersion.jet_wall import impact_sector_samples
from swiftflow_dispersion.moisture import CP_H2
from swiftflow_dispersion.plume import EnthalpyOnly, PlumeCoupling, run_plume
from swiftflow_dispersion.scenario import _combine_jet_sources, _jet_sources
from swiftflow_dispersion.source_geometry import box_source_weights
from swiftflow_dispersion.transport import ReleaseHistory
from swiftflow_dispersion.wind import FaceWind


class SourceGeometryTests(unittest.TestCase):
    def test_overlapping_enthalpy_sources_can_cross_wind_changes(self):
        cell = (0, 0, 0)
        thermal = EnthalpyOnly(100.)
        first = ReleaseHistory((0., 1., 2.), (.5, .25))
        second = ReleaseHistory((.5, 1.5, 2.5), (.25, .125))
        [combined] = _combine_jet_sources([(cell, first, thermal), (cell, second, thermal)])
        self.assertEqual(combined, (cell, ReleaseHistory((0., .5, 1., 1.5, 2., 2.5),
                                                         (.5, .75, .5, .375, .125)), thermal))
        self.assertEqual(combined[1].supplied_mass_kg, first.supplied_mass_kg + second.supplied_mass_kg)

    def test_separate_jet_footprints_preserve_mass_and_energy(self):
        grid = CartesianGrid((24, 24, 24), (.25, .25, .25))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        state = dict(hydrogen_kg_s=.3, exit_speed_m_s=10., inlet_temperature_k=55.,
                     ambient_temperature_k=285., ambient_pressure_pa=101325.,
                     ambient_velocity_xyz_m_s=(0., 0., 0.), path_limit_m=2., entrainment_coefficient=.075)
        history = ReleaseHistory((0., 1.), (.3,))
        wind = FaceWind(np.zeros((24, 24, 25)), np.zeros((24, 25, 24)), np.zeros((25, 24, 24)))
        results = []
        for lewis in (1., .5):
            handoff = integrate_gas_jet((1., 3., 3.), (1., 0., 0.), **state, thermal_lewis_number=lewis)
            sources, metadata = _jet_sources(grid, solid, [], handoff, history, 55., np.zeros(3),
                                             False, footprint_options={"audit": True, "radial_samples": 16,
                                                                      "angular_samples": 64},
                                             ambient_temperature_k=285.)
            deposited = metadata["deposited_footprint"]
            self.assertAlmostEqual(deposited["vapor_kg"]["total"], .3)
            self.assertAlmostEqual(deposited["cold_deficit_j"]["total"], .3 * CP_H2 * (285. - 55.))
            self.assertEqual(deposited["vapor_kg"]["first_layer_fraction"], 0.)
            if lewis != 1.:
                self.assertLess(handoff.thermal_radius_m, handoff.radius_m)
                self.assertLess(metadata["thermal_injected_cell_count"], metadata["injected_cell_count"])
            results.append(run_plume(grid, wind, solid, sources, diagnose=None,
                                     ambient_density_kg_m3=1.2, ambient_temperature_k=285.,
                                     coupling=PlumeCoupling(), duration_s=1., output_interval_s=1., max_step_s=.5))
        baseline, split = results
        np.testing.assert_allclose(split.emitted, baseline.emitted, rtol=1e-14)
        np.testing.assert_allclose(split.retained, split.emitted, rtol=1e-14)
        np.testing.assert_array_equal(split.means[..., 0], baseline.means[..., 0])
        self.assertGreater(float(split.means[..., 1].max()), float(baseline.means[..., 1].max()))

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

    def test_directional_impact_has_downwind_displacement_and_conservative_weights(self):
        grid = CartesianGrid((40, 40, 3), (.5, .5, .5))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        jet = integrate_gas_jet((10., 10., .5), (0., 0., -1.), .3, 25., 55., 285., 101325.,
                                (1., 0., 0.), 2., entrainment_coefficient=.075)
        crossflow = (1., 0., 0.)
        sectors = impact_sector_samples(jet, crossflow, 1.2, (20., 20.), [])
        offsets, weights, transit = sectors
        np.testing.assert_allclose(weights.sum(), 1.)
        self.assertGreater(float(weights @ offsets[:, 0]), 0.)
        self.assertGreater(float(weights @ transit), 0.)
        self.assertLessEqual(np.linalg.norm(offsets, axis=1).max(), 10.)
        self.assertIsNone(impact_sector_samples(jet, (0., 0., 0.), 1.2, (20., 20.), []))
        history = ReleaseHistory((0., 1.), (.3,))
        baseline, _ = _jet_sources(grid, solid, [], jet, history, 55., crossflow, False,
                                   ambient_temperature_k=285.)
        expanded, metadata = _jet_sources(grid, solid, [], jet, history, 55., crossflow, False,
                                          ambient_temperature_k=285., impact_sectors=sectors)
        self.assertGreater(metadata["injected_cell_count"], len(baseline))
        self.assertAlmostEqual(sum(rate.supplied_mass_kg for _, rate, _ in expanded), .3)
        self.assertTrue(all(cell[2] == 0 and temperature == 55. for cell, _, temperature in expanded))

    def test_impact_spreading_keeps_the_source_mass_and_cold_enthalpy(self):
        grid = CartesianGrid((20, 20, 3), (.5, .5, .5))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        box = (7., 4., 1., 2., 1.)
        handoff = integrate_gas_jet((5., 5., .5), (0., 0., -1.), .3, 25., 55., 285., 101325.,
                                    (1., 0., 0.), 2., entrainment_coefficient=.075,
                                    thermal_lewis_number=.7)
        self.assertTrue(handoff.ground_impact)
        history = ReleaseHistory((0., 1.), (.3,))
        baseline, metadata = _jet_sources(grid, solid, [box], handoff, history, 55., (1., 0., 0.), False,
                                          ambient_temperature_k=285.)
        expanded, result = _jet_sources(grid, solid, [box], handoff, history, 55., (1., 0., 0.), False,
                                         ambient_temperature_k=285., impact_ambient_density=1.2)
        self.assertGreater(result["injected_cell_count"], metadata["injected_cell_count"])
        self.assertLessEqual(result["ground_impact_spread_radius_m"], 7. - handoff.position_xyz_m[0])
        self.assertTrue(all(cell[2] == 0 for cell, *_ in expanded))
        wind = FaceWind(np.zeros((3, 20, 21)), np.zeros((3, 21, 20)), np.zeros((4, 20, 20)))
        emitted = [run_plume(grid, wind, solid, sources, diagnose=None,
                             ambient_density_kg_m3=1.2, ambient_temperature_k=285.,
                             coupling=PlumeCoupling(), duration_s=1., output_interval_s=1., max_step_s=.5).emitted
                   for sources in (baseline, expanded)]
        np.testing.assert_allclose(emitted[0], emitted[1], rtol=1e-14)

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

    def test_coupled_droplet_exchange_limits_mixing_and_uses_the_local_film(self):
        from swiftflow_dispersion.jet_droplets import coupled_droplet_exchange

        mixture_velocity = np.array([12., 0., 0.])
        air = np.array([2., 0., 0.])

        def intake(velocity):
            return 0.1 * np.linalg.norm(velocity - air)

        props = dict(saturation_k=20.4, pressure_pa=101325., initial_diameter_m=.001,
                     diameter_ratio_sq=.8, liquid_density=71., latent_heat=445000.,
                     hydrogen_rate=.3, vapor_fraction=.25, air_rate=.08, intake=intake)
        air_rate, shrink = coupled_droplet_exchange(
            150., mixture_velocity=mixture_velocity, ambient_velocity=air, **props,
        )
        self.assertGreater(air_rate, 0.)
        self.assertLess(air_rate, intake(mixture_velocity))
        self.assertLess(shrink, 0.)
        ambient_rate, ambient_shrink = coupled_droplet_exchange(
            150., mixture_velocity=air, ambient_velocity=air, **props,
        )
        self.assertEqual(ambient_rate, 0.)
        self.assertLess(shrink, ambient_shrink)
        _, saturated_shrink = coupled_droplet_exchange(
            props["saturation_k"], mixture_velocity=mixture_velocity, ambient_velocity=air, **props,
        )
        self.assertEqual(saturated_shrink, 0.)

    def test_coupled_jet_accounts_for_latent_power_with_a_liquid_inlet(self):
        properties = dict(start_xyz_m=(1., 1., .5), direction_xyz=(1., 0., 0.), hydrogen_kg_s=.25,
                          exit_speed_m_s=33.3, inlet_temperature_k=20.4, ambient_temperature_k=287.,
                          ambient_pressure_pa=101325., ambient_velocity_xyz_m_s=(2., .2, 0.),
                          path_limit_m=3., entrainment_coefficient=.075, initial_vapor_fraction=0.,
                          latent_heat_j_kg=445000., liquid_density_kg_m3=71.,
                          interfacial_drop_diameter_m=.001, weather_in_flight=[(20., (2., .2, 0.))])
        result = integrate_gas_jet(**properties, couple_droplet_entrainment=True, record_sections=True)
        fraction = np.array([s.vapor_mass_fraction for s in result.sections])
        air = np.array([s.entrained_air_kg_s for s in result.sections])
        self.assertTrue(np.all((fraction >= 0.) & (fraction <= 1.)))
        self.assertTrue(np.all(np.diff(fraction) >= -1e-8))
        self.assertTrue(np.all(np.diff(air) >= -1e-8))
        self.assertAlmostEqual(result.hydrogen_kg_s, properties["hydrogen_kg_s"])
        self.assertAlmostEqual(result.evaporation_power_w,
                               result.hydrogen_kg_s * result.vapor_mass_fraction * properties["latent_heat_j_kg"])
        self.assertAlmostEqual(result.vapor_mass_fraction, fraction[-1])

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
        fine = CartesianGrid((180, 100, 40), (.1, .1, .1))
        fluid = np.zeros(fine.cells[::-1], dtype=bool)
        section = replace(retained, radius_m=.6, position_xyz_m=(5., 5., 0.),
                          direction_xyz=(1., 0., 0.))
        moments = []
        for aspect, preserve_height in ((1., False), (4., False), (4., True)):
            footprint, dropped = source_footprint(fine, fluid, section, deposition="linear",
                                                  ground_aspect_ratio=aspect, ground_preserve_height=preserve_height)
            cells, amounts = zip(*footprint, strict=True)
            xyz = (np.asarray(cells) + .5) * fine.spacing_m
            np.testing.assert_allclose([sum(amounts), dropped], [1., 0.], atol=1e-15)
            center = np.average(xyz, weights=amounts, axis=0)
            lateral_variance = np.average((xyz[:, 1] - center[1])**2, weights=amounts)
            vertical_profile = np.bincount(np.asarray(cells)[:, 2], weights=amounts, minlength=fine.cells[2])
            moments.append((center, lateral_variance, vertical_profile))
        (center, variance, profile), (stretched, stretched_variance, _), (wider, wider_variance, wider_profile) = moments
        np.testing.assert_allclose(stretched[:2], center[:2], atol=1e-12)
        self.assertAlmostEqual(stretched[2], center[2] / 2., delta=.004)
        self.assertAlmostEqual(stretched_variance / variance, 4., delta=.06)
        np.testing.assert_allclose(wider, center, atol=1e-12)
        np.testing.assert_allclose(wider_profile, profile, atol=1e-12)
        self.assertAlmostEqual(wider_variance / variance, 4., delta=.06)
        baseline, _ = source_footprint(fine, fluid, section, deposition="linear")
        layered, clipped = source_footprint(fine, fluid, section, deposition="linear",
                                            ground_aspect_ratio=4., ground_preserve_height=True,
                                            ground_lateral_profile="wall_layer")
        layered_cells, layered_weights = zip(*layered, strict=True)
        np.testing.assert_allclose(clipped, 0.)
        np.testing.assert_allclose(np.bincount(np.asarray(layered_cells)[:, 2], weights=layered_weights,
                                              minlength=fine.cells[2]), profile, atol=1e-12)
        upper_baseline = {k: v for k, v in baseline if k[2] >= 8}
        upper_layered = {k: v for k, v in layered if k[2] >= 8}
        self.assertEqual(upper_baseline.keys(), upper_layered.keys())
        np.testing.assert_allclose(list(upper_baseline.values()), list(upper_layered.values()),
                                   atol=1e-15, rtol=0.)
        near_ground = lambda weights: sum(v * ((k[1] + .5) * .1 - 5.)**2 for k, v in weights if k[2] < 2)
        self.assertGreater(near_ground(layered), near_ground(baseline))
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
