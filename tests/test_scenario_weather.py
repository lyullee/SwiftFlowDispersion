"""Exercise time-resolved meteorology and sensible vapor through the scenario API."""

import json
import importlib.util
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.ndimage import map_coordinates

from swiftflow_dispersion.exchange import export_diagnostic, read_latest_field
from swiftflow_dispersion.jet import JetHandoff
from swiftflow_dispersion.receptors import first_order_response, sample_point
from swiftflow_dispersion.scenario import (
    _combine_jet_sources, _jet_wind_at, _mean_advection_periods, _time_dependent_jet_sources,
    _weather_periods, run_hydrogen_case,
)
from swiftflow_dispersion.transport import CartesianGrid, ReleaseHistory
from swiftflow_dispersion.wind import (
    FaceWind, divergence, inflow_field, obstacle_wind, rasterize_boxes, two_height_inflow_field,
)


def example_case():
    return dict(
        cells=[12, 10, 6], spacing_m=[.5, .5, .5], boxes=[],
        ambient=dict(temperature_k=290., pressure_pa=101325.),
        wind=dict(periods=[dict(end_s=.81, speed_m_s=2., from_deg=255.),
                           dict(end_s=2.2, speed_m_s=3., from_deg=165.)],
                  reference_height_m=1., roughness_m=.01, grid_x_bearing_deg=75.),
        source=dict(mode="prescribed_vapor", vapor_xyz_m=[2.2, 2.2, .6],
                    minimum_temperature_k=22., temperature_k_by_interval=[36., 290.],
                    times_s=[0., .68, 1.07], rates_kg_s=[.02, .03]),
        duration_s=2.2, output_interval_s=.5, max_step_s=.15,
        receptors=[dict(id="near", lower_xyz_m=[2., 2., .5], upper_xyz_m=[2.5, 2.5, 1.])],
    )


class ScenarioWeatherTests(unittest.TestCase):
    def test_latest_preview_preserves_the_full_field_and_supports_legacy_files(self):
        case = example_case()
        with TemporaryDirectory() as folder:
            field = Path(folder) / "field.npz"
            preview = Path(folder) / "preview.npz"
            run_hydrogen_case(case, field)
            run_hydrogen_case(dict(case, include_latest_frame=True), preview)
            with np.load(field) as full, np.load(preview) as fast:
                for key in full.files:
                    np.testing.assert_array_equal(full[key], fast[key])
                for key in ("h2_volpct_from_mean", "temperature_k"):
                    np.testing.assert_array_equal(fast[f"latest_{key}"], full[key][-1])
            slow, fast = read_latest_field(field), read_latest_field(preview)
            self.assertEqual(fast["grid_x_bearing_deg"], 75.)
            self.assertEqual(fast["h2_volpct_from_mean"].shape, tuple(reversed(case["cells"])))
            np.testing.assert_allclose(fast["time_bounds_s"], [2., 2.2])
            for key in slow:
                np.testing.assert_array_equal(fast[key], slow[key])
            with self.assertRaisesRegex(ValueError, "requires field output"):
                run_hydrogen_case(dict(case, output_mode="receptors", include_latest_frame=True),
                                  Path(folder) / "unsupported.npz")

    def test_mean_advection_weights_the_face_fluxes_and_keeps_mixing_clock(self):
        grid = CartesianGrid((2, 2, 2), (1., 1., .5))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        first = obstacle_wind(grid, solid, *inflow_field(grid, 2., 270., 1., .01, profile_only=True),
                              [], stratified=True)
        second = obstacle_wind(grid, solid, *inflow_field(grid, 4., 180., 1., .01, profile_only=True),
                               [], stratified=True)
        mixing = (np.array([.1]), np.array([.2]))
        periods = [(1., first, mixing[0]), (4., second, mixing[1])]
        mean = _mean_advection_periods(periods)
        self.assertIs(mean[0][1], mean[1][1])
        for (end, wind, unchanged), expected in zip(mean, periods, strict=True):
            self.assertEqual(end, expected[0])
            self.assertIs(unchanged, expected[2])
            for axis in "uvw":
                np.testing.assert_allclose(getattr(wind, axis), .25 * getattr(first, axis)
                                           + .75 * getattr(second, axis))
        np.testing.assert_allclose(divergence(mean[0][1], grid.spacing_m), 0., atol=1e-13)

    def test_latest_output_preserves_probe_history_and_exact_last_frame(self):
        case = example_case()
        case["ambient"]["relative_humidity"] = .6
        case["receptors"][0].update(point_diagnostic_xyz_m=[2.23, 2.24, .56], response_t90_s=.4)
        with TemporaryDirectory() as folder:
            field = Path(folder) / "field.npz"
            latest = Path(folder) / "latest.npz"
            latest_only = Path(folder) / "preview.npz"
            full = run_hydrogen_case(case, field)
            preview = run_hydrogen_case(dict(case, output_mode="latest"), latest)
            run_hydrogen_case(dict(case, output_mode="latest", receptors=[]), latest_only)
            expected = read_latest_field(field)
            for path in (latest, latest_only):
                actual = read_latest_field(path)
                for key in expected:
                    np.testing.assert_array_equal(actual[key], expected[key])
            with np.load(field) as archive, np.load(latest) as frame:
                np.testing.assert_array_equal(frame["receptor_time_bounds_s"], archive["time_bounds_s"])
                for key in archive.files:
                    if key.startswith("receptor_"):
                        np.testing.assert_array_equal(frame[key], archive[key])
                self.assertNotIn("vapor_kg_m3", frame)
            self.assertEqual(preview["balance_error_kg"], full["balance_error_kg"])
            self.assertIsNone(preview["peak_volume_above_4volpct_m3"])

    def test_compact_outputs_preserve_box_coverage_and_tracked_pool_vapor(self):
        case = example_case()
        case["source"] = dict(pressure_pa=400000., temperature_k=24.,
                              vapor_xyz_m=[2.2, 2.2, .6], times_s=[0., 1.07], rates_kg_s=[.03])
        case["pool"] = dict(area_m2=.5, capture_fraction=.5, effusivity=1000.,
                            ground_temperature_k=290., vapor_xyz_m=[2.25, 2.25, .1])
        case["plume_coupling"] = dict(ground_heat_w_m2_k=20., ground_temperature_k=290.)
        case["track_pool_vapor"] = True
        case["boxes"] = [(3., 2., 1., 1., 1.)]
        case["receptors"] = [
            dict(id="pool", lower_xyz_m=[1.7, 1.6, 0.], upper_xyz_m=[2.6, 2.65, .9],
                 point_diagnostic_xyz_m=[2.22, 2.22, .2], response_t90_s=.4),
            dict(id="solid", lower_xyz_m=[3., 2., 0.], upper_xyz_m=[4.5, 3., 1.]),
            dict(id="outside", lower_xyz_m=[-2., -2., 0.], upper_xyz_m=[-1., -1., .5]),
        ]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            full_path = root / "field.npz"
            full = run_hydrogen_case(case, full_path)
            self.assertGreater(full["pool_vapor_kg"], 0.)
            with np.load(full_path) as reference:
                self.assertGreater(np.nanmax(reference["receptor_point_pool_volpct"]), 0.)
                self.assertEqual(reference["receptor_valid_volume_fraction"][-1, 2], 0.)
                self.assertTrue(np.isnan(reference["receptor_volpct"][-1, 1:]).all())
                for mode in ("latest", "receptors"):
                    path = root / f"{mode}.npz"
                    actual = run_hydrogen_case(dict(case, output_mode=mode), path)
                    self.assertEqual(actual["pool_vapor_budget_kg"], full["pool_vapor_budget_kg"])
                    with np.load(path) as compact:
                        for key in reference.files:
                            if key.startswith("receptor_"):
                                np.testing.assert_array_equal(compact[key], reference[key])

    def test_reuse_speed_projection_keeps_obstacle_flow_and_two_height_fallback(self):
        grid = CartesianGrid((12, 10, 6), (.5, .5, .5))
        boxes = [(2., 1.5, 1., 1., 1.5)]
        solid = rasterize_boxes(grid, boxes)
        blocks = [dict(end_s=i + 1., speed_m_s=speed, from_deg=direction) for i, (speed, direction)
                  in enumerate(((0., 270.), (.4, 270.), (2., 270.), (2., 235.), (2., 270.)))]
        blocks[-1]["lower_observation"] = dict(height_m=.5, speed_m_s=.6, from_deg=255.)
        weather = dict(reference_height_m=1., roughness_m=.01, periods=blocks)
        for model in ("deficit", "weighted_deficit", "roll", "separated"):
            direct = _weather_periods(grid, solid, boxes, dict(weather, wake_model=model), 5., True)
            scaled = _weather_periods(grid, solid, boxes,
                                      dict(weather, wake_model=model, reuse_speed_projection=True), 5., True)
            for (_, reference, diffusion), (_, cached, reused_diffusion) in zip(direct, scaled, strict=True):
                for axis in "uvw":
                    np.testing.assert_allclose(getattr(cached, axis), getattr(reference, axis), atol=2e-9)
                np.testing.assert_array_equal(diffusion, reused_diffusion)
            np.testing.assert_array_equal(scaled[-1][1].u, direct[-1][1].u)

    def test_receptor_only_output_matches_the_full_field_observation_operator(self):
        case = example_case()
        case["ambient"]["relative_humidity"] = .8
        case["receptors"][0]["response_t90_s"] = .25
        point = [2.05, 2.05, .55]
        case["receptors"][0]["point_diagnostic_xyz_m"] = point
        case["receptors"].append(dict(id="edge", lower_xyz_m=[5.8, 3., .3], upper_xyz_m=[6.2, 3.8, .9]))
        with TemporaryDirectory() as folder:
            field = Path(folder) / "field.npz"
            receptors = Path(folder) / "receptors.npz"
            run_hydrogen_case(case, field)
            result = run_hydrogen_case(dict(case, output_mode="receptors"), receptors)
            self.assertIsNone(result["peak_volume_above_4volpct_m3"])
            with np.load(field) as full, np.load(receptors) as compact:
                self.assertNotIn("h2_volpct_from_mean", compact.files)
                for key in compact.files:
                    np.testing.assert_array_equal(compact[key], full[key], err_msg=key)
                grid = CartesianGrid(tuple(case["cells"]), tuple(case["spacing_m"]))
                for key, field_name in (("receptor_point_volpct", "h2_volpct_from_mean"),
                                        ("receptor_point_temperature_k", "temperature_k")):
                    expected = sample_point(full[field_name], grid, point).concentration_volpct
                    np.testing.assert_allclose(compact[key][:, 0], expected, atol=1e-12, rtol=0.)
                    self.assertTrue(np.isnan(compact[key][:, 1]).all())

    def test_jet_wind_interpolates_actual_nozzle_height(self):
        grid = CartesianGrid((2, 2, 2), (1., 1., .5))
        u = np.broadcast_to(np.array([1., 3.])[:, None, None], (2, 2, 3))
        wind = FaceWind(u, np.zeros((2, 3, 2)), np.zeros((3, 2, 2)))
        np.testing.assert_allclose(_jet_wind_at(wind, grid, (0, 0, 1), (.5, .5, .5)), [2., 0., 0.])
        np.testing.assert_allclose(_jet_wind_at(wind, grid, (0, 0, 1), None), [3., 0., 0.])

    def test_dynamic_handoff_transfers_relative_vertical_momentum_only_in_free_jet(self):
        grid = CartesianGrid((4, 4, 4), (.5, .5, .5))
        wind = FaceWind(np.zeros((4, 4, 5)), np.zeros((4, 5, 4)), np.full((5, 4, 4), .25))
        solid = np.zeros((4, 4, 4), dtype=bool)
        position = (.75, .75, .75)
        state = JetHandoff(
            position_xyz_m=position, direction_xyz=(.8, 0., -.6), speed_m_s=2.,
            radius_m=.15, entrained_air_kg_s=2., hydrogen_kg_s=1., temperature_k=100.,
            vapor_mass_fraction=1., air_enthalpy_deficit_w=0., evaporation_power_w=0.,
            path_m=.5, ground_impact=False, centerline_xyz_m=(position,),
        )
        for enabled, ground, expected in ((False, False, 0.), (True, False, -4.35), (True, True, 0.)):
            with self.subTest(enabled=enabled, ground=ground):
                handoff = replace(state, ground_attached=ground)
                sources, *_ = _time_dependent_jet_sources(
                    grid, solid, [], (1, 1, 1), [(1., wind, None)],
                    ReleaseHistory((0., 1.), (1.,)), 100., lambda *_: handoff, 1.,
                    use_momentum=True, transfer_vertical_momentum=enabled,
                )
                transferred = sum(history.supplied_mass_kg * vector[0]
                                  for _, history, _, vector in sources)
                np.testing.assert_allclose(transferred, [4.8, 0., expected])

    def test_local_wind_stencil_matches_full_centered_field_at_faces_and_edges(self):
        grid = CartesianGrid((4, 5, 1), (.5, 1., .25))
        rng = np.random.default_rng(7)
        wind = FaceWind(rng.normal(size=(1, 5, 5)), rng.normal(size=(1, 6, 4)), rng.normal(size=(2, 5, 4)))
        centered = wind.centered()
        for point in ((.6, 2.1, .1), (0., 0., 0.), (2., 5., .25), (-.2, 6., .05)):
            coords = (np.asarray(point) / grid.spacing_m - .5)[::-1, None]
            expected = [map_coordinates(centered[..., axis], coords, order=1, mode="nearest")[0]
                        for axis in range(3)]
            np.testing.assert_array_equal(_jet_wind_at(wind, grid, None, point), expected)

    @unittest.skipUnless(importlib.util.find_spec("CoolProp"), "Requires the cryogenic extra")
    def test_dynamic_jet_evaporation_accounts_for_mass_and_latent_heat(self):
        example = Path(__file__).resolve().parents[1] / "examples/synthetic_hydrogen.json"
        case = json.loads(example.read_text(encoding="utf-8"))
        case.update(duration_s=2., output_interval_s=.5)
        case["wind"]["periods"] = [dict(end_s=.5, speed_m_s=2., from_deg=270.),
                                   dict(end_s=2., speed_m_s=4., from_deg=250.)]
        case["source"].update(times_s=[.1, .8, 1.2, 1.7], rates_kg_s=[.12, 0., .10])
        case["source"]["jet"] = dict(direction_xyz=[1., 0., 0.], exit_speed_m_s=10.,
                                     path_limit_m=.5, entrainment_coefficient=.075,
                                     time_dependent_handoff=True, handoff_travel_time=True,
                                     evolving_flight_weather=True, evaporate_liquid=True)
        case["pool"]["capture_fraction"] = 0.
        with TemporaryDirectory() as folder:
            result = run_hydrogen_case(case, Path(folder) / "evaporating.npz")
        flash = result["flash"]
        nominal_vapor = result["release_supplied_kg"] * flash["vapor_mass_fraction"]
        vapor_added = result["direct_vapor_kg"] - nominal_vapor
        self.assertAlmostEqual(result["jet_in_flight_vapor_kg"], 0.)
        self.assertGreater(vapor_added, 0.)
        self.assertGreater(result["uncaptured_liquid_kg"], 0.)
        self.assertAlmostEqual(result["jet_handoff"]["arrived_evaporation_energy_j"],
                               vapor_added * flash["latent_heat_j_kg"], places=6)
        self.assertAlmostEqual(result["balance_error_kg"], 0.)
        self.assertAlmostEqual(result["cold_enthalpy_balance_error_j"], 0., places=5)

    @unittest.skipUnless(importlib.util.find_spec("CoolProp"), "Requires the cryogenic extra")
    def test_dynamic_jet_captures_only_liquid_that_reaches_the_ground_pool(self):
        example = Path(__file__).resolve().parents[1] / "examples/synthetic_hydrogen.json"
        case = json.loads(example.read_text(encoding="utf-8"))
        case.update(duration_s=2., output_interval_s=.5)
        case["source"].update(times_s=[0., 1.95, 2.], rates_kg_s=[.10, .10], vapor_xyz_m=[2., 2., .5])
        case["source"]["jet"] = dict(direction_xyz=[0., 0., -1.], exit_speed_m_s=5.,
                                     path_limit_m=2., time_dependent_handoff=True, handoff_travel_time=True,
                                     evolving_flight_weather=True, evaporate_liquid=True,
                                     integral_buoyancy=True, interfacial_drop_diameter_m=.001,
                                     entrainment_coefficient=.075)
        case["pool"].update(area_m2=1., capture_fraction=.5, vapor_xyz_m=[2., 2., .1])
        with TemporaryDirectory() as folder:
            result = run_hydrogen_case(case, Path(folder) / "pool.npz")
        self.assertGreater(result["pool_liquid_arrived_kg"], 0.)
        self.assertGreater(result["jet_in_flight_liquid_kg"], 0.)
        self.assertGreater(result["uncaptured_liquid_kg"], 0.)
        self.assertAlmostEqual(result["pool_liquid_arrived_kg"],
                               result["pool_vapor_kg"] + result["retained_liquid_kg"], places=12)
        self.assertAlmostEqual(result["balance_error_kg"], 0., places=10)

    def test_nozzle_vapor_uses_temperature_speed_and_direction_per_feed_interval(self):
        case = example_case()
        case["source"]["mode"] = "prescribed_jet_vapor"
        case["source"]["jet"] = dict(direction_xyz=[1., 0., 0.], path_limit_m=.05,
                                     direction_xyz_by_interval=[[1., 0., 0.], [0., 1., 0.]],
                                     entrainment_coefficient=0., time_dependent_handoff=True,
                                     handoff_travel_time=True,
                                     exit_speed_m_s_by_interval=[10., 20.],
                                     ambient_crossflow_xyz_m_s=[0., 0., 0.])
        with TemporaryDirectory() as folder:
            result = run_hydrogen_case(case, Path(folder) / "field.npz")
        states = result["jet_handoff"]["states"]
        first = states[0]
        second = states[-1]
        self.assertEqual(result["jet_crossflow_reference"], "nozzle_observation")
        self.assertAlmostEqual(first["speed_m_s"], 10.)
        self.assertAlmostEqual(first["temperature_k"], 36.)
        self.assertAlmostEqual(second["speed_m_s"], 20.)
        self.assertAlmostEqual(second["temperature_k"], 290.)
        self.assertEqual(first["inlet_direction_xyz"], (1., 0., 0.))
        self.assertEqual(second["inlet_direction_xyz"], (0., 1., 0.))
        np.testing.assert_allclose(first["position_xyz_m"], [2.25, 2.2, .6])
        np.testing.assert_allclose(second["position_xyz_m"], [2.2, 2.25, .6])
        self.assertAlmostEqual(result["release_supplied_kg"], .02 * .68 + .03 * (1.07 - .68))
        self.assertAlmostEqual(result["balance_error_kg"], 0.)

    def test_jet_probe_does_not_change_grid_transport_or_gas_balance(self):
        case = example_case()
        case["source"]["mode"] = "prescribed_jet_vapor"
        case["source"]["jet"] = dict(direction_xyz=[1., 0., 0.], path_limit_m=.4,
                                     entrainment_coefficient=0., time_dependent_handoff=True,
                                     handoff_travel_time=True, evolving_flight_weather=True,
                                     exit_speed_m_s=10., ambient_crossflow_xyz_m_s=[0., 0., 0.])
        with TemporaryDirectory() as folder:
            reference = Path(folder) / "reference.npz"
            probed = Path(folder) / "probed.npz"
            case["receptors"][0]["point_diagnostic_xyz_m"] = [2.35, 2.2, .6]
            before = run_hydrogen_case(case, reference)
            case["receptors"][0]["jet_probe_xyz_m"] = [2.35, 2.2, .6]
            after = run_hydrogen_case(case, probed)
            self.assertEqual(before["balance_error_kg"], after["balance_error_kg"])
            with np.load(reference) as old, np.load(probed) as new:
                for key in ("h2_volpct_from_mean", "receptor_volpct", "volume_above_4volpct_m3"):
                    np.testing.assert_array_equal(old[key], new[key])
                self.assertGreater(new["receptor_jet_time_fraction"][0, 0], .95)
                self.assertGreater(new["receptor_with_jet_volpct"][0, 0], 95.)
                np.testing.assert_array_equal(old["receptor_point_volpct"], new["receptor_point_volpct"])
                self.assertGreater(new["receptor_with_jet_point_volpct"][0, 0], 95.)

    @unittest.skipUnless(importlib.util.find_spec("CoolProp"), "Requires the cryogenic extra")
    def test_evaporating_jet_can_switch_from_warm_gas_to_nominal_flash(self):
        example = Path(__file__).resolve().parents[1] / "examples/synthetic_hydrogen.json"
        case = json.loads(example.read_text(encoding="utf-8"))
        case.update(duration_s=2., output_interval_s=.5)
        from CoolProp.CoolProp import PropsSI

        interval_enthalpy = PropsSI("Hmass", "P", 151325., "Q", .1, "Hydrogen")
        case["source"].update(
            times_s=[0., .5, 1., 1.5], rates_kg_s=[.05, .10, .10],
            flash_inlet_by_interval=[dict(pressure_pa=101325., temperature_k=130.), None,
                                     dict(pressure_pa=151325., enthalpy_j_kg=interval_enthalpy)])
        case["source"]["jet"] = dict(direction_xyz=[1., 0., 0.], exit_speed_m_s=10., path_limit_m=.1,
                                     entrainment_coefficient=0., time_dependent_handoff=True,
                                     handoff_travel_time=True, evaporate_liquid=True)
        case["pool"]["capture_fraction"] = 0.
        with TemporaryDirectory() as folder:
            result = run_hydrogen_case(case, Path(folder) / "transient-flash.npz")
        warm, cold, prescribed = result["jet_handoff"]["states"]
        self.assertAlmostEqual(warm["inlet_flash_vapor_temperature_k"], 130.)
        self.assertEqual(warm["vapor_mass_fraction"], 1.)
        self.assertNotIn("inlet_flash_vapor_mass_fraction", cold)
        self.assertAlmostEqual(cold["vapor_mass_fraction"], result["flash"]["vapor_mass_fraction"])
        liquid = PropsSI("Hmass", "P", 101325., "Q", 0., "Hydrogen")
        vapor = PropsSI("Hmass", "P", 101325., "Q", 1., "Hydrogen")
        expected_fraction = (interval_enthalpy - liquid) / (vapor - liquid)
        self.assertAlmostEqual(prescribed["inlet_flash_vapor_mass_fraction"], expected_fraction)
        self.assertAlmostEqual(result["direct_vapor_kg"],
                               .05 * .5 + .10 * .5 * (cold["vapor_mass_fraction"] + expected_fraction))
        self.assertAlmostEqual(result["balance_error_kg"], 0.)
        self.assertAlmostEqual(result["jet_handoff"]["arrived_evaporation_energy_j"], 0.)

    def test_overlapping_jet_arrivals_add_in_the_same_cell(self):
        sources = [
            ((1, 2, 0), ReleaseHistory((0., 1.5), (2.,)), 20.),
            ((1, 2, 0), ReleaseHistory((1., 2.), (3.,)), 20.),
            ((2, 2, 0), ReleaseHistory((1., 2.), (4.,)), 20.),
        ]
        combined = _combine_jet_sources(sources)
        self.assertEqual(len(combined), 2)
        self.assertEqual(combined[0][1], ReleaseHistory((0., 1., 1.5, 2.), (2., 5., 3.)))
        self.assertEqual(combined[1], sources[2])

    def test_overlapping_jet_arrivals_conserve_signed_impulse(self):
        cell = (1, 2, 0)
        sources = [
            (cell, ReleaseHistory((0., 1., 2.), (2., 1.)), 20., [[3., 2., 0.], [1., -2., 0.]]),
            (cell, ReleaseHistory((.5, 1.5), (3.,)), 20., [[-2., -1., 0.]]),
        ]
        [(_, gas, _, specific)] = _combine_jet_sources(sources)
        self.assertEqual(gas, ReleaseHistory((0., .5, 1., 1.5, 2.), (2., 5., 4., 1.)))
        np.testing.assert_allclose(specific * np.asarray(gas.rates_kg_s)[:, None],
                                   [[6., 4., 0.], [0., 1., 0.], [-5., -5., 0.], [1., -2., 0.]])

    @unittest.skipUnless(importlib.util.find_spec("numba"), "Requires the acceleration extra")
    def test_dynamic_handoff_uses_arrival_weather_and_keeps_vertical_slip_separate(self):
        case = example_case()
        case["source"]["mode"] = "prescribed_jet_vapor"
        case["source"]["jet"] = dict(direction_xyz=[1., 0., 0.], path_limit_m=.4,
                                     entrainment_coefficient=0., time_dependent_handoff=True,
                                     handoff_travel_time=True, exit_speed_m_s=10.,
                                     ambient_crossflow_xyz_m_s=[0., 0., 0.])
        case["plume_coupling"] = dict(buoyancy_model="transient", buoyancy_length_m=.75,
                                     momentum_decay_s=.5, momentum_speed_limit_m_s=.3)
        with TemporaryDirectory() as folder:
            numpy_field = Path(folder) / "numpy.npz"
            compiled_field = Path(folder) / "compiled.npz"
            reference = run_hydrogen_case(case, numpy_field)
            case["compile_flux"] = True
            compiled = run_hydrogen_case(case, compiled_field)
            with np.load(numpy_field) as old, np.load(compiled_field) as new:
                np.testing.assert_allclose(old["h2_volpct_from_mean"], new["h2_volpct_from_mean"],
                                           rtol=2e-6, atol=1e-8)
        row = next(state for state in reference["jet_handoff"]["states"]
                   if len(state["impulse_interval_edges_s"]) == 3)
        self.assertEqual(row["impulse_interval_edges_s"][1], .81)
        impulses = np.asarray(row["specific_excess_momentum_ns_kg"])
        np.testing.assert_array_equal(impulses[:, 2], 0.)
        self.assertFalse(np.allclose(impulses[0], impulses[1]))
        for result in (reference, compiled):
            np.testing.assert_allclose(result["momentum_balance_error_ns"], 0., atol=1e-12)
            self.assertAlmostEqual(result["balance_error_kg"], 0.)

    @unittest.skipUnless(importlib.util.find_spec("CoolProp"), "Requires the cryogenic extra")
    def test_weather_handoff_splits_feed_without_changing_emitted_mass(self):
        example = Path(__file__).resolve().parents[1] / "examples/synthetic_hydrogen.json"
        case = json.loads(example.read_text(encoding="utf-8"))
        case.update(duration_s=2., output_interval_s=.5)
        case["wind"]["periods"] = [dict(end_s=.5, speed_m_s=2., from_deg=270.),
                                   dict(end_s=2., speed_m_s=4., from_deg=250.)]
        case["source"].update(times_s=[.1, .8, 1.2, 1.7], rates_kg_s=[.12, 0., .10])
        case["source"]["jet"] = dict(direction_xyz=[1., 0., 0.], exit_speed_m_s=5.,
                                     path_limit_m=.5, entrainment_coefficient=.075,
                                     handoff_slip_ratio=1.)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            reference = run_hydrogen_case(case, root / "fixed.npz")
            case["source"]["jet"]["time_dependent_handoff"] = True
            dynamic = run_hydrogen_case(case, root / "dynamic.npz")
            case["source"]["jet"]["handoff_travel_time"] = True
            case["source"]["times_s"][-1] = 2.
            delayed = run_hydrogen_case(case, root / "delayed.npz")
            case["source"]["jet"].update(evolving_flight_weather=True, departure_interval_s=.2)
            evolving = run_hydrogen_case(case, root / "evolving.npz")
        self.assertEqual(dynamic["jet_crossflow_reference"], "each_weather_period")
        self.assertEqual([(row["feed_start_s"], row["feed_end_s"]) for row in dynamic["jet_handoff"]["states"]],
                         [(.1, .5), (.5, .8), (1.2, 1.7)])
        self.assertEqual(reference["direct_vapor_kg"], dynamic["direct_vapor_kg"])
        self.assertAlmostEqual(dynamic["balance_error_kg"], 0.)
        self.assertGreater(delayed["jet_in_flight_vapor_kg"], 0.)
        self.assertAlmostEqual(delayed["direct_vapor_kg"] + delayed["jet_in_flight_vapor_kg"],
                               delayed["release_supplied_kg"] * delayed["flash"]["vapor_mass_fraction"])
        self.assertAlmostEqual(delayed["balance_error_kg"], 0.)
        self.assertAlmostEqual(evolving["direct_vapor_kg"] + evolving["jet_in_flight_vapor_kg"],
                               delayed["direct_vapor_kg"] + delayed["jet_in_flight_vapor_kg"])
        self.assertAlmostEqual(evolving["balance_error_kg"], 0.)
        starts = [(row["feed_start_s"], row["feed_end_s"]) for row in evolving["jet_handoff"]["states"]]
        self.assertTrue(all(end - start <= .2 + 1e-12 for start, end in starts))

    def test_lower_wind_turn_preserves_speed_and_measured_levels(self):
        grid = CartesianGrid((4, 3, 11), (1., 1., 1.))
        args = grid, (5., 2., 240.), (10., 3., 270.), .01
        standard, _ = two_height_inflow_field(*args, profile_only=True)
        turning, _ = two_height_inflow_field(*args, profile_only=True, lower_turn=True)
        np.testing.assert_allclose(np.linalg.norm(turning, axis=1), np.linalg.norm(standard, axis=1))
        np.testing.assert_array_equal(turning[5:], standard[5:])
        low_bearing = np.degrees(np.arctan2(-turning[0, 0], -turning[0, 1])) % 360.
        self.assertAlmostEqual(low_bearing, 210.)

    def test_measured_wind_residual_adds_only_horizontal_diffusion(self):
        grid = CartesianGrid((4, 3, 3), (1., 1., 1.))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        wind = dict(speed_m_s=2., from_deg=270., reference_height_m=2., roughness_m=.01)
        _, faces, diffusion = _weather_periods(grid, solid, [], wind, 1., True)[0]
        recorded = dict(wind, horizontal_residual_diffusivity_at_reference_m2_s=[.2, .1])
        _, same_faces, enhanced = _weather_periods(grid, solid, [], recorded, 1., True)[0]
        for axis in "uvw":
            np.testing.assert_array_equal(getattr(faces, axis), getattr(same_faces, axis))
        np.testing.assert_array_equal(diffusion[2], enhanced[2])
        np.testing.assert_allclose((enhanced[0] - diffusion[0])[:, 0, 0], [.05, .15, .25])
        np.testing.assert_allclose((enhanced[1] - diffusion[1])[:, 0, 0], [.025, .075, .125])

    def test_vertical_scalar_schmidt_changes_only_vertical_diffusion(self):
        grid = CartesianGrid((4, 3, 3), (1., 1., 1.))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        wind = dict(speed_m_s=2., from_deg=270., reference_height_m=2., roughness_m=.01)
        _, faces, diffusion = _weather_periods(grid, solid, [], wind, 1., True)[0]
        _, same_faces, enhanced = _weather_periods(grid, solid, [], dict(wind, vertical_scalar_schmidt=.7),
                                                   1., True)[0]
        for axis in "uvw":
            np.testing.assert_array_equal(getattr(faces, axis), getattr(same_faces, axis))
        for before, after in zip(diffusion[:2], enhanced[:2], strict=True):
            np.testing.assert_array_equal(before, after)
        np.testing.assert_allclose(enhanced[2], diffusion[2] / .7)

    def test_two_height_weather_anchors_vectors_and_changes_between_periods(self):
        grid = CartesianGrid((2, 2, 6), (1., 1., 2.))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        low = dict(height_m=5., speed_m_s=2., from_deg=255.)
        weather = dict(reference_height_m=9., roughness_m=.03, grid_x_bearing_deg=75.,
                       periods=[
                           dict(end_s=1., speed_m_s=3., from_deg=165., lower_observation=low),
                           dict(end_s=2., speed_m_s=3., from_deg=165.,
                                lower_observation=dict(low, from_deg=345.)),
                       ])
        (_, first, base_mixing), (_, second, _) = _weather_periods(grid, solid, [], weather, 2., True)
        # The grid rotates 'from' through +15 deg. 270/180 deg give flow toward +x/+y.
        np.testing.assert_allclose(first.centered()[[2, 4], 0, 0], [[2., 0., 0.], [0., 3., 0.]])
        np.testing.assert_allclose(second.centered()[[2, 4], 0, 0], [[0., -2., 0.], [0., 3., 0.]])
        np.testing.assert_allclose(divergence(first, grid.spacing_m), 0., atol=1e-13)
        np.testing.assert_allclose(divergence(second, grid.spacing_m), 0., atol=1e-13)
        weather["horizontal_diffusivity_at_reference_m2_s"] = [.8, .4]
        (_, _, measured_mixing), _ = _weather_periods(grid, solid, [], weather, 2., True)
        np.testing.assert_allclose(measured_mixing[0][:, 0, 0], .8 * grid.centers_xyz_m[2] / 5.)
        np.testing.assert_allclose(measured_mixing[1][:, 0, 0], .4 * grid.centers_xyz_m[2] / 5.)
        np.testing.assert_array_equal(measured_mixing[2], base_mixing[2])
        low["height_m"] = 9.
        with self.assertRaisesRegex(ValueError, "ascending positive heights"):
            _weather_periods(grid, solid, [], weather, 2., True)

    def test_open_layer_faces_match_projected_faces_for_all_wake_options(self):
        grid = CartesianGrid((3, 2, 5), (.5, .75, .25))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        inputs = grid, (.3, 1.5, 235.), (.9, 3., 320.), .03
        ambient, direction = two_height_inflow_field(*inputs)
        profile, _ = two_height_inflow_field(*inputs, profile_only=True)
        for model in ("deficit", "weighted_deficit", "roll", "separated"):
            with self.subTest(model=model):
                projected = obstacle_wind(grid, solid, ambient, direction, [], wake_model=model)
                compact = obstacle_wind(grid, solid, profile, direction, [], wake_model=model, stratified=True)
                for component in "uvw":
                    np.testing.assert_array_equal(getattr(compact, component), getattr(projected, component))

    def test_projection_only_wind_basis_matches_individual_obstacle_solves(self):
        grid = CartesianGrid((8, 7, 5), (.5, .5, .5))
        boxes = [(1.5, 1., .5, 1.5, 1.)]
        solid = rasterize_boxes(grid, boxes)
        blocks = [dict(end_s=1., speed_m_s=2., from_deg=225.), dict(end_s=2., speed_m_s=4., from_deg=46.)]
        weather = dict(periods=blocks, reference_height_m=1., roughness_m=.03, wake_model="projection_only")
        periods = _weather_periods(grid, solid, boxes, weather, 2., False)
        for block, (_, field, _) in zip(blocks, periods, strict=True):
            ambient, direction = inflow_field(grid, block["speed_m_s"], block["from_deg"], 1., .03)
            projected = obstacle_wind(grid, solid, ambient, direction, boxes, wake_model="projection_only")
            for component in "uvw":
                np.testing.assert_allclose(getattr(field, component), getattr(projected, component), atol=3e-9)
            np.testing.assert_allclose(divergence(field, grid.spacing_m)[~solid], 0., atol=1e-8)

    def test_optional_receptor_response_preserves_raw_trace(self):
        case = example_case()
        first = case["receptors"][0]
        case["receptors"].append(dict(first, id="raw-only"))
        first["response_t90_s"] = 2.
        with TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "response.npz"
            summary = run_hydrogen_case(case, output)
            export_diagnostic(output, root / "exchange", case=case, summary=summary)
            with np.load(output) as archive:
                raw = archive["receptor_volpct"]
                np.testing.assert_array_equal(raw[:, 0], raw[:, 1])
                response = archive["receptor_response_volpct"]
                expected = first_order_response(raw[:, 0], archive["time_bounds_s"], 2.)
                np.testing.assert_array_equal(response[:, 0], expected)
                self.assertTrue(np.isnan(response[:, 1]).all())
            diagnostic = json.loads((root / "exchange/diagnostics.json").read_text(encoding="utf-8"))
            self.assertEqual(diagnostic["receptors"][0]["response"]["volpct"], expected.tolist())
            self.assertNotIn("response", diagnostic["receptors"][1])

    @unittest.skipUnless(importlib.util.find_spec("CoolProp"), "Requires the cryogenic extra")
    def test_stationary_flash_case_matches_one_wind_period(self):
        example = Path(__file__).resolve().parents[1] / "examples/synthetic_hydrogen.json"
        case = json.loads(example.read_text(encoding="utf-8"))
        case.update(duration_s=1., output_interval_s=.5)
        case["source"].update(times_s=[0., .7], rates_kg_s=[.12])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            static = root / "static.npz"
            run_hydrogen_case(case, static)
            weather = case["wind"]
            weather["periods"] = [dict(end_s=1., speed_m_s=weather.pop("speed_m_s"),
                                       from_deg=weather.pop("from_deg"))]
            dynamic = root / "dynamic.npz"
            run_hydrogen_case(case, dynamic)
            with np.load(static) as first, np.load(dynamic) as second:
                self.assertEqual(first.files, second.files)
                for key in first.files:
                    np.testing.assert_array_equal(first[key], second[key])

    def test_rotated_dynamic_weather_matches_grid_aligned_input(self):
        case = example_case()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "rotated.npz"
            summary = run_hydrogen_case(case, output)
            manifest = export_diagnostic(output, root / "exchange", case=case, summary=summary)
            self.assertEqual(manifest["coordinate_frame"], "local_rotated_cartesian")
            self.assertEqual(manifest["grid_x_bearing_deg"], 75.)
            self.assertEqual(summary["wind_period_count"], 2)
            self.assertAlmostEqual(summary["release_supplied_kg"], .02 * .68 + .03 * (1.07 - .68))
            self.assertLess(abs(summary["balance_error_kg"]), 1e-12)
            self.assertIsNone(summary["flash"])

            case["wind"].pop("grid_x_bearing_deg")
            for period in case["wind"]["periods"]:
                period["from_deg"] += 15.
            aligned = root / "aligned.npz"
            run_hydrogen_case(case, aligned)
            with np.load(output) as first, np.load(aligned) as second:
                for key in second.files:
                    np.testing.assert_array_equal(first[key], second[key])
            diagnostic = json.loads((root / "exchange/diagnostics.json").read_text(encoding="utf-8"))
            self.assertEqual(diagnostic["receptors"][0]["id"], "near")

    def test_requires_weather_coverage_and_one_temperature_per_interval(self):
        case = example_case()
        with TemporaryDirectory() as folder:
            output = Path(folder) / "invalid.npz"
            case["wind"]["periods"][-1]["end_s"] = 2.1
            with self.assertRaisesRegex(ValueError, "Weather end times"):
                run_hydrogen_case(case, output)
            case["wind"]["periods"][-1]["end_s"] = 2.2
            case["source"]["temperature_k_by_interval"].pop()
            with self.assertRaisesRegex(ValueError, "Prescribed vapor temperatures"):
                run_hydrogen_case(case, output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
