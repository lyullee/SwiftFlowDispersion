from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import json
import unittest

import numpy as np

from swiftflow_dispersion.cryogenic import FlashState
from swiftflow_dispersion.scenario import _track_handoff_spray, run_hydrogen_case
from swiftflow_dispersion.spray import delayed_release, droplet_vapor_cells, trace_droplet
from swiftflow_dispersion.transport import CartesianGrid, ReleaseHistory
from swiftflow_dispersion.wind import FaceWind


class SprayTests(unittest.TestCase):
    def test_audit_keeps_skipped_floor_and_liquid_only_handoffs_out_of_airborne_sources(self):
        grid = CartesianGrid((10, 10, 10), (.1, .1, .1))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        packet = dict(vapor_mass_fraction=0., hydrogen_kg_s=.1, feed_start_s=0., feed_end_s=1.,
                      travel_time_s=0., position_xyz_m=(.4, .4, 0.), ground_attached=False,
                      temperature_k=20., speed_m_s=0., direction_xyz=(1., 0., 0.))
        airborne = dict(packet, position_xyz_m=(.4, .4, .5), audit_only=True)
        still = FaceWind(np.zeros((10, 10, 11)), np.zeros((10, 11, 10)), np.zeros((11, 10, 10)))
        sources, records, _, _ = _track_handoff_spray(
            grid, solid, [(2., still, None)], {"states": [packet, airborne]},
            FlashState(0., 20., 20., 448000.), .001, 71., 280., 101325., 2.,
            air_temperature="ambient", latent_feedback=False, audit=True)
        self.assertEqual(sources, [])
        self.assertEqual(records[0]["ground_intercept_kg"], .1)
        self.assertEqual(records[1]["unresolved_liquid_kg"], .1)

    def test_ground_liquid_is_separate_from_evaporation_and_wall_interception(self):
        grid = CartesianGrid((10, 10, 10), (.1, .1, .1))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        inputs = dict(diameter_m=.008, liquid_density=71., saturation_k=20., air_k=285.,
                      pressure_pa=101325., latent_heat=448000.)
        args = ((.5, .5, .6), (0., 0., -5.), (0., 0., 0.))
        flight = trace_droplet(grid, solid, *args, **inputs)
        self.assertGreater(flight.ground_fraction, 0.)
        self.assertGreater(flight.ground_time_s, 0.)
        self.assertEqual(flight.ground_xy_m, (.5, .5))
        self.assertAlmostEqual(flight.ground_fraction + sum(x[1] for x in flight.vapor_cells), 1.)
        solid[3] = True
        self.assertEqual(trace_droplet(grid, solid, *args, **inputs).ground_fraction, 0.)

    @unittest.skipUnless(importlib.util.find_spec("CoolProp"), "Requires the cryogenic extra")
    def test_downward_spray_supplies_a_spreading_pool(self):
        example = Path(__file__).resolve().parents[1] / "examples/synthetic_hydrogen.json"
        case = json.loads(example.read_text(encoding="utf-8"))
        case.update(duration_s=2., output_interval_s=.5)
        case["source"].update(times_s=[0., .7], rates_kg_s=[.12], vapor_xyz_m=[3., 6., .30])
        case["source"]["jet"] = dict(
            direction_xyz=[0., 0., -1.], exit_speed_m_s=10., path_limit_m=.08,
            entrainment_coefficient=.075, time_dependent_handoff=True, handoff_travel_time=True,
            evolving_flight_weather=True, evaporate_liquid=True, interfacial_drop_diameter_m=.008,
            post_handoff_spray=True, post_handoff_spray_collect_ground=True,
        )
        case["pool"].update(vapor_xyz_m=[3., 6., 0.], area_m2=1., capture_fraction=1.,
                            spreading=dict(minimum_depth_m=.005))
        with TemporaryDirectory() as folder:
            result = run_hydrogen_case(case, Path(folder) / "field.npz")
        self.assertGreater(result["pool_liquid_arrived_kg"], 0.)
        self.assertGreater(result["post_handoff_spray"]["vapor_kg"], 0.)
        self.assertGreater(max(result["pool_spreading"]["radius_m"]), 0.)
        self.assertAlmostEqual(result["pool_liquid_arrived_kg"],
                               result["pool_vapor_kg"] + result["retained_liquid_kg"])
        self.assertAlmostEqual(result["balance_error_kg"], 0.)

    def test_interception_halts_evaporation_and_small_drop_vaporizes(self):
        grid = CartesianGrid((40, 8, 12), (.2, .2, .1))
        empty = np.zeros(grid.cells[::-1], dtype=bool)
        properties = dict(liquid_density=70., saturation_k=20., air_k=275.,
                          pressure_pa=101325., latent_heat=448000.)
        args = (grid, empty, (.2, .6, .5), (15., 0., 0.), (1., 0., 0.))
        fine = droplet_vapor_cells(*args, diameter_m=.0001, **properties)
        coarse = droplet_vapor_cells(*args, diameter_m=.01, **properties)
        self.assertAlmostEqual(sum(row[1] for row in fine), 1.)
        self.assertGreater(sum(row[1] for row in coarse), 0.)
        self.assertLess(sum(row[1] for row in coarse), .2)
        self.assertGreater(max(row[0][0] for row in coarse), max(row[0][0] for row in fine))
        wall = empty.copy()
        wall[:, :, 3] = True
        intercepted = droplet_vapor_cells(grid, wall, *args[2:], diameter_m=.01, **properties)
        self.assertTrue(all(row[0][0] < 3 for row in intercepted))
        self.assertLess(sum(row[1] for row in intercepted), sum(row[1] for row in coarse))

    def test_linear_spray_deposition_preserves_clock_and_respects_solids(self):
        grid = CartesianGrid((6, 6, 6), (.1, .1, .1))
        properties = dict(diameter_m=.0001, liquid_density=71., saturation_k=20.,
                          air_k=285., pressure_pa=101325., latent_heat=448000.)
        for mode, axis, cells in (("vertical_linear", 2, {3, 4}), ("x_linear", 0, {2, 3})):
            with self.subTest(mode=mode):
                solid = np.zeros(grid.cells[::-1], dtype=bool)
                args = ((.27, .25, .37), (0., 0., 0.), (0., 0., 0.))
                base = trace_droplet(grid, solid, *args, **properties)
                spread = trace_droplet(grid, solid, *args, vapor_deposition=mode, **properties)
                self.assertEqual({r[0][axis] for r in spread.vapor_cells}, cells)
                self.assertEqual(base.ground_fraction, spread.ground_fraction)
                self.assertAlmostEqual(sum(r[1] for r in base.vapor_cells), sum(r[1] for r in spread.vapor_cells))
                self.assertEqual({r[2] for r in base.vapor_cells}, {r[2] for r in spread.vapor_cells})
                np.moveaxis(solid, 2 - axis, 0)[max(cells)] = True
                blocked = trace_droplet(grid, solid, *args, vapor_deposition=mode, **properties)
                self.assertEqual(blocked, base)

    def test_entraining_carrier_warms_droplet_and_preserves_phase_budget(self):
        grid = CartesianGrid((100, 10, 10), (.1, .1, .1))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        args = ((.5, .5, .6), (3., 0., -1.), (0., 0., 0.))
        parameters = dict(diameter_m=.004, liquid_density=71., saturation_k=20.,
                          pressure_pa=101325., latent_heat=448000.)
        cold = trace_droplet(grid, solid, *args, air_k=100., **parameters)
        mixed = trace_droplet(grid, solid, *args, air_k=100., air_mixing=(285., .2, .075), **parameters)
        warmer = trace_droplet(grid, solid, *args, air_k=285., **parameters)
        self.assertLess(cold.ground_fraction, 1.)
        self.assertGreater(cold.ground_fraction, mixed.ground_fraction)
        self.assertLess(warmer.ground_fraction, mixed.ground_fraction)
        for flight in (cold, mixed, warmer):
            self.assertAlmostEqual(flight.ground_fraction + sum(row[1] for row in flight.vapor_cells), 1.)

    def test_carrier_probe_constant_temperature_reproduces_fixed_flight(self):
        grid = CartesianGrid((100, 10, 10), (.1, .1, .1))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        args = ((.5, .5, .6), (3., 0., -1.), (0., 0., 0.))
        options = dict(diameter_m=.004, liquid_density=71., saturation_k=20.,
                       air_k=100., pressure_pa=101325., latent_heat=448000.)
        fixed = trace_droplet(grid, solid, *args, **options)
        sampled = trace_droplet(grid, solid, *args, air_probe=lambda time, point: 100.,
                                air_probe_minimum_k=100., **options)
        self.assertEqual(fixed, sampled)
        with self.assertRaisesRegex(ValueError, "declared lower bound"):
            trace_droplet(grid, solid, *args, air_probe=lambda time, point: 90.,
                          air_probe_minimum_k=100., **options)

    def test_delayed_release_preserves_feed_intervals_and_clips_end(self):
        feed = ReleaseHistory((0., 1., 2.), (2., 3.))
        result = delayed_release(feed, feed.rates_kg_s, .4, 1.6)
        np.testing.assert_allclose(result.edges_s, [.4, 1.4, 1.6])
        self.assertAlmostEqual(result.supplied_mass_kg, 2.6)
        self.assertIsNone(delayed_release(feed, feed.rates_kg_s, 2., 1.6))

    @unittest.skipUnless(importlib.util.find_spec("CoolProp"), "Requires the cryogenic extra")
    def test_spray_conserves_hydrogen_in_the_scenario(self):
        example = Path(__file__).resolve().parents[1] / "examples/synthetic_hydrogen.json"
        case = json.loads(example.read_text(encoding="utf-8"))
        case.update(duration_s=1., output_interval_s=.5)
        case["source"].update(times_s=[0., .7], rates_kg_s=[.12])
        case["source"]["jet"] = dict(direction_xyz=[1., 0., 0.], exit_speed_m_s=10.,
                                     path_limit_m=.05, entrainment_coefficient=.075)
        case["pool"]["capture_fraction"] = 0.
        with TemporaryDirectory() as folder:
            root = Path(folder)
            base = run_hydrogen_case(case, root / "base.npz")
            case["source"]["jet"]["spray_diameter_m"] = .0001
            spray = run_hydrogen_case(case, root / "spray.npz")
        self.assertEqual(base["release_supplied_kg"], spray["release_supplied_kg"])
        self.assertGreater(spray["spray"]["vapor_kg"], 0.)
        self.assertAlmostEqual(base["uncaptured_liquid_kg"],
                               spray["uncaptured_liquid_kg"] + spray["spray"]["vapor_kg"])
        self.assertAlmostEqual(spray["balance_error_kg"], 0.)

    @unittest.skipUnless(importlib.util.find_spec("CoolProp"), "Requires the cryogenic extra")
    def test_dynamic_spray_continues_residual_liquid_without_changing_jet(self):
        example = Path(__file__).resolve().parents[1] / "examples/synthetic_hydrogen.json"
        case = json.loads(example.read_text(encoding="utf-8"))
        case.update(duration_s=1., output_interval_s=.5)
        case["source"].update(times_s=[0., .7], rates_kg_s=[.12])
        case["source"]["jet"] = dict(
            direction_xyz=[1., 0., 0.], exit_speed_m_s=10., path_limit_m=.05,
            entrainment_coefficient=.075, time_dependent_handoff=True, handoff_travel_time=True,
            evolving_flight_weather=True, evaporate_liquid=True, interfacial_drop_diameter_m=.0005,
        )
        case["pool"]["capture_fraction"] = 0.
        with TemporaryDirectory() as folder:
            root = Path(folder)
            base = run_hydrogen_case(case, root / "base.npz")
            case["source"]["jet"]["post_handoff_spray"] = True
            spray = run_hydrogen_case(case, root / "spray.npz")
            case["source"]["jet"]["post_handoff_spray_air_temperature"] = "handoff"
            cold = run_hydrogen_case(case, root / "cold.npz")
            case["source"]["jet"]["post_handoff_spray_latent_feedback"] = True
            latent = run_hydrogen_case(case, root / "latent.npz")
            case["source"]["jet"]["post_handoff_spray_audit"] = True
            audited = run_hydrogen_case(case, root / "audited.npz")
            with np.load(root / "cold.npz") as reference, np.load(root / "latent.npz") as cooled:
                np.testing.assert_allclose(reference["vapor_kg_m3"], cooled["vapor_kg_m3"])
                self.assertLess(np.nanmin(cooled["temperature_k"]), np.nanmin(reference["temperature_k"]))
            with np.load(root / "latent.npz") as reference, np.load(root / "audited.npz") as audit:
                for field in ("vapor_kg_m3", "temperature_k"):
                    np.testing.assert_array_equal(audit[field], reference[field])
        added = spray["post_handoff_spray"]["vapor_kg"]
        self.assertGreater(added, 0.)
        self.assertEqual(base["jet_handoff"], spray["jet_handoff"])
        self.assertAlmostEqual(base["direct_vapor_kg"], spray["direct_vapor_kg"])
        self.assertAlmostEqual(base["uncaptured_liquid_kg"], spray["uncaptured_liquid_kg"] + added)
        self.assertAlmostEqual(spray["balance_error_kg"], 0.)
        self.assertEqual(cold["post_handoff_spray"]["air_temperature"], "handoff")
        self.assertLess(cold["post_handoff_spray"]["vapor_kg"], added)
        self.assertAlmostEqual(cold["balance_error_kg"], 0.)
        self.assertEqual(cold["post_handoff_spray"]["intervals"], latent["post_handoff_spray"]["intervals"])
        self.assertAlmostEqual(latent["post_handoff_spray"]["latent_cooling_j"],
                               cold["post_handoff_spray"]["vapor_kg"] * base["flash"]["latent_heat_j_kg"])
        self.assertAlmostEqual(latent["cold_enthalpy_balance_error_j"], 0., places=6)
        partition = audited["post_handoff_spray"]["mass_partition_kg"]
        self.assertGreater(partition["liquid_kg"], 0.)
        self.assertAlmostEqual(partition["vapor_kg"], latent["post_handoff_spray"]["vapor_kg"])
        self.assertAlmostEqual(partition["liquid_kg"], partition["vapor_kg"]
                               + partition["air_vapor_after_window_kg"] + partition["ground_intercept_kg"]
                               + partition["unresolved_liquid_kg"])


    @unittest.skipUnless(importlib.util.find_spec("CoolProp"), "Requires the cryogenic extra")
    def test_spectrum_handoff_accounts_for_airborne_vapor_and_ground_liquid(self):
        example = Path(__file__).resolve().parents[1] / "examples/synthetic_hydrogen.json"
        case = json.loads(example.read_text(encoding="utf-8"))
        case.update(duration_s=1., output_interval_s=.5)
        case["source"].update(times_s=[0., .4], rates_kg_s=[.12], vapor_xyz_m=[3., 6., .3])
        case["source"]["jet"] = dict(
            direction_xyz=[1., 0., 0.], exit_speed_m_s=10., path_limit_m=.05,
            entrainment_coefficient=.075, time_dependent_handoff=True, handoff_travel_time=True,
            evolving_flight_weather=True, evaporate_liquid=True, interfacial_drop_diameter_m=.001,
            droplet_geometric_sigma=2.,
        )
        case["pool"]["capture_fraction"] = 0.
        with TemporaryDirectory() as folder:
            base = run_hydrogen_case(case, Path(folder) / "base.npz")
            case["source"]["jet"]["post_handoff_spray"] = True
            case["source"]["jet"]["post_handoff_spray_latent_feedback"] = True
            changed = run_hydrogen_case(case, Path(folder) / "spray.npz")
        spray = changed["post_handoff_spray"]
        classes = spray["intervals"]
        budget = spray["spectrum_mass_partition_kg"]
        self.assertAlmostEqual(budget["liquid_kg"], sum(row["liquid_kg"] for row in classes))
        self.assertAlmostEqual(budget["vapor_kg"], spray["vapor_kg"])
        self.assertGreater(len({row["diameter_m"] for row in classes}), 1)
        self.assertGreater(spray["vapor_kg"], 0.)
        self.assertGreater(sum(row["ground_intercept_kg"] for row in classes), 0.)
        for row in classes:
            self.assertAlmostEqual(row["liquid_kg"], row["vapor_kg"] + row["air_vapor_after_window_kg"]
                                   + row["ground_intercept_kg"] + row["unresolved_liquid_kg"])
        self.assertEqual(base["jet_handoff"], changed["jet_handoff"])
        self.assertAlmostEqual(base["uncaptured_liquid_kg"], changed["uncaptured_liquid_kg"] + spray["vapor_kg"])
        self.assertAlmostEqual(changed["balance_error_kg"], 0.)
        self.assertAlmostEqual(changed["cold_enthalpy_balance_error_j"], 0., places=6)
