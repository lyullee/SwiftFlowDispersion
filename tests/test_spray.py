from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import json
import unittest

import numpy as np

from swiftflow_dispersion.scenario import run_hydrogen_case
from swiftflow_dispersion.spray import delayed_release, droplet_vapor_cells
from swiftflow_dispersion.transport import CartesianGrid, ReleaseHistory


class SprayTests(unittest.TestCase):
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
            with np.load(root / "cold.npz") as reference, np.load(root / "latent.npz") as cooled:
                np.testing.assert_allclose(reference["vapor_kg_m3"], cooled["vapor_kg_m3"])
                self.assertLess(np.nanmin(cooled["temperature_k"]), np.nanmin(reference["temperature_k"]))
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
