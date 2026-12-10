"""Batch worker reproducibility and failed publication checks."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from swiftflow_dispersion.batch import run_batch


@unittest.skipUnless(importlib.util.find_spec("CoolProp"), "Requires the cryogenic extra")
class BatchTests(unittest.TestCase):
    def test_same_cases_with_one_and_two_workers(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "synthetic_hydrogen.json"
        case = json.loads(example.read_text(encoding="utf-8"))
        case.update(duration_s=.5, output_interval_s=.25)
        case["source"].update(times_s=[0, .25], rates_kg_s=[.12])
        case["receptors"] = [dict(id="near", lower_xyz_m=[9, 12, 0], upper_xyz_m=[10, 13, .75])]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "case.json").write_text(json.dumps(case), encoding="utf-8")
            manifest = root / "input.json"
            manifest.write_text(json.dumps([dict(id=name, input="case.json") for name in ("A", "B")]),
                                encoding="utf-8")
            serial = run_batch(manifest, root / "serial", workers=1, export=True)
            parallel = run_batch(manifest, root / "parallel", workers=2, export=True)
            self.assertEqual((serial["workers"], parallel["workers"]), (1, 2))
            for name, row in parallel["cases"].items():
                case_folder = row["directory"]
                first, second = root / "serial" / case_folder, root / "parallel" / case_folder
                self.assertEqual(row, serial["cases"][name])
                with (np.load(first / "field.npz") as a, np.load(second / "field.npz") as b):
                    self.assertEqual(a.files, b.files)
                    for key in a.files:
                        np.testing.assert_array_equal(a[key], b[key])
                for filename in ("manifest.json", "diagnostics.json"):
                    self.assertEqual((first / "exchange" / filename).read_bytes(),
                                     (second / "exchange" / filename).read_bytes())

    def test_worker_failure_leaves_no_published_directory(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "bad.json").write_text("{}", encoding="utf-8")
            manifest = root / "input.json"
            manifest.write_text('[{"id": "bad", "input": "bad.json"}]', encoding="utf-8")
            with self.assertRaises(KeyError):
                run_batch(manifest, root / "failed")
            self.assertFalse((root / "failed").exists())
            self.assertEqual(list(root.glob(".lh2-batch-*")), [])


if __name__ == "__main__":
    unittest.main()
