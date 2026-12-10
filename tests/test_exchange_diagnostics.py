"""Check the optional v2 diagnostics using the standalone consumer."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from swiftflow_dispersion.exchange import export_diagnostic


class ExchangeDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.bundle = self.root / "exchange"
        self.source = self.root / "field.npz"
        self.reader = Path(__file__).resolve().parents[1] / "examples" / "read_dt_exchange.py"
        np.savez(self.source, h2_volpct_from_mean=np.array([[[[4., np.nan, 5.]]], [[[3., np.nan, np.nan]]]]),
                 solid=np.array([[[False, True, False]]]), x=[.5, 1.5, 2.5], y=[.5], z=[.5],
                 time_bounds_s=[[0., 1.], [1., 2.]], volume_above_4volpct_m3=[2., 0.],
                 receptor_id=["sensor"], receptor_volpct=[[5.], [np.nan]],
                 receptor_valid_volume_fraction=[[1.], [0.]])
        self.case = dict(spacing_m=[1., 1., 1.], receptors=[
            dict(id="sensor", lower_xyz_m=[2., 0., 0.], upper_xyz_m=[3., 1., 1.]),
        ])
        self.summary = dict(
            release_supplied_kg=2., direct_vapor_kg=.75, pool_vapor_kg=.25,
            retained_liquid_kg=.75, uncaptured_liquid_kg=.25, retained_vapor_kg=.5, exited_vapor_kg=.5,
            balance_error_kg=0.,
        )

    def read(self):
        return subprocess.run([sys.executable, "-I", "-S", self.reader, self.bundle], capture_output=True, text=True)

    def test_full_extension_and_backward_compatible_core(self):
        export_diagnostic(self.source, self.bundle, case=self.case, summary=self.summary)
        decoded = self.read()
        self.assertEqual(decoded.returncode, 0, decoded.stderr)
        data = json.loads(decoded.stdout)["diagnostics"]
        self.assertEqual(data["threshold"]["cells_per_frame"], [2, 0])
        self.assertEqual(data["threshold"]["volume_m3"], [2., 0.])
        self.assertEqual(data["receptors"][0]["volpct"], [5., None])
        self.assertEqual(data["receptors"][0]["first_4volpct_window_s"], [0., 1.])
        self.bundle = self.root / "core"
        export_diagnostic(self.source, self.bundle)
        decoded = self.read()
        self.assertEqual(decoded.returncode, 0, decoded.stderr)
        self.assertNotIn("diagnostics", json.loads(decoded.stdout))

    def test_reader_rejects_corrupt_and_semantically_inconsistent_diagnostics(self):
        export_diagnostic(self.source, self.bundle, case=self.case, summary=self.summary)
        path = self.bundle / "diagnostics.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["threshold"]["cells_per_frame"] = [1, 0]
        payload = json.dumps(data).encode("utf-8")
        path.write_bytes(payload)
        self.assertIn("checksum or byte count", self.read().stderr)
        manifest_path = self.bundle / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["diagnostics"].update(sha256=sha256(payload).hexdigest(), bytes=len(payload))
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertIn("4 vol% diagnostics disagree", self.read().stderr)


if __name__ == "__main__":
    unittest.main()
