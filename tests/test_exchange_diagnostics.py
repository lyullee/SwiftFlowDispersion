"""Check the optional v2 diagnostics using the standalone consumer."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

import numpy as np

from swiftflow_dispersion.exchange import (
    export_diagnostic, export_latest_field, read_latest_field, summarize_threshold_window,
)

from swiftflow_dispersion.scenario import _write_field_archive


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

    def test_archive_is_published_only_after_success_and_can_be_retried(self):
        output = self.root / "new.npz"
        expected = np.arange(4)

        def fail(stream, **_):
            stream.write(b"PK\x03\x04")
            stream.flush()
            self.assertFalse(output.exists())
            raise OSError("simulated serialization failure")

        with patch("swiftflow_dispersion.scenario.np.savez_compressed", fail):
            with self.assertRaisesRegex(OSError, "simulated serialization failure"):
                _write_field_archive(output, 6, values=expected)
        self.assertFalse(output.exists())
        self.assertFalse(list(self.root.glob(".swiftflow-npz-*")))
        _write_field_archive(output, 6, values=expected)
        with np.load(output, allow_pickle=False) as loaded:
            np.testing.assert_array_equal(loaded["values"], expected)

    def test_archive_publish_rejects_a_concurrent_writer_without_clobber(self):
        output = self.root / "shared.npz"
        ready = Barrier(2)
        serializer = np.savez_compressed

        def write_then_wait(stream, **fields):
            serializer(stream, **fields)
            ready.wait(timeout=10)

        def write(index):
            try:
                _write_field_archive(output, 6, index=index)
            except FileExistsError:
                return None
            return index

        with patch("swiftflow_dispersion.scenario.np.savez_compressed", write_then_wait):
            with ThreadPoolExecutor(2) as pool:
                completed = [value for value in pool.map(write, (10, 20)) if value is not None]
        self.assertEqual(len(completed), 1)
        with np.load(output, allow_pickle=False) as loaded:
            self.assertEqual(loaded["index"].item(), completed[0])
        self.assertFalse(list(self.root.glob(".swiftflow-npz-*")))

    def test_threshold_summary_retains_moving_exceedance_and_unequal_durations(self):
        data = np.array([[[[4., 0., np.nan]]], [[[0., 5., np.nan]]]])
        solid = np.array([[[False, False, True]]])
        result = summarize_threshold_window(data, [[0., 1.], [1., 3.]], solid)
        np.testing.assert_array_equal(result["time_bounds_s"], [0., 3.])
        np.testing.assert_array_equal(result["ever"], [[[True, True, False]]])
        np.testing.assert_array_equal(result["duration_s"], [[[1., 2., 0.]]])
        with self.assertRaisesRegex(ValueError, "contiguous"):
            summarize_threshold_window(data, [[0., 1.], [2., 3.]], solid)
        data[0, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "known concentrations"):
            summarize_threshold_window(data, [[0., 1.], [1., 3.]], solid)

    def test_latest_field_preview_preserves_grid_and_values(self):
        field = self.root / "field_with_temperature.npz"
        with np.load(self.source) as old:
            arrays = dict(old)
        arrays["temperature_k"] = np.asfortranarray(np.arange(6., dtype=">f4").reshape(2, 1, 1, 3)+285.)
        arrays["grid_x_bearing_deg"] = 33.
        np.savez_compressed(field, **arrays)
        preview = self.root / "preview.npz"
        expected = read_latest_field(field)
        np.testing.assert_array_equal(expected["h2_volpct_from_mean"], arrays["h2_volpct_from_mean"][-1])
        np.testing.assert_array_equal(expected["temperature_k"], arrays["temperature_k"][-1])
        export_latest_field(field, preview)
        self.assertEqual(read_latest_field(preview)["h2_volpct_from_mean"].shape, (1, 1, 3))
        for key, value in expected.items():
            np.testing.assert_array_equal(read_latest_field(preview)[key], value)
        with self.assertRaisesRegex(ValueError, "Full field history"):
            export_diagnostic(preview, self.bundle)
        with self.assertRaisesRegex(ValueError, "must differ"):
            export_latest_field(field, field)

    def test_preview_retries_sharing_error_without_reencoding_or_removing_old_frame(self):
        preview = self.root / "latest.npz"
        frame = dict(h2_volpct_from_mean=np.ones((1, 1, 1)), temperature_k=np.full((1, 1, 1), 280.),
                     x=[.5], y=[.5], z=[.5], solid=np.zeros((1, 1, 1), dtype=bool),
                     time_bounds_s=[1., 2.], volume_above_4volpct_m3=0., grid_x_bearing_deg=90.)
        source = self.root / "frame.npz"
        np.savez_compressed(source, latest_field_schema_version=1, **frame)
        np.savez_compressed(preview, latest_field_schema_version=1, **dict(frame, time_bounds_s=[0., 1.]))
        original = preview.read_bytes()
        sharing = PermissionError("Destination is in use")
        sharing.winerror = 32
        replace = Path.replace
        attempts = []

        def replace_after_release(staged, destination):
            self.assertEqual(preview.read_bytes(), original)
            attempts.append(staged)
            if len(attempts) == 1:
                raise sharing
            return replace(staged, destination)

        with patch.object(Path, "replace", replace_after_release), patch("swiftflow_dispersion.exchange.sleep"):
            export_latest_field(source, preview)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0], attempts[1])
        np.testing.assert_array_equal(read_latest_field(preview)["time_bounds_s"], [1., 2.])

        committed = preview.read_bytes()
        with patch.object(Path, "replace", side_effect=sharing) as fail:
            with self.assertRaises(PermissionError):
                export_latest_field(source, preview, replace_timeout_s=0.)
        fail.assert_called_once()
        self.assertEqual(preview.read_bytes(), committed)
        self.assertEqual(set(self.root.iterdir()), {self.source, source, preview})
        for invalid in (-1., float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "timeout"):
                export_latest_field(source, preview, replace_timeout_s=invalid)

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
