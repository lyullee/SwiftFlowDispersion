import json
from importlib.resources import files
import sys

import numpy as np
import pytest

from swiftflow_dispersion.__main__ import main
from swiftflow_dispersion.batch import run_batch
from swiftflow_dispersion.scenario import run_hydrogen_case


def _example():
    return files("swiftflow_dispersion").joinpath("demo_data", "refined_vapor.json")


def test_refined_json_cli_has_leaf_fields_and_aligned_diagnostics(monkeypatch, tmp_path, capsys):
    output = tmp_path / "refined.npz"
    monkeypatch.setattr(sys, "argv", ["swiftflow-dispersion", str(output), "--case", str(_example()), "--profile"])
    main()
    summary = json.loads(capsys.readouterr().out)
    assert summary["solver"] == "refined_local"
    assert summary["mass_emitted_kg"] == pytest.approx(.91*.02 + .30*.035 + .49*.02)
    assert np.max(np.abs(summary["domain_residual"])) < 1.e-7
    assert len(summary["domain_events"]) == 2
    assert len(summary["passage_events_4volpct"]) == 1
    assert summary["domain_events"][1]["first_s"] is not None
    with np.load(output, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["snapshot_times_s"], np.arange(9)*.25)
        np.testing.assert_array_equal(archive["time_bounds_s"][:, 1], np.arange(1, 9)*.25)
        assert archive["concentration_volpct"].shape == (8, len(archive["leaf_centers_m"]))
        assert archive["passage_cumulative_hydrogen_kg"].shape == (9, 1)
        assert np.isfinite(archive["concentration_volpct"]).all()

    settings = json.loads(_example().read_text(encoding="utf-8"))
    with pytest.raises(FileExistsError):
        run_hydrogen_case(settings, output)


def test_refined_latest_output_preserves_threshold_history(tmp_path):
    settings = json.loads(_example().read_text(encoding="utf-8"))
    settings["output_mode"] = "latest"
    output = tmp_path / "latest.npz"
    run_hydrogen_case(settings, output)
    with np.load(output, allow_pickle=False) as archive:
        assert len(archive["time_bounds_s"]) == 1
        assert len(archive["snapshot_volumes_m3"]) == 9


def test_refined_rejects_a_regular_solver_setting_instead_of_ignoring_it(tmp_path):
    settings = json.loads(_example().read_text(encoding="utf-8"))
    settings["particle_transport"] = {}
    with pytest.raises(ValueError, match="particle_transport"):
        run_hydrogen_case(settings, tmp_path / "invalid.npz")



def test_bundled_refinement_threads_match_serial_snapshot_history(tmp_path):
    pytest.importorskip("numba")
    from numba import get_num_threads, set_num_threads

    case = json.loads(_example().read_text(encoding="utf-8"))
    case["compile_flux"] = True
    original = get_num_threads()
    if original < 2:
        pytest.skip("Needs at least two Numba workers")
    try:
        for threads in (1, min(original, 5)):
            set_num_threads(threads)
            run_hydrogen_case(dict(case, parallel_flux=True), tmp_path / f"run-{threads}.npz")
    finally:
        set_num_threads(original)
    with (np.load(tmp_path / "run-1.npz", allow_pickle=False) as serial,
          np.load(tmp_path / f"run-{min(original, 5)}.npz", allow_pickle=False) as parallel):
        assert serial.files == parallel.files
        for key in serial.files:
            np.testing.assert_array_equal(serial[key], parallel[key], err_msg=key)
