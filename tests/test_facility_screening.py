from copy import deepcopy
import json

import numpy as np
import pytest

from swiftflow_dispersion.exposure_screen import exposure_summary, screen_exposures
from swiftflow_dispersion.scenario import run_hydrogen_case
from swiftflow_dispersion.wind_library import PreparedWind


def case():
    return dict(cells=[5, 4, 3], spacing_m=[1., 1., 1.], boxes=[[3., 2., 1., 1., 1.]],
                ambient=dict(temperature_k=293.15, pressure_pa=101325.),
                wind=dict(from_deg=270., speed_m_s=1., reference_height_m=1., roughness_m=.01),
                source=dict(mode="prescribed_vapor", times_s=[0., .5], rates_kg_s=[.03246],
                            vapor_xyz_m=[1.5, 1.5, .5], minimum_temperature_k=20.37,
                            temperature_k_by_interval=[293.15]),
                duration_s=1., max_step_s=.25, output_interval_s=.5)


def test_disk_wind_matches_native_solution_and_rejects_changed_case(tmp_path):
    inputs = case()
    native = PreparedWind.build(inputs)
    cache = tmp_path / "wind.npz"
    native.save(cache)
    changed = deepcopy(inputs)
    changed["source"]["rates_kg_s"] = [.06492]
    restored = PreparedWind.load(cache, changed)
    assert not restored.field.u.flags.writeable
    direct, reused = tmp_path / "direct.npz", tmp_path / "cached.npz"
    run_hydrogen_case(changed, direct)
    run_hydrogen_case(changed, reused, prepared_wind=restored)
    with np.load(direct) as left, np.load(reused) as right:
        for name in left.files:
            np.testing.assert_array_equal(left[name], right[name])
    changed["boxes"] = []
    with pytest.raises(ValueError, match="incompatible"):
        PreparedWind.load(cache, changed)
    with pytest.raises(ValueError, match="does not match"):
        restored.for_case(changed)


def test_exposure_preserves_uncertain_cases_when_budget_overflows():
    bounds = [[0., 2.], [2., 5.]]
    clear = exposure_summary([[5., 3.], [4., 3.]],
                             [[[2.], [1.]], [[2.], [1.]]], bounds)
    cross = exposure_summary([[1., 2.], [1., 2.]],
                             [[[4.], [4.1]], [[3.], [2.]]], bounds)
    missing = exposure_summary([[0., 0.]], [[[np.nan], [0.]]], bounds)
    assert cross.unresolved and cross.duration_bounds_s == (0., 5.)
    assert missing.unresolved
    assert screen_exposures({"clear": clear, "cross": cross, "missing": missing}, 1) == [
        "cross", "missing"]


def test_batch_manifest_can_reuse_one_cache(tmp_path):
    from swiftflow_dispersion.batch import run_batch

    inputs = case()
    PreparedWind.build(inputs).save(tmp_path / "wind.npz")
    (tmp_path / "case.json").write_text(json.dumps(inputs))
    manifest = tmp_path / "batch.json"
    manifest.write_text(json.dumps([{"id": name, "input": "case.json", "wind_cache": "wind.npz"}
                                   for name in ("A", "B")]))
    run_batch(manifest, tmp_path / "batch")
    with (np.load(tmp_path / "batch/case-A/field.npz") as left,
          np.load(tmp_path / "batch/case-B/field.npz") as right):
        for name in left.files:
            np.testing.assert_array_equal(left[name], right[name])
