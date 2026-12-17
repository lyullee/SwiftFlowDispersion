"""Check projection reuse, observation pairing and ensemble probabilities."""

import numpy as np
import pytest

from swiftflow_dispersion.ensemble import WindEnsembleSession, empirical_members, ensemble_statistics
from swiftflow_dispersion.transport import CartesianGrid
from swiftflow_dispersion.wind import (
    inflow_field, obstacle_wind, prepare_wind_projection, project_wind, rasterize_boxes,
)


def test_reusing_a_plan_matches_uncached_wind_and_rejects_changed_geometry():
    grid = CartesianGrid((8, 8, 4), (.5, .5, .5))
    boxes = [(2., 2., 1., .5, 1.)]
    solid = rasterize_boxes(grid, boxes)
    plan = prepare_wind_projection(grid, solid)
    for speed, angle in [(1., 270.), (2.1, 232.), (0.8, 2.)]:
        ambient, direction = inflow_field(grid, speed, angle, 2., .05)
        standard = obstacle_wind(grid, solid, ambient, direction, boxes)
        cached = obstacle_wind(grid, solid, ambient, direction, boxes, plan=plan)
        for component in "uvw":
            np.testing.assert_array_equal(getattr(cached, component), getattr(standard, component))
        weighted = obstacle_wind(grid, solid, ambient, direction, boxes, wake_model="separated")
        cached_weighted = obstacle_wind(grid, solid, ambient, direction, boxes, wake_model="separated", plan=plan)
        for component in "uvw":
            np.testing.assert_allclose(getattr(cached_weighted, component), getattr(weighted, component), atol=1e-9)
    with pytest.raises(ValueError, match="Projection plan"):
        project_wind(grid, ~solid, ambient, ambient, plan=plan)


def test_joint_observed_members_and_weighted_threshold_with_missing_values():
    samples = [(2., 358.), (3., 1.), (4., 359.), (5., 2.), (1., 3.)]
    members = empirical_members(samples, 2)
    assert all((m.speed_m_s, m.from_deg) in samples for m in members)
    assert sum(m.observations for m in members) == len(samples)
    result = ensemble_statistics([[2., np.nan, np.nan], [4., 5., np.nan], [8., 1., np.nan]], [.2, .3, .5])
    expected = ([2., 1., np.nan], [4., 1., np.nan], [8., 5., np.nan], [.8, .375, np.nan], [1., .8, 0.])
    np.testing.assert_allclose(result, expected, equal_nan=True)


def test_same_session_serves_field_and_receptor_outputs_with_cached_plan(tmp_path):
    case = dict(cells=[8, 8, 4], spacing_m=[.5, .5, .5], boxes=[[2., 2., 1., .5, 1.]],
                ambient=dict(pressure_pa=101325., temperature_k=285.),
                source=dict(mode="prescribed_vapor", vapor_xyz_m=[1., 2., .6], minimum_temperature_k=23.,
                            rates_kg_s=[.1], times_s=[0., .4], temperature_k_by_interval=[80.]),
                wind=dict(roughness_m=.01, reference_height_m=1.), duration_s=1., output_interval_s=.5,
                max_step_s=.1, output_compression_level=0,
                receptors=[dict(id="target", lower_xyz_m=[1., 2., .5], upper_xyz_m=[1.5, 2.5, 1.])])
    observations = [(2., 284.), (2.3, 271.), (3.2, 266.)]
    field = tmp_path / "field.npz"
    sensors = tmp_path / "sensors.npz"
    latest = tmp_path / "latest.npz"
    with WindEnsembleSession(case) as session:
        session.refresh(observations, field, count=2, output_mode="field")
        session.refresh(observations, sensors, count=2, output_mode="receptors")
        session.refresh(observations, latest, count=2, output_mode="latest")
    with np.load(field) as a, np.load(sensors) as b, np.load(latest) as c:
        assert "h2_volpct_from_mean__probability_at_least_4volpct" in a
        for key in b.files:
            np.testing.assert_array_equal(b[key], a[key])
            if key.startswith("receptor_"):
                np.testing.assert_array_equal(c[key], a[key])
        np.testing.assert_array_equal(c["receptor_time_bounds_s"], a["time_bounds_s"])
        np.testing.assert_array_equal(c["time_bounds_s"], a["time_bounds_s"][-1])
        key = "h2_volpct_from_mean__probability_at_least_4volpct"
        np.testing.assert_array_equal(c[key], a[key][-1])
