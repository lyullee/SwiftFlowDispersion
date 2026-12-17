"""Continuity and scalar budgets for the independent momentum reference."""

import numpy as np
import pytest

from swiftflow_dispersion.line_plume_reference import line_pressure_projection, run_line_plume


@pytest.mark.parametrize(("wall","enclosed_sides"), ((False,False),(True,False),(False,True)))
def test_projection_removes_divergence_without_changing_inlet_or_wall(wall,enclosed_sides):
    rng = np.random.default_rng(934)
    nz, nx = 17, 22
    u = rng.uniform(-.1, .1, size=(nz, nx + 1))
    w = rng.uniform(-.1, .1, size=(nz + 1, nx))
    if wall or enclosed_sides:
        u[:, 0] = 0.
    if enclosed_sides:
        u[:, -1] = 0.
    inlet = w[0].copy()
    residual = line_pressure_projection((nz, nx), .01, wall=wall,enclosed_sides=enclosed_sides)(u, w)
    assert residual < 2e-12
    np.testing.assert_array_equal(w[0], inlet)
    if wall or enclosed_sides:
        np.testing.assert_array_equal(u[:, 0], 0.)
    if enclosed_sides:
        np.testing.assert_array_equal(u[:, -1], 0.)


def test_momentum_reference_closes_the_inlet_buoyancy_and_preserves_rest():
    settings = dict(width=.01, domain_x_m=.2, domain_z_m=.3, source_width_m=.001, wall=False,
                    duration_s=.55, average_start_s=.2, source_buoyancy_m_s2=.24)
    idle = run_line_plume(**settings, volume_flux_m2_s=0.)
    for field in (idle.horizontal_m_s, idle.vertical_m_s, idle.buoyancy_m_s2):
        np.testing.assert_array_equal(field, 0.)
    result = run_line_plume(**settings, volume_flux_m2_s=1.33e-4)
    received = settings["duration_s"] * settings["source_buoyancy_m_s2"] * 1.33e-4
    assert result.buoyancy_injected_m3_s2 == pytest.approx(received, abs=1e-13)
    assert result.buoyancy_exited_m3_s2 + result.buoyancy_retained_m3_s2 == pytest.approx(received, abs=1e-13)
    assert result.maximum_divergence_s < 2e-12
    assert np.max(abs(result.horizontal_m_s)) > 0.
    assert np.min(result.buoyancy_m_s2) >= 0.
