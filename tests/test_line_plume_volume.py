"""Conservation and spanwise checks for the independent 3D reference."""

import numpy as np
import pytest

from swiftflow_dispersion.line_plume_reference import run_line_plume
from swiftflow_dispersion.line_plume_volume import run_volume_line_plume, volume_pressure_projection


@pytest.mark.parametrize("wall", [False, True])
def test_volume_projection_leaves_inlet_and_endplates_impermeable(wall):
    rng = np.random.default_rng(645)
    nz, ny, nx = shape = (9, 5, 7)
    w = rng.normal(size=(nz + 1, ny, nx))
    v = rng.normal(size=(nz, ny + 1, nx))
    u = rng.normal(size=(nz, ny, nx + 1))
    v[:, [0, -1], :] = 0.
    if wall:
        u[:, :, 0] = 0.
    inlet = w[0].copy()
    err = volume_pressure_projection(shape, .05, wall=wall)((w, v, u))
    assert err < 2e-12
    np.testing.assert_array_equal(w[0], inlet)
    np.testing.assert_array_equal(v[:, [0, -1], :], 0.)
    if wall:
        np.testing.assert_array_equal(u[:, :, 0], 0.)


def test_span_slip_reproduces_the_two_dimensional_reference():
    settings = dict(width=.02, domain_x_m=.24, domain_z_m=.3, source_width_m=.001, wall=False,
                    duration_s=.5, average_start_s=.25, source_buoyancy_m_s2=.24, volume_flux_m2_s=1.33e-4)
    planar = run_line_plume(**settings)
    volume = run_volume_line_plume(**settings, domain_y_m=.12, span_no_slip=False)
    assert volume.steps == planar.steps
    assert np.max(abs(volume.mean_v_m_s)) < 1e-13
    for measured, expected in ((volume.mean_u_m_s, planar.horizontal_m_s),
                               (volume.mean_w_m_s, planar.vertical_m_s),
                               (volume.mean_buoyancy_m_s2, planar.buoyancy_m_s2)):
        np.testing.assert_allclose(measured[:, 2], expected, rtol=1e-11, atol=1e-13)


def test_endplates_with_sgs_transport_scalar_without_leakage():
    part = run_volume_line_plume(width=.02, domain_x_m=.24, domain_y_m=.12, domain_z_m=.3,
                                 source_width_m=.001, volume_flux_m2_s=1.33e-4, source_buoyancy_m_s2=.24,
                                 wall=True, span_no_slip=True, duration_s=1., average_start_s=.5,
                                 preserve_inlet_momentum=True, smagorinsky=.17)
    assert part.max_divergence_s < 1e-12
    assert part.max_eddy_viscosity_m2_s > 0.
    assert np.max(abs(part.mean_v_m_s)) > 1e-7
    supplied, exited, retained = part.budget_buoyancy
    assert supplied == pytest.approx(.12 * 1.33e-4 * .24, abs=1e-13)
    assert supplied == pytest.approx(exited + retained, abs=1e-13)
    assert np.min(part.variance_w_m2_s2) >= 0.


@pytest.mark.parametrize("reconstruct_momentum", [False, True])
def test_time_varying_inlet_keeps_total_buoyancy_supply_fixed(reconstruct_momentum):
    settings = dict(width=.02, domain_x_m=.24, domain_y_m=.12, domain_z_m=.3,
                    source_width_m=.001, volume_flux_m2_s=1.33e-4, source_buoyancy_m_s2=.24,
                    wall=True, span_no_slip=True, duration_s=1., average_start_s=.5,
                    preserve_inlet_momentum=True, smagorinsky=.17)
    base = run_volume_line_plume(**settings)
    variant = run_volume_line_plume(**settings, wall_damping=True, inlet_disturbance_fraction=.06,
                                    reconstruct_momentum=reconstruct_momentum)
    assert variant.budget_buoyancy[0] == pytest.approx(base.budget_buoyancy[0], abs=1e-13)
    assert variant.budget_buoyancy[0] == pytest.approx(sum(variant.budget_buoyancy[1:]), abs=1e-13)
    assert variant.max_divergence_s < 1e-12
    assert np.isfinite(variant.mean_w_m_s).all()
    assert not np.array_equal(variant.mean_w_m_s,base.mean_w_m_s)
