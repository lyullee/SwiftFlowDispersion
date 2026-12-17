import numpy as np
import pytest

from swiftflow_dispersion.round_jet_reference import march_round_jet


@pytest.mark.parametrize("development_slope", [None, .094])
def test_round_jet_preserves_mass_weighted_species_and_momentum(development_slope):
    edges = np.linspace(0., .08, 321)
    y = (edges[1:] <= .005).astype(float)
    u = 12. + 35. * y
    result = march_round_jet([0., .05, .2], edges, u, y,
                             coflow_m_s=12., species_density_kg_m3=2.,
                             ambient_density_kg_m3=1.2, viscosity_m2_s=1.5e-5,
                             diffusivity_m2_s=1e-5, maximum_step_m=.0005,
                             development_slope=development_slope)
    for field in (result.axial_velocity_m_s, result.species_mass_fraction):
        flux = field @ result.annular_mass_flow_kg_s
        np.testing.assert_allclose(flux, flux[0], rtol=1e-11)
    assert result.species_mass_fraction.min() >= 0.
    assert result.species_mass_fraction.max() <= 1. + 1e-12
    assert result.species_mass_fraction[-1, 0] < result.species_mass_fraction[0, 0]
    assert np.all(np.diff(result.radius_m, axis=1) > 0.)


def test_uniform_coflow_is_unchanged_by_radial_viscosity():
    edges = np.linspace(0., .04, 41)
    result = march_round_jet([.1], edges, np.full(40, 9.2), np.zeros(40),
                             coflow_m_s=9.2, species_density_kg_m3=2.,
                             ambient_density_kg_m3=1.2, viscosity_m2_s=1.5e-5,
                             diffusivity_m2_s=1e-5, maximum_step_m=.0005)
    np.testing.assert_allclose(result.axial_velocity_m_s, 9.2, atol=1e-12)
    np.testing.assert_array_equal(result.species_mass_fraction, 0.)


def test_light_axial_plume_integrates_buoyancy_without_losing_species():
    edges = np.linspace(0., .1, 61)
    y = (edges[1:] <= .03).astype(float)
    z = np.array([0., .02, .08])
    velocity = np.full(60, .4)
    result = march_round_jet(z, edges, velocity, y, coflow_m_s=.4,
                             species_density_kg_m3=.22, ambient_density_kg_m3=1.2,
                             viscosity_m2_s=0., diffusivity_m2_s=0., maximum_step_m=.001,
                             eddy_coefficient=0., axial_gravity_m_s2=9.81)
    expected_speed = np.sqrt(.4**2 + 2. * 9.81 * z * (1.2 / .22 - 1.))
    np.testing.assert_allclose(result.axial_velocity_m_s[:, 0], expected_speed, rtol=1e-13)
    momentum = result.axial_velocity_m_s @ result.annular_mass_flow_kg_s
    np.testing.assert_allclose(momentum - momentum[0], result.integrated_buoyancy_n, atol=1e-14)
    np.testing.assert_array_equal(result.species_mass_fraction, np.tile(y, (len(z), 1)))
