import numpy as np
import pytest

from swiftflow_dispersion.low_mach_plume import (
    OpenPressureProjection,
    _diffusive_flux,
    _gradient,
    _transport_fluxes,
    _upwind,
    divergence,
    run_heavy_density_contrast_plume,
)


def test_manufactured_variable_pressure_and_divergence_with_open_flow():
    shape = (14, 12, 10)
    dx = .07
    z, y, x = np.meshgrid(*((np.arange(n) + .5) / n for n in shape), indexing="ij")
    density = .22 + .98 * (.4 * z + .3 * x + .3 * y)
    manufactured = np.cos(.5 * np.pi * z) * np.sin(np.pi * x) * np.sin(np.pi * y)
    velocity = [np.full(tuple(n + (i == j) for j, n in enumerate(shape)), .15) for i in range(3)]
    velocity[0][-1] += .04
    target = divergence(velocity, dx)
    mobility = []
    for axis in range(3):
        cell = np.moveaxis(density, axis, 0)
        face = np.concatenate((cell[:1], .5 * (cell[:-1] + cell[1:]), cell[-1:]))
        mobility.append(np.moveaxis(1. / face, 0, axis))
    predictor = [u + b * dp for u, b, dp in zip(velocity, mobility, _gradient(manufactured, dx), strict=True)]
    solution, residual = OpenPressureProjection(shape, dx).project(predictor, density, target)
    assert residual < 3e-7
    np.testing.assert_allclose(solution, manufactured, atol=1e-8)
    for computed, expected in zip(predictor, velocity, strict=True):
        np.testing.assert_allclose(computed, expected, atol=3e-8)


def test_consistent_binary_mass_flux_preserves_eos_during_open_diffusion():
    shape, dx = (11, 9, 10), .1
    y = np.random.default_rng(11).uniform(.2, .8, shape)
    heavy, light = 1.2, .22
    dv = 1. / light - 1. / heavy
    rho = 1. / (1. / heavy + dv * y)
    diffusion = _diffusive_flux(y, rho, .001, dx)
    velocity = [np.zeros(tuple(n + (i == j) for j, n in enumerate(shape))) for i in range(3)]
    velocity[0][0] = .02
    target = -dv * divergence(diffusion, dx)
    OpenPressureProjection(shape, dx).project(velocity, rho, target)
    mass, species = _transport_fluxes(velocity, y, light, heavy, diffusion)
    dt = .01
    next_rho = rho - dt * divergence(mass, dx)
    next_species = rho * y - dt * divergence(species, dx)
    np.testing.assert_allclose(next_rho / heavy + dv * next_species, 1., atol=1e-10)


@pytest.mark.parametrize("high_order,rk2", [(False, False), (True, False), (False, True), (True, True)])
def test_three_dimensional_buoyancy_advances_with_conserved_species_and_open_inflow(high_order, rk2):
    inlet = np.zeros((12, 12))
    inlet[4:8, 4:8] = .339
    result = run_heavy_density_contrast_plume(width=.1, shape=(10, 12, 12), inlet=inlet,
                                             species_density=.22, air_density=1.2, duration=.5,
                                             average_start=.25, reconstruct_species=high_order,
                                             reconstruct_momentum=high_order, rk2=rk2)
    assert result.stats["side_air_in_kg"] > 0.
    assert result.stats["species_remaining_kg"] > 0.
    assert result.stats["eos_residual"] < 1e-8
    assert abs(result.stats["mass_residual_kg"]) < 1e-10
    assert abs(result.stats["species_residual_kg"]) < 1e-10
    assert result.means["w"].max() > .339


def test_limited_reconstruction_is_linear_in_smooth_region_and_bounded_near_extrema():
    ramp = np.arange(8.).reshape(8, 1, 1)
    speed = np.ones((7, 1, 1))
    for direction in (-1., 1.):
        reconstructed = _upwind(direction * speed, ramp, 0, True)
        np.testing.assert_allclose(reconstructed[1:-1, 0, 0], np.arange(1.5, 6.5))
    step = np.array([0., 0., .05, .8, 1., 1., .2, 0.]).reshape(8, 1, 1)
    for direction in (-1., 1.):
        reconstructed = _upwind(direction * speed, step, 0, True)
        assert np.all(reconstructed >= np.minimum(step[:-1], step[1:]))
        assert np.all(reconstructed <= np.maximum(step[:-1], step[1:]))


def test_finite_floor_respects_prescribed_source_and_does_not_inject_helium_through_open_air():
    inlet = np.zeros((12, 12))
    inlet[4:8, 4:8] = .339
    opening = np.ones_like(inlet, dtype=bool)
    opening[2:10, 2:10] = False
    result = run_heavy_density_contrast_plume(
        width=.1, shape=(10, 12, 12), inlet=inlet, species_density=.22,
        air_density=1.2, duration=.4, average_start=.2, floor_open=opening,
        reconstruct_species=True, rk2=True,
    )
    supplied = .4 * inlet.sum() * .1**2 * .22
    assert 0. < result.stats["species_remaining_kg"] <= supplied + 1e-10
    assert abs(result.stats["species_residual_kg"]) < 1e-10
    assert result.stats["eos_residual"] < 1e-8
