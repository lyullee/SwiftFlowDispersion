import importlib.util

import numpy as np
import pytest

from swiftflow_dispersion.transport import CartesianGrid, face_transport_operator
from swiftflow_dispersion.wind import FaceWind


pytestmark = pytest.mark.skipif(importlib.util.find_spec("numba") is None, reason="MUSCL requires the fast extra")


def test_muscl_reduces_smearing_of_a_translated_gaussian():
    grid = CartesianGrid((51, 1, 1), (.2, 1., 1.))
    solid = np.zeros(grid.cells[::-1], dtype=bool)
    wind = FaceWind(np.ones((1, 1, 52)), np.zeros((1, 2, 51)), np.zeros((2, 1, 51)))
    x = grid.centers_xyz_m[0]
    initial = np.exp(-((x - 2.8) / .5)**2).reshape(solid.shape)
    truth = np.exp(-((x - 5.2) / .5)**2)
    errors = {}
    for scheme in ("upwind", "muscl"):
        advance, _ = face_transport_operator(grid, wind, solid, None, advection=scheme)
        state, total_exited = initial.copy(), 0.
        for _ in range(30):
            state, exited = advance(state, .08)
            total_exited += exited
        np.testing.assert_allclose(state.sum() + total_exited, initial.sum(), rtol=0., atol=1e-12)
        assert np.all(state >= 0.)
        errors[scheme] = np.linalg.norm(state.ravel() - truth)
    assert errors["muscl"] < .7 * errors["upwind"]


def test_muscl_preserves_component_budgets_and_specific_values_with_solid_faces():
    grid = CartesianGrid((5, 4, 3), (.5, .7, .8))
    solid = np.zeros(grid.cells[::-1], dtype=bool)
    solid[1, 2, 2] = True
    u, v, w = np.ones((3, 4, 6)), -.7 * np.ones((3, 5, 5)), .3 * np.ones((4, 4, 5))
    u[1, 2, 2:4] = v[1, 2:4, 2] = w[1:3, 2, 2] = 0.
    wind = FaceWind(u, v, w)
    advance, rate = face_transport_operator(grid, wind, solid, (.01, .04, .02), advection="muscl")
    random = np.random.default_rng(31)
    mass = np.where(solid, 0., random.uniform(0., 2., solid.shape))
    state = mass[..., None] * np.stack((np.ones_like(mass), random.uniform(2., 4., solid.shape),
                                        random.uniform(-3., 1., solid.shape)), axis=-1)
    updated, exited = advance(state, .8 / rate)
    np.testing.assert_allclose(updated.sum(axis=(0, 1, 2)) + exited, state.sum(axis=(0, 1, 2)),
                               rtol=0., atol=1e-12)
    assert np.all(updated[solid] == 0.)
    assert np.all(updated[..., 0] >= 0.)
    active = updated[..., 0] > 0.
    specific = updated[..., 1][active] / updated[..., 0][active]
    assert np.all((specific >= 2.) & (specific <= 4.))


@pytest.mark.parametrize("parallel", [False, True])
def test_stratified_remap_moves_diagonally_and_accounts_for_corner_outflow(parallel):
    grid = CartesianGrid((5, 4, 1), (1., 1., 1.))
    solid = np.zeros(grid.cells[::-1], dtype=bool)
    wind = FaceWind(np.full((1, 4, 6), 1.25), np.full((1, 5, 5), -.5), np.zeros((2, 4, 5)))
    advance, rate = face_transport_operator(grid, wind, solid, None, advection="stratified_remap",
                                             compile_flux=True, parallel_flux=parallel)
    assert rate == 0.
    state = np.zeros((1, 4, 5, 3))
    state[0, 2, 0] = [8., 16., -4.]
    state[0, 0, 3] = [8., 16., -4.]
    expected = np.zeros_like(state)
    expected[0, 1:3, 1:3] = np.array([[.375, .125], [.375, .125]])[..., None] * state[0, 2, 0]
    expected[0, 0, 4] = .375 * state[0, 0, 3]
    updated, exited = advance(state, 1.)
    np.testing.assert_array_equal(updated, expected)
    np.testing.assert_array_equal(exited, .625 * state[0, 0, 3])


def test_stratified_remap_uses_face_exchange_when_a_solid_blocks_the_path():
    grid = CartesianGrid((3, 2, 1), (1., 1., 1.))
    solid = np.zeros(grid.cells[::-1], dtype=bool)
    solid[0, 0, 1] = True
    wind = FaceWind(np.array([[[1., 0., 0., 1.], [1., 1., 1., 1.]]]),
                    np.zeros((1, 3, 3)), np.zeros((2, 2, 3)))
    state = np.zeros_like(solid, dtype=float)
    state[0, 0, 0] = 4.
    state[0, 1, 1] = 3.
    upwind, rate = face_transport_operator(grid, wind, solid, None, compile_flux=True)
    candidate, candidate_rate = face_transport_operator(grid, wind, solid, None, compile_flux=True,
                                                        advection="stratified_remap")
    assert candidate_rate == rate > 0.
    np.testing.assert_array_equal(candidate(state, .8)[0], upwind(state, .8)[0])


def test_linear_remap_keeps_nonnegative_weights_and_shared_tracer_ratios():
    grid = CartesianGrid((6, 5, 1), (1., 1., 1.))
    solid = np.zeros(grid.cells[::-1], dtype=bool)
    wind = FaceWind(np.full((1, 5, 7), .25), np.full((1, 6, 6), .4), np.zeros((2, 5, 6)))
    advance, _ = face_transport_operator(grid, wind, solid, None, advection="stratified_remap_linear",
                                         compile_flux=True)
    x, y, _ = grid.centers_xyz_m
    # A ramp with a discontinuity on one edge also exercises slope limiting.
    mass = (1. + x[None, :] + 2. * y[:, None])[None, ...]
    mass[0, 0] = 0.
    state = mass[..., None] * np.array([1., 3., -2.])
    moved, exited = advance(state, 1.)
    np.testing.assert_allclose(moved[0, 3, 3, 0], mass[0, 3, 3] - .25 - 2. * .4)
    assert np.min(moved[..., 0]) >= 0.
    np.testing.assert_allclose(moved[..., 1], 3. * moved[..., 0])
    np.testing.assert_allclose(moved[..., 2], -2. * moved[..., 0])
    np.testing.assert_allclose(moved.sum(axis=(0, 1, 2)) + exited, state.sum(axis=(0, 1, 2)))


@pytest.mark.parametrize("advection", ["upwind", "stratified_remap"])
def test_broadcast_winds_use_the_same_flux_as_dense_layer_rates(advection):
    grid = CartesianGrid((3, 4, 2), (.5, .8, .7))
    solid = np.zeros(grid.cells[::-1], dtype=bool)
    wind = FaceWind(np.broadcast_to(np.array([-.38, 1.04], dtype=np.float32)[:, None, None], (2, 4, 4)),
                    np.broadcast_to(np.array([.8, -.45], dtype=np.float32)[:, None, None], (2, 5, 3)),
                    np.broadcast_to(np.float32(0.), (3, 4, 3)))
    dense_wind = FaceWind(wind.u.copy(), wind.v.copy(), wind.w.copy())
    bc, rate = face_transport_operator(grid, wind, solid, None, advection=advection,
                                       compile_flux=True, parallel_flux=True)
    dense, dense_rate = face_transport_operator(grid, dense_wind, solid, None, advection=advection,
                                                compile_flux=True, parallel_flux=True)
    assert rate == dense_rate
    state = np.random.default_rng(93).uniform(size=(*solid.shape, 3))
    bc_state, bc_outflow = bc(state, .20)
    old_state, old_outflow = dense(state, .20)
    np.testing.assert_array_equal(bc_state, old_state)
    np.testing.assert_array_equal(bc_outflow, old_outflow)
