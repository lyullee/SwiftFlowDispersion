"""Conservation and time-level checks for multirate cut transport."""

import numpy as np
import pytest

from swiftflow_dispersion.cut_geometry import rasterize_prisms
from swiftflow_dispersion.cut_transport import project_cut_node_flow
from swiftflow_dispersion.plume import PlumeCoupling
from swiftflow_dispersion.refined_cut import build_refined_cut_network
from swiftflow_dispersion.source_geometry import VaporSourceBox
from swiftflow_dispersion.subcycled_cut import run_subcycled_cut_plume
from swiftflow_dispersion.transport import CartesianGrid, ReleaseHistory


def test_subcycling_conserves_mass_and_enthalpy_with_cross_level_flux():
    coarse = CartesianGrid((5, 5, 3), (1., 1., 1.))
    fine = CartesianGrid((4, 4, 2), (.5, .5, .5))
    network = build_refined_cut_network(coarse, rasterize_prisms(coarse),
                                       fine, rasterize_prisms(fine), (1, 1, 0))
    wind = np.broadcast_to((1., -.25, 0.), (len(network.parent), 3))
    flow = project_cut_node_flow(network, wind, wind[network.boundary_nodes, network.boundary_axes])
    release = ReleaseHistory((0., .45, 1., 1.5), (.2, .1, 0.))
    cold = VaporSourceBox((1.1, 1.8, .1), (1.4, 2.2, .4))
    ends = network.link_ends[:network.interface_start]
    links = np.flatnonzero((ends[:, 0] >= network.fine_offset)
                           & (network.link_axes[:network.interface_start] == 0))
    settings = dict(
        diagnose=lambda mass, energy: (None, np.full_like(mass, 180.), np.full_like(mass, .9)),
        ambient_density_kg_m3=1.2, ambient_temperature_k=290.,
        coupling=PlumeCoupling(ground_heat_w_m2_k=10., buoyancy_model='mixture_inertia',
                               buoyancy_length_m=1.),
        duration_s=1.5, output_interval_s=.31, max_step_s=.8, diffusivity_xyz_m2_s=(.1,) * 3,
        monitored_fine_links=(links,),
    )
    model = run_subcycled_cut_plume(flow, [(cold, release, 100.)], **settings)
    result = model.plume
    assert model.coarse_steps * 1.5 <= model.fine_steps
    assert model.max_coarse_step_s > model.max_fine_step_s > 0.
    assert np.min(result.means) >= 0.
    assert model.fine_interface_transfer[0] < 0.
    assert model.monitored_hydrogen_kg[0] > 0.
    np.testing.assert_allclose(model.fine_budget_residual, 0., atol=1e-9)
    residual = result.emitted - result.retained - result.exited
    np.testing.assert_allclose(residual[:2], [0., result.ground_heat_j], atol=1e-8)
    assert result.emitted[0] == pytest.approx(release.supplied_mass_kg)
    assert abs(result.vertical_impulse.balance_error_ns) < 1.e-10


def test_subcycling_rejects_a_coarse_probe():
    coarse = CartesianGrid((4, 4, 3), (1., 1., 1.))
    fine = CartesianGrid((2, 2, 2), (.5, .5, .5))
    network = build_refined_cut_network(coarse, rasterize_prisms(coarse),
                                       fine, rasterize_prisms(fine), (1, 1, 0))
    flow = project_cut_node_flow(network, np.zeros((len(network.parent), 3)),
                                 np.zeros(len(network.boundary_nodes)))
    with pytest.raises(ValueError, match="internal to the fine block"):
        run_subcycled_cut_plume(
            flow, [((1.25, 1.25, .25), ReleaseHistory((0., 1.), (.1,)), 100.)],
            diagnose=None, ambient_density_kg_m3=1.2, ambient_temperature_k=290.,
            coupling=PlumeCoupling(buoyancy_model='mixture_inertia', buoyancy_length_m=1.),
            duration_s=1., output_interval_s=1., max_step_s=.2, monitored_fine_links=([0],),
        )

def test_non_aligned_wind_turn_and_shutoff_keep_a_shared_inventory():
    coarse = CartesianGrid((5, 5, 3), (1., 1., 1.))
    fine = CartesianGrid((4, 4, 2), (.5, .5, .5))
    network = build_refined_cut_network(coarse, rasterize_prisms(coarse),
                                       fine, rasterize_prisms(fine), (1, 1, 0))

    def carrier(direction):
        seed = np.broadcast_to(direction, (len(network.parent), 3))
        return project_cut_node_flow(network, seed, seed[network.boundary_nodes, network.boundary_axes])

    initial, changed = carrier((1., 0., 0.)), carrier((0., 1., 0.))
    left = network.link_ends[:, 0]
    probe = np.flatnonzero((np.arange(len(left)) < network.interface_start)
                           & (left >= network.fine_offset) & (network.link_axes == 0))
    seen = []
    release = ReleaseHistory((0., .71), (.2,))
    settings = dict(
        diagnose=lambda mass, cold: (None, np.full_like(mass, 200.), np.full_like(mass, 1.2)),
        ambient_density_kg_m3=1.2, ambient_temperature_k=290.,
        coupling=PlumeCoupling(buoyancy_model='mixture_inertia', buoyancy_length_m=1.),
        duration_s=1., output_interval_s=.25, max_step_s=.5, monitored_fine_links=(probe,),
    )
    source = [((1.25, 1.75, .25), release, 100.)]
    steady = run_subcycled_cut_plume(initial, source, **settings)
    turned = run_subcycled_cut_plume(initial, source, **settings, carrier_schedule=((.23, changed),),
                                     frame_observer=lambda t, s: seen.append((t, s[:, 0].sum())))
    assert [t for t, _ in seen] == [.25, .5, .75, 1.]
    np.testing.assert_allclose(turned.monitored_frames_kg[-1], turned.monitored_hydrogen_kg)
    assert abs(turned.monitored_hydrogen_kg[0]) < abs(steady.monitored_hydrogen_kg[0])
    assert turned.plume.emitted[0] == pytest.approx(.142)
    np.testing.assert_allclose(turned.fine_budget_residual, 0., atol=1e-9)
    np.testing.assert_allclose(
        turned.plume.emitted - turned.plume.retained - turned.plume.exited, 0., atol=1e-8,
    )

@pytest.mark.parametrize("duration", [1., .2])
def test_mid_step_surge_and_cutoff_match_exact_cumulative_mass(duration):
    from swiftflow_dispersion.cut_plume import run_cut_plume
    from swiftflow_dispersion.cut_plume_budget import CutPlumeBudget
    from swiftflow_dispersion.plume import CP_H2

    coarse = CartesianGrid((4, 4, 3), (1., 1., 1.))
    fine = CartesianGrid((4, 4, 2), (.5, .5, .5))
    net = build_refined_cut_network(coarse, rasterize_prisms(coarse),
                                   fine, rasterize_prisms(fine), (1, 1, 0))
    flow = project_cut_node_flow(net, np.zeros((len(net.parent), 3)),
                                 np.zeros(len(net.boundary_nodes)))
    release = ReleaseHistory((0., .17*duration, .44*duration, .71*duration), (.2, .35, .2))
    sources = [((1.25, 1.75, .25), release, 100.)]
    controls = dict(
        diagnose=lambda mass, cold: (None, np.full_like(mass, 200.), np.full_like(mass, 1.2)),
        ambient_density_kg_m3=1.2, ambient_temperature_k=290.,
        coupling=PlumeCoupling(buoyancy_model='mixture_inertia', buoyancy_length_m=1.),
        duration_s=duration, output_interval_s=.25*duration, max_step_s=.19*duration,
    )
    inventory = []
    local = run_subcycled_cut_plume(flow, sources, **controls,
                                    frame_observer=lambda _, state: inventory.append(state[:, :2].sum(axis=0)))
    common_budget = CutPlumeBudget(net, np.ones((1, len(net.parent)), dtype=bool))
    shared = run_cut_plume(flow, None, sources, regional_budget=common_budget, **controls)
    expected = duration * np.array([.17 * .2 + .08 * .35,
                         .17 * .2 + .27 * .35 + .06 * .2,
                         .17 * .2 + .27 * .35 + .27 * .2,
                         .17 * .2 + .27 * .35 + .27 * .2])
    cold = 190. * CP_H2
    expected_inventory = np.column_stack((expected, cold * expected))
    common_inventory = [(frame['storage_start'] + frame['storage_change'])[0]
                        for frame in common_budget.frames]
    np.testing.assert_array_equal(shared.time_bounds_s, local.plume.time_bounds_s)
    assert np.all(np.diff(shared.time_bounds_s) > 0.)
    assert np.isfinite(shared.means).all() and np.isfinite(local.plume.means).all()
    np.testing.assert_allclose(inventory, expected_inventory, rtol=1.e-12)
    np.testing.assert_allclose(common_inventory, expected_inventory, rtol=1.e-12)
    for plume in (shared, local.plume):
        np.testing.assert_allclose(plume.emitted[:2], [expected[-1], expected[-1] * cold], rtol=1.e-12)
        np.testing.assert_allclose(plume.retained, plume.emitted, rtol=1.e-12)
        np.testing.assert_array_equal(plume.exited, 0.)

@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
def test_compiled_vertical_exchange_preserves_sparse_ledger(weighted, parallel):
    pytest.importorskip("numba")
    from swiftflow_dispersion.cut_plume import _vertical_exchange
    from swiftflow_dispersion.subcycled_cut import _ParallelVerticalWorkspace, _compiled_vertical_exchange

    class Ledger:
        def __init__(self):
            self.transfers = []

        def vertical_sparse(self, moving, transfer):
            self.transfers.append((moving.copy(), transfer.copy()))

    rng = np.random.default_rng(321)
    left = np.array([0, 0, 1, 2, 3, 4])
    right = np.array([1, 2, 2, 4, 4, 5])
    area = np.array([1., .5, 1., .5, 1., 1.])
    volume = np.array([.5, .25, .125, .5, .25, 1.])
    slip = np.array([3., -1., .125, 0., 0., 0.])
    weights = np.array([.25, .5, .75, .5, .5, .25]) if weighted else None
    before = rng.uniform(size=(len(volume), 3))
    before[:, 2] -= .5
    expected, actual = before.copy(), before.copy()
    reference, optimized = Ledger(), Ledger()
    _vertical_exchange(expected, slip, left, right, area, volume, .9, reference,
                       left_weight=weights if weighted else .5)
    workspace = _ParallelVerticalWorkspace(left, right, len(volume)) if parallel else None
    _compiled_vertical_exchange(actual, slip, left, right, area, volume, .9, optimized,
                                left_weight=weights, workspace=workspace)
    assert len(reference.transfers) == len(optimized.transfers) > 1
    for (faces, transfer), (new_faces, new_transfer) in zip(reference.transfers, optimized.transfers, strict=True):
        np.testing.assert_array_equal(faces, new_faces)
        np.testing.assert_array_equal(transfer, new_transfer)
    np.testing.assert_array_equal(actual, expected)

@pytest.mark.parametrize("ambient_density", [1.2, 3.])
def test_compiled_cut_momentum_preserves_state_and_ledger(ambient_density):
    pytest.importorskip("numba")
    from swiftflow_dispersion.plume import _mixture_momentum_step
    from swiftflow_dispersion.subcycled_cut import _compiled_mixture_momentum_step

    rng = np.random.default_rng(321)
    count = 1025
    stored = rng.normal(size=count)
    stored[::2] = 0.
    occupied = rng.random(count) > .65
    density = rng.normal(loc=ambient_density, scale=1., size=occupied.sum())
    valid = rng.random(len(density)) > .1
    density[~valid] = np.nan
    volume = rng.uniform(.002, .13, count)
    expected, actual = stored.copy(), stored.copy()
    inputs = (occupied, density, valid, ambient_density, volume, .65, .003, .9)
    before = _mixture_momentum_step(expected, *inputs)
    after = _compiled_mixture_momentum_step(actual, *inputs)
    np.testing.assert_array_equal(actual, expected)
    for compiled, reference in zip(after, before, strict=True):
        np.testing.assert_array_equal(compiled, reference)


def test_in_place_carrier_and_bridge_preserve_transfer_order():
    pytest.importorskip("numba")
    from swiftflow_dispersion.fast_flux import (
        advance_cut_exchange, advance_cut_exchange_into, apply_cut_bridge_transfer, cut_bridge_transfer,
    )

    rng = np.random.default_rng(33)
    states = rng.random((5, 3))
    states[1] = 0.
    states[:, 2] *= -.5
    outgoing = np.array([.4, .2, .5, .3, .2])
    loss = np.array([.1, .02, .0, .1, .0])
    recipients = np.array([1, 2, 0, 2, 1, 3, 4, 0], dtype=np.int32)
    offsets = np.array([0, 2, 3, 6, 7, 8], dtype=np.int32)
    rates = np.array([.1, .2, .18, .1, .2, .2, .2, .2])
    target = np.full_like(states, np.nan)
    for step in (.14, .021):
        values, escaped = advance_cut_exchange(states, step, outgoing, loss, recipients, offsets, rates)
        changed = advance_cut_exchange_into(states, step, outgoing, loss, recipients, offsets, rates, target)
        np.testing.assert_array_equal(target, values)
        np.testing.assert_array_equal(changed, escaped)

    left = np.array([0, 0, 3, 4])
    right = np.array([1, 3, 4, 2])
    forward = np.array([.3, .1, .5, .4])[:, None]
    reverse = np.array([.0, .4, .1, .01])[:, None]
    expected = .03 * (forward * states[left] - reverse * states[right])
    transfer = np.empty_like(expected)
    cut_bridge_transfer(states, left, right, forward, reverse, .03, transfer)
    np.testing.assert_array_equal(transfer, expected)
    reference, actual = states.copy(), states.copy()
    np.add.at(reference, left, -expected)
    np.add.at(reference, right, expected)
    apply_cut_bridge_transfer(actual, left, right, transfer)
    np.testing.assert_array_equal(actual, reference)


def test_parallel_cut_carrier_preserves_donor_order():
    pytest.importorskip("numba")
    from swiftflow_dispersion.subcycled_cut import _carrier_operator

    links = np.array([[0, 1], [1, 3], [0, 4], [2, 4], [1, 4], [0, 2]])
    forward = np.array([.04, .05, .4, .2, .1, .8])
    reverse = np.array([0., .31, .045, .12, .0, .2])
    loss = np.array([0., .15, .02, 0., .5])
    serial = _carrier_operator(5, links, forward, reverse, loss, True)
    parallel = _carrier_operator(5, links, forward, reverse, loss, True, parallel=True)
    rng = np.random.default_rng(129)
    for step in (.211, .079):
        state = rng.uniform(-1., 2., (5, 3))
        state[3] = 0.
        a, b = np.empty_like(state), np.empty_like(state)
        np.testing.assert_array_equal(serial(state, step, a), parallel(state, step, b))
        np.testing.assert_array_equal(a, b)
