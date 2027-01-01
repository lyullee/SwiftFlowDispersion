"""Conservative 2:1 connections and compatibility with the existing cut plume."""

import numpy as np
import pytest

from swiftflow_dispersion.cut_geometry import rasterize_prisms
from swiftflow_dispersion.cut_plume import run_cut_plume
from swiftflow_dispersion.cut_transport import cut_exchange_operator, project_cut_node_flow
from swiftflow_dispersion.plume import PlumeCoupling
from swiftflow_dispersion.refined_cut import build_refined_cut_network
from swiftflow_dispersion.source_geometry import VaporSourceBox
from swiftflow_dispersion.transport import CartesianGrid, ReleaseHistory


def test_refined_interfaces_preserve_uniform_wind_and_tracer_inventory():
    coarse = CartesianGrid((5, 5, 3), (1., 1., 1.))
    fine = CartesianGrid((4, 4, 2), (.5, .5, .5))
    net = build_refined_cut_network(coarse, rasterize_prisms(coarse),
                                   fine, rasterize_prisms(fine), (1, 1, 0))
    assert len(net.leaf_volume_m3) == 75 - 4 + 32
    assert net.volume_m3.sum() == 75.
    faces = slice(net.interface_start, None)
    assert len(net.link_area_m2[faces]) == 48
    assert np.all(net.link_area_m2[faces] == .25)
    assert np.all(net.link_distance_m[faces] == .75)
    seed = np.broadcast_to((.5, -.25, 0.), (len(net.parent), 3))
    boundary = seed[net.boundary_nodes, net.boundary_axes]
    flow = project_cut_node_flow(net, seed, boundary)
    np.testing.assert_allclose(flow.imbalance(), 0., atol=1e-13)
    transport, maximum = cut_exchange_operator(flow, (.05, .05, .05))
    initial = np.arange(len(net.parent), dtype=float)
    update, exit_amount = transport(initial, .7 / maximum)
    assert np.min(update) >= 0.
    assert update.sum() + exit_amount == pytest.approx(initial.sum(), abs=1.e-10)

    source = VaporSourceBox((1.5, 1.5, .25), (2.5, 2.5, .75))
    weights = net.box_source_weights(source)
    assert len(weights) == 8
    assert sum(w for _, w in weights) == pytest.approx(1.)
    assert all(node >= net.fine_offset for node, _ in weights)
    with pytest.raises(ValueError, match="entirely on one level"):
        net.box_source_weights(VaporSourceBox((.5, 1.5, .25), (1.5, 2.5, .75)))
    out = run_cut_plume(flow, None, [(source, ReleaseHistory((0., 1.), (.2,)), 100.)],
                        diagnose=lambda mass, cold: (None, np.full_like(mass, 100.), np.ones_like(mass)),
                        ambient_density_kg_m3=1.2, ambient_temperature_k=290.,
                        coupling=PlumeCoupling(buoyancy_model="mixture_inertia", buoyancy_length_m=1.),
                        duration_s=1., output_interval_s=.5, max_step_s=.1)
    assert out.means.shape == (2, len(net.leaf_volume_m3), 2)
    np.testing.assert_allclose((out.emitted - out.retained - out.exited)[:2], 0., atol=1.e-8)


def test_refinement_rejects_solids_at_interface():
    coarse = CartesianGrid((5, 5, 3), (1., 1., 1.))
    fine = CartesianGrid((4, 4, 2), (.5, .5, .5))
    wall = rasterize_prisms(coarse, boxes=[(.8, 1.2, .4, .4, 1.)])
    with pytest.raises(ValueError, match="interface intersects"):
        build_refined_cut_network(coarse, wall, fine, rasterize_prisms(fine), (1, 1, 0))
