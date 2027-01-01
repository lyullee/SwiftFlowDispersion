"""Verify the immersed-cell plume against the Cartesian and closed-wall limits."""

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path

from swiftflow_dispersion.cut_geometry import binary_cut_geometry, rasterize_prisms
from swiftflow_dispersion.cut_plume import _ground_contact_area, run_cut_plume
from swiftflow_dispersion.cut_plume_budget import CutPlumeBudget
from swiftflow_dispersion.cut_transport import build_cut_network, project_cut_flow, project_cut_source_expansion
from swiftflow_dispersion.cut_transport import prepare_cut_source_expansion, project_cut_vertical_drift
from swiftflow_dispersion.plume import CP_H2, PlumeCoupling, run_plume
from swiftflow_dispersion.source_geometry import VaporSourceBox, cut_box_source_weights
from swiftflow_dispersion.transport import CartesianGrid, ReleaseHistory
from swiftflow_dispersion.wind import FaceWind


def test_shallow_dike_requires_a_path_over_the_crest():
    grid = CartesianGrid((2, 2, 3), (1., 1., .6))
    geometry = rasterize_prisms(grid, boxes=[(.3, 0., .2, 2., .6)])
    net = build_cut_network(grid, geometry)
    inside = net.node_at((.15, .5, .3))
    outside = net.node_at((.7, .5, .3))
    assert inside != outside
    first, second = net.link_ends.T
    graph = coo_matrix((np.ones(len(first)), (first, second)), shape=(len(net.parent),) * 2).tocsr()
    assert shortest_path(graph, directed=False, indices=inside)[outside] == 2
    floor = np.flatnonzero(net.parent < 4)
    floor_graph = graph[floor][:, floor]
    assert np.isinf(shortest_path(floor_graph, directed=False, indices=np.searchsorted(floor, inside))[
        np.searchsorted(floor, outside)])
    np.testing.assert_allclose(_ground_contact_area(net, geometry).sum(), 3.6)


def test_uncut_plume_matches_existing_transport_and_feedback():
    grid = CartesianGrid((3, 3, 4), (1., 1., .6))
    geometry = rasterize_prisms(grid)
    network = build_cut_network(grid, geometry)
    background = np.zeros((*geometry.solid.shape, 3))
    background[..., 0] = .5
    flow = project_cut_flow(network, background, background)
    wind = FaceWind(*(np.zeros_like(a) + value for a, value in zip(geometry.open_xyz, (.5, 0., 0.), strict=True)))
    clock = ReleaseHistory((0., .4), (.05,))

    def diagnose(mass, cold):
        return None, np.full_like(mass, 212.), np.full_like(mass, .95)

    settings = dict(diagnose=diagnose, ambient_density_kg_m3=1.2, ambient_temperature_k=288.,
                    coupling=PlumeCoupling(20., 288., .75, buoyancy_model="mixture_inertia"),
                    duration_s=1., output_interval_s=.2, max_step_s=.02,
                    diffusivity_xyz_m2_s=(.05, .05, .05))
    cut = run_cut_plume(flow, geometry, [((1.5, 1.5, .3), clock, 30.)], **settings)
    cartesian = run_plume(grid, wind, geometry.solid, [((1, 1, 0), clock, 30.)], **settings)
    np.testing.assert_allclose(cut.means, cartesian.means, rtol=1e-7, atol=1.e-8)
    np.testing.assert_allclose(cut.retained, cartesian.retained, atol=1.e-8)
    residual = cut.emitted - cut.retained - cut.exited
    np.testing.assert_allclose(residual[:2], [0., cut.ground_heat_j], atol=1e-8)
    assert abs(cut.vertical_impulse.balance_error_ns) < 1e-10

    k, _, i = np.unravel_index(network.parent, grid.cells[::-1])
    budget = CutPlumeBudget(network, [(i >= 1) & (k == 0), np.ones_like(k, dtype=bool)])
    replay = run_cut_plume(flow, geometry, [((1.5, 1.5, .3), clock, 30.)],
                           **settings, regional_budget=budget)
    np.testing.assert_array_equal(replay.means, cut.means)
    np.testing.assert_allclose([frame["residual"] for frame in budget.frames], 0., atol=5e-10)
    assert sum(f["drift"][0, 0] for f in budget.frames) < 0.

    hydro = run_cut_plume(flow, geometry, [((1.5, 1.5, .3), clock, 30.)],
                          **settings, source_volume_m3_kg=.4, thermal_expansion_pressure_pa=101325.,
                          thermal_expansion_interval_s=.1, buoyancy_pressure_interval_s=.1,
                          regional_budget=budget)
    terms = np.array([f["carrier_terms"] for f in budget.frames[-len(hydro.means):]])
    surface_flux = np.array([f["advection"] for f in budget.frames[-len(hydro.means):]])
    np.testing.assert_allclose(terms.sum(axis=1), surface_flux, atol=2e-12, rtol=1e-12)
    assert np.all(np.any(terms != 0., axis=(0, 2, 3, 4, 5)))

    still = project_cut_flow(network, np.zeros_like(background), np.zeros_like(background))
    switched = run_cut_plume(flow, geometry, [((1.5, 1.5, .3), clock, 30.)],
                              **settings, carrier_schedule=((.43, still),), regional_budget=budget)
    np.testing.assert_allclose([frame["residual"] for frame in budget.frames], 0., atol=5e-10)
    assert not np.allclose(switched.means[-1], cut.means[-1])

    updates = []

    def update(time, density, cold):
        updates.append((time, density.copy(), cold.copy()))
        return still

    dynamic = run_cut_plume(flow, geometry, [((1.5, 1.5, .3), clock, 30.)],
                            **settings, carrier_update=update, carrier_update_interval_s=.43)
    # A second refresh returns the same carrier and splits one time step.
    np.testing.assert_allclose([t for t, _, _ in updates], [.43, .86])
    assert updates[0][1].sum() > 0.
    assert updates[0][2].sum() > 0.
    scheduled = run_cut_plume(flow, geometry, [((1.5, 1.5, .3), clock, 30.)],
                              **settings, carrier_schedule=((.43, still), (.86, still)))
    np.testing.assert_array_equal(dynamic.means, scheduled.means)
    residual = dynamic.emitted - dynamic.retained - dynamic.exited
    np.testing.assert_allclose(residual[:2], [0., dynamic.ground_heat_j], atol=1.e-8)
    with pytest.raises(ValueError, match="no scheduled carrier"):
        run_cut_plume(flow, geometry, [((1.5, 1.5, .3), clock, 30.)],
                      **settings, carrier_schedule=((.43, still),), carrier_update=update)


def test_source_pressure_displacement_closes_volumetric_budget():
    grid = CartesianGrid((4, 4, 2), (1., 1., .6))
    shallow_wall = rasterize_prisms(grid, boxes=[(.3, 0., .2, 4., .6)])
    separated = build_cut_network(grid, shallow_wall)
    source = np.zeros(len(separated.parent))
    source[separated.node_at((.1, .5, .3))] = .2
    delta = project_cut_source_expansion(separated, source)
    pressure = prepare_cut_source_expansion(separated, structured_preconditioner=True, allow_signed=True)
    accelerated = pressure(source)
    np.testing.assert_allclose(accelerated.interior_m3_s, delta.interior_m3_s, atol=1e-10, rtol=0.)
    np.testing.assert_allclose(accelerated.boundary_out_m3_s, delta.boundary_out_m3_s, atol=1e-10, rtol=0.)
    vertical = separated.link_axes == 2
    raw = .01 * separated.link_area_m2[vertical]
    reference = project_cut_vertical_drift(
        separated, raw, prepare_cut_source_expansion(separated, allow_signed=True),
    )
    projected = project_cut_vertical_drift(separated, raw, pressure)
    np.testing.assert_allclose(projected.interior_m3_s, reference.interior_m3_s, atol=1e-10, rtol=0.)
    np.testing.assert_allclose(projected.imbalance(), 0., atol=1e-10, rtol=0.)
    np.testing.assert_allclose(delta.imbalance(), source, atol=1e-10)
    np.testing.assert_allclose(delta.boundary_out_m3_s.sum(), source.sum(), atol=1e-10)
    blocked = (separated.boundary_axes != 0) | (separated.boundary_side < 0.)
    np.testing.assert_array_equal(delta.boundary_out_m3_s[blocked], 0.)

    full_wall = rasterize_prisms(grid, boxes=[(.3, 0., .2, 4., 1.2)])
    separated = build_cut_network(grid, full_wall)
    source = np.zeros(len(separated.parent))
    source[separated.node_at((.1, .5, .3))] = .2
    with pytest.raises(ValueError, match="no pressure outlet"):
        project_cut_source_expansion(separated, source)


def test_source_displacement_follows_the_cells_when_total_rate_is_constant(monkeypatch):
    grid = CartesianGrid((4, 3, 2), (1., 1., .6))
    geometry = rasterize_prisms(grid)
    network = build_cut_network(grid, geometry)
    still = np.zeros((*geometry.solid.shape, 3))
    flow = project_cut_flow(network, still, still)
    emitters = [(1.5, .5, .3), (2.5, 2.5, .3)]
    times = (0., .2, .4)
    rates = [(.08, 0.), (0., .08)]
    projection = prepare_cut_source_expansion(network)
    forced = []

    def record_expansion(*args, **kwargs):
        def project(rate):
            perturbation = projection(rate)
            np.testing.assert_allclose(perturbation.imbalance(), rate, atol=1e-12)
            forced.append(rate.copy())
            return perturbation
        return project

    def diagnose(mass, cold):
        return None, np.full_like(mass, 288.), np.full_like(mass, 1.2)

    monkeypatch.setattr("swiftflow_dispersion.cut_plume.prepare_cut_source_expansion", record_expansion)
    emitter_region = network.parent == network.parent[network.node_at(emitters[1])]
    budget = CutPlumeBudget(network, [emitter_region, np.ones(len(network.parent), dtype=bool)])
    result = run_cut_plume(
        flow, geometry, [(p, ReleaseHistory(times, r), 30.) for p, r in zip(emitters, rates, strict=True)],
        diagnose=diagnose, ambient_density_kg_m3=1.2, ambient_temperature_k=288.,
        coupling=PlumeCoupling(0., 288., .75, buoyancy_model="mixture_inertia"),
        duration_s=.6, output_interval_s=.2, max_step_s=.04, source_volume_m3_kg=.4,
        regional_budget=budget,
    )
    expected = np.zeros((2, len(network.parent)))
    for index, point in enumerate(emitters):
        expected[index, network.node_at(point)] = .08 * .4
    np.testing.assert_array_equal(forced, expected)
    np.testing.assert_allclose([frame["residual"] for frame in budget.frames], 0., atol=1e-10)
    terms = np.array([frame["carrier_terms"] for frame in budget.frames])
    np.testing.assert_allclose(terms[-1, 1], 0., atol=0.)
    assert np.any(terms[1, 1] != 0.)
    np.testing.assert_allclose(result.emitted[:2], (result.retained + result.exited)[:2], atol=1e-9)


@pytest.mark.parametrize("outlet_axis", (0, 1))
@pytest.mark.parametrize("outlet_side", (-1, 1))
def test_rectangular_pressure_solver_resolves_local_volume_at_selected_outlet(outlet_axis, outlet_side):
    grid = CartesianGrid((5, 3, 2), (.4, .5, .7))
    net = build_cut_network(grid, rasterize_prisms(grid))
    source = np.zeros(len(net.parent))
    source[[1, 19, 23]] = (.01, .02, .03)
    correction = project_cut_source_expansion(net, source, outlet_axis=outlet_axis, outlet_side=outlet_side)
    np.testing.assert_allclose(correction.imbalance(), source, atol=1e-13, rtol=0.)
    assert correction.boundary_out_m3_s.sum() == pytest.approx(.06, abs=1e-13)
    sealed = (net.boundary_side != outlet_side) | (net.boundary_axes != outlet_axis)
    np.testing.assert_array_equal(correction.boundary_out_m3_s[sealed], 0.)


@pytest.mark.parametrize("transport_flux", ("upwind", "exponential"))
def test_thermal_expansion_lag_closes_volume_and_keeps_tracer_and_energy_balances(transport_flux):
    grid = CartesianGrid((3, 3, 4), (1., 1., .6))
    geometry = rasterize_prisms(grid)
    network = build_cut_network(grid, geometry)
    background = np.zeros((*geometry.solid.shape, 3))
    background[..., 0] = .5
    flow = project_cut_flow(network, background, background)

    def diagnose(mass, cold):
        return None, np.full_like(mass, 212.), np.full_like(mass, .95)

    _, _, i = np.unravel_index(network.parent, grid.cells[::-1])
    budget = CutPlumeBudget(network, [i >= 1])
    result = run_cut_plume(
        flow, geometry, [((1.5, 1.5, .3), ReleaseHistory((0., .2), (.05,)), 30.)],
        diagnose=diagnose, ambient_density_kg_m3=1.2, ambient_temperature_k=288.,
        coupling=PlumeCoupling(20., 288., .75, buoyancy_model="mixture_inertia"),
        duration_s=.57, output_interval_s=.2, max_step_s=.03, source_volume_m3_kg=.9,
        thermal_expansion_pressure_pa=78630., thermal_expansion_interval_s=.1,
        transport_flux=transport_flux, diffusivity_xyz_m2_s=(.05, .05, .05), regional_budget=budget,
    )
    np.testing.assert_allclose([frame["residual"] for frame in budget.frames], 0., atol=5e-10)
    assert np.nanmin(result.means) >= 0.
    heat_volume = result.thermal_expansion
    assert heat_volume.solves == 5 and heat_volume.pending_m3 > 0.
    assert 0. < heat_volume.released_at_outlet_m3 < heat_volume.generated_m3
    assert heat_volume.released_at_outlet_m3 + heat_volume.pending_m3 == pytest.approx(
        heat_volume.generated_m3, abs=1e-13)
    residual = result.emitted - result.retained - result.exited
    np.testing.assert_allclose(residual[:2], [0., result.ground_heat_j], atol=1e-8)
    assert abs(result.vertical_impulse.balance_error_ns) < 1e-10


def test_buoyancy_pressure_retains_the_solenoidal_fraction_of_a_vertical_mode():
    grid = CartesianGrid((9, 3, 7), (1.4, 1., .7))
    net = build_cut_network(grid, rasterize_prisms(grid))
    vertical = net.link_axes == 2
    dx, _, dz = grid.spacing_m
    nz, _, nx = grid.cells[::-1]
    lower = net.parent[net.link_ends[vertical, 0]]
    z, _, x = np.unravel_index(lower, grid.cells[::-1])
    kx, kz = 2.5*np.pi/nx, 2*np.pi/nz
    raw = net.link_area_m2[vertical]*np.cos(kx*(x+.5))*np.sin(kz*(z+1.))
    pressure = prepare_cut_source_expansion(net, allow_signed=True)
    field = project_cut_vertical_drift(net, raw, pressure)
    lx, lz = 4.*(np.sin(kx/2.)/dx)**2, 4.*(np.sin(kz/2.)/dz)**2
    np.testing.assert_allclose(field.interior_m3_s[vertical], raw*lx/(lx+lz), atol=1e-13)
    np.testing.assert_allclose(field.imbalance(), 0., atol=1e-13)
    assert np.max(abs(field.interior_m3_s[net.link_axes==0])) > 0.


def test_neutral_density_produces_no_buoyancy_pressure_field():
    grid = CartesianGrid((3, 3, 4), (1., 1., .6))
    geometry = rasterize_prisms(grid)
    network = build_cut_network(grid, geometry)
    background = np.zeros((*geometry.solid.shape, 3))
    flow = project_cut_flow(network, background, background)

    def diagnose(mass, cold):
        return None, np.full_like(mass, 288.), np.full_like(mass, 1.2)

    settings = dict(diagnose=diagnose, ambient_density_kg_m3=1.2, ambient_temperature_k=288.,
                    coupling=PlumeCoupling(buoyancy_length_m=.75, buoyancy_model="mixture_inertia"),
                    duration_s=1., output_interval_s=.2, max_step_s=.05,
                    diffusivity_xyz_m2_s=(.03, .03, .03))
    sources = [((1.5, 1.5, .3), ReleaseHistory((0., .4), (.05,)), 288.)]
    control = run_cut_plume(flow, geometry, sources, **settings)
    candidate = run_cut_plume(flow, geometry, sources, **settings, buoyancy_pressure_interval_s=.2)
    assert candidate.buoyancy_pressure.solves == 0
    np.testing.assert_allclose(candidate.means, control.means, rtol=1e-7, atol=1e-10)



def test_box_source_respects_cut_wall_and_conserves_mass_and_enthalpy():
    grid = CartesianGrid((2, 2, 2), (1., 1., 1.))
    geometry = rasterize_prisms(grid, boxes=[(.3, 0., .2, 2., 1.)])
    network = build_cut_network(grid, geometry)
    source = VaporSourceBox((.55, .5, .2), (.75, 1.5, .8))
    weights = cut_box_source_weights(network, source)
    expected = {network.node_at((.65, y, .5)): .5 for y in (.75, 1.25)}
    assert dict(weights) == pytest.approx(expected)
    with pytest.raises(ValueError, match="solid cut volume"):
        cut_box_source_weights(network, VaporSourceBox((.2, .5, .2), (.75, 1.5, .8)))

    zero_wind = np.zeros((*geometry.solid.shape, 3))
    flow = project_cut_flow(network, zero_wind, zero_wind)
    history = ReleaseHistory((0., 1.), (.2,))
    result = run_cut_plume(flow, geometry, [(source, history, 100.)],
                           diagnose=lambda mass, cold: (None, np.full_like(mass, 100.), np.ones_like(mass)),
                           ambient_density_kg_m3=1., ambient_temperature_k=200.,
                           coupling=PlumeCoupling(buoyancy_length_m=1., buoyancy_model="mixture_inertia"),
                           duration_s=1., output_interval_s=.5, max_step_s=.25)
    assert result.emitted[0] == pytest.approx(.2)
    assert result.emitted[1] == pytest.approx(.2 * 100. * CP_H2)
    np.testing.assert_allclose(result.retained, result.emitted)


def test_binary_cut_mask_has_blocked_faces_and_supports_point_sources():
    grid = CartesianGrid((3, 1, 1), (1., 1., 1.))
    solid = np.array([[[False, True, False]]])
    geometry = binary_cut_geometry(grid, solid)
    network = build_cut_network(grid, geometry)
    np.testing.assert_array_equal(geometry.open_xyz[0], [[[1., 0., 0., 1.]]])
    assert network.node_at((.5, .5, .5)) == 0
    with pytest.raises(ValueError, match="no connected fluid"):
        network.node_at((1.5, .5, .5))

def test_compiled_cut_exchange_matches_conservative_reference():
    pytest.importorskip("numba")
    from swiftflow_dispersion.cut_transport import cut_exchange_operator

    grid = CartesianGrid((3, 3, 2), (.4, .5, .6))
    geometry = rasterize_prisms(grid, boxes=[(.55, .5, .1, .5, .6)])
    network = build_cut_network(grid, geometry)
    wind = np.broadcast_to((.6, -.2, 0.), (*geometry.solid.shape, 3))
    flow = project_cut_flow(network, wind, wind)
    regular, outward = cut_exchange_operator(flow, (.05, .01, .03))
    compiled, compiled_outward = cut_exchange_operator(flow, (.05, .01, .03), compile_flux=True)
    assert compiled_outward == outward
    mass = np.zeros((len(network.parent), 3))
    mass[0] = (.2, 100., -3.)
    mass[1, 1] = 5.
    mass[3, 2] = 1.
    for state in (mass[:, 0].copy(), mass, mass.astype(np.float32), mass.astype(int)):
        dt = .7 / outward
        computed, escaped = compiled(state, dt)
        expected, expected_escaped = regular(state, dt)
        np.testing.assert_allclose(computed, expected, rtol=1.e-13, atol=1.e-14)
        np.testing.assert_allclose(escaped, expected_escaped, rtol=1.e-13, atol=1.e-14)
        np.testing.assert_allclose(computed.sum(axis=0) + escaped, state.sum(axis=0, dtype=float), atol=1.e-13)
