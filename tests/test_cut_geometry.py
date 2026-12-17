"""Analytical checks for clipped obstacle geometry."""

import numpy as np
import pytest

from swiftflow_dispersion.cut_geometry import rasterize_prisms
from swiftflow_dispersion.cut_transport import (
    build_cut_network, cut_exchange_operator, prepare_cut_projection, project_cut_flow, run_cut_tracer, steady_cut_tracer,
)
from swiftflow_dispersion.prism_wake import _horseshoe_velocities, _tip_vortex_velocities, seed_prism_wakes
from swiftflow_dispersion.transport import CartesianGrid, ReleaseHistory, face_transport_operator, run_face_wind
from swiftflow_dispersion.wind import FaceWind, divergence, project_wind

pytest.importorskip("shapely")


def test_overlapping_obstacles_are_not_counted_twice():
    grid = CartesianGrid((3, 2, 2), (1., 1., 1.))
    cut = rasterize_prisms(grid, boxes=[(.5, 0., 1., 1., .5), (1., 0., 1., 1., 1.5)])
    np.testing.assert_allclose(cut.fluid_fraction[:, 0], [[.75, 0., 1.], [1., .5, 1.]])
    np.testing.assert_allclose(cut.open_xyz[0][:, 0], [[1., 0., 0., 1.], [1., .5, .5, 1.]])
    np.testing.assert_allclose(cut.open_xyz[2][:, 0], [[.5, 0., 1.], [1., 0., 1.], [1., 1., 1.]])


def test_oblique_barrier_preserves_volume_and_open_cross_section():
    grid = CartesianGrid((2, 2, 2), (1., 1., 1.))
    prism = dict(footprint_xy_m=[(0., .125), (.125, 0.), (2., 1.875), (1.875, 2.)], z_bounds_m=[0., 1.5])
    cut = rasterize_prisms(grid, [prism])
    np.testing.assert_allclose(np.sum(1. - cut.fluid_fraction), (15. / 32.) * 1.5)
    np.testing.assert_allclose(cut.open_xyz[0][:, :, 1], [[.875, .875], [.9375, .9375]])


def test_thin_barrier_inside_a_cell_flags_separate_regions():
    grid = CartesianGrid((2, 2, 1), (1., 1., 1.))
    cut = rasterize_prisms(grid, boxes=[(.3, 0., .02, 2., 1.)])
    np.testing.assert_array_equal(cut.split_cells[0], [[True, False], [True, False]])
    np.testing.assert_allclose(cut.fluid_fraction[0, :, 0], .98)


def test_aperture_projection_and_cut_volume_scalar_transport_share_geometry():
    grid = CartesianGrid((6, 5, 2), (1., 1., 1.))
    cut = rasterize_prisms(grid, boxes=[(1.8, 2.2, .4, .6, 1.4)])
    solid = cut.solid
    ambient = np.zeros((*solid.shape, 3))
    ambient[..., 0] = 1.
    wind = project_wind(grid, solid, ambient, ambient, geometry=cut)
    np.testing.assert_allclose(divergence(wind, grid.spacing_m), 0., atol=1e-8)
    assert cut.open_xyz[0][0, 2, 2] == pytest.approx(.4)
    np.testing.assert_array_equal(wind.u[..., 0], ambient[..., 0, 0])
    result = run_face_wind(grid, wind, solid, source_cell_xyz=(1, 2, 0), duration_s=2.,
                           output_interval_s=1., max_step_s=.1, rate_kg_s=.1, release_end_s=1.)
    assert result.concentration_kg_m3.max() > 0.
    assert result.concentration_kg_m3.min() >= 0.
    assert abs(result.balance_error_kg) < 1e-12


def test_uniform_concentration_has_zero_cut_cell_diffusion_flux():
    grid = CartesianGrid((6, 5, 2), (1., 1., 1.))
    cut = rasterize_prisms(grid, boxes=[(1.8, 2.2, .4, .6, 1.4)])
    wind = FaceWind(*(np.zeros_like(opening) for opening in cut.open_xyz), geometry=cut)
    advance, rate = face_transport_operator(grid, wind, cut.solid, (.1, .2, .2))
    mass = 3. * cut.fluid_fraction
    updated, exited = advance(mass, .7 / rate)
    np.testing.assert_allclose(updated, mass, atol=1e-14)
    assert exited == 0.


def test_steady_cut_tracer_exponential_flux_matches_fitted_conductance():
    grid = CartesianGrid((4, 1, 1), (1., 1., 1.))
    geometry = rasterize_prisms(grid)
    network = build_cut_network(grid, geometry)
    boundary = np.zeros((*geometry.solid.shape, 3))
    boundary[..., 0] = 1.
    flow = project_cut_flow(network, boundary, boundary)
    source = np.zeros(len(network.parent))
    source[network.node_at((1.5, .5, .5))] = 1.
    g = .2
    upwind, _ = steady_cut_tracer(flow, source, (g, g, g))
    fitted, exited = steady_cut_tracer(flow, source, (g, g, g), transport_flux="exponential")
    expected, _ = steady_cut_tracer(
        flow, source, face_conductance=np.full(len(flow.interior_m3_s), 1./np.expm1(1./g))
    )
    custom, _ = steady_cut_tracer(
        flow, source, face_conductance=np.full(len(flow.interior_m3_s), g), transport_flux="exponential"
    )
    np.testing.assert_allclose(fitted, expected, atol=1e-14, rtol=0.)
    np.testing.assert_array_equal(custom, fitted)
    assert fitted[0] < upwind[0]
    assert exited == pytest.approx(source.sum())
    with pytest.raises(ValueError, match="transport flux"):
        steady_cut_tracer(flow, source, transport_flux="unknown")


def test_thin_wall_keeps_independent_wind_and_tracer_paths_inside_cells():
    grid = CartesianGrid((2, 4, 1), (1., 1., 1.))
    cut = rasterize_prisms(grid, boxes=[(.30, 0., .02, 4., 1.)])
    network = build_cut_network(grid, cut)
    np.testing.assert_allclose(sum(network.volume_m3), 8. - .02 * 4.)
    assert network.node_at((.1, .5, .5)) != network.node_at((.7, .5, .5))
    with pytest.raises(ValueError, match="solid"):
        network.node_at((.31, .5, .5))
    boundary = np.zeros((*cut.solid.shape, 3))
    boundary[..., 1] = .8
    seed = boundary.copy()
    seed[:, 1] *= .3
    flow = project_cut_flow(network, seed, boundary)
    np.testing.assert_allclose(flow.imbalance(), 0., atol=1e-10)
    advance, maximum = cut_exchange_operator(flow, (.1, .1, .1))
    mass = np.zeros(len(network.parent))
    mass[network.node_at((.1, .5, .5))] = 1.
    cached = project_cut_flow(network, seed, boundary, plan=prepare_cut_projection(network))
    np.testing.assert_array_equal(cached.interior_m3_s, flow.interior_m3_s)
    steady, outlet = steady_cut_tracer(cached, mass, (.1, .1, .1))
    np.testing.assert_allclose(outlet, 1.)
    assert all(steady[network.node_at((.7, y + .5, .5))] == 0. for y in range(4))
    lost = 0.
    for _ in range(30):
        mass, exited = advance(mass, .8 / maximum)
        lost += exited
    np.testing.assert_allclose(mass.sum() + lost, 1.)
    assert all(mass[network.node_at((.7, y + .5, .5))] == 0. for y in range(4))
    periods = [(.49, flow, (.1, .1, .1)), (2., cached, (.2, .1, .1))]
    release = [((.1, .5, .5), ReleaseHistory((.03, 1.31), (.8,)))]
    settings = dict(duration_s=2., output_interval_s=.5, max_step_s=.3,
                    receptors_xyz_m=[(.1,.5,.5), (.7,.5,.5)])
    full = run_cut_tracer(periods, release, **settings)
    sensors = run_cut_tracer(periods, release, **settings, export_field=False)
    np.testing.assert_array_equal(full.receptor_kg_m3, sensors.receptor_kg_m3)
    assert np.max(full.receptor_kg_m3[:, 0]) > 0.
    np.testing.assert_array_equal(full.receptor_kg_m3[:, 1], 0.)
    np.testing.assert_allclose(full.emitted_kg, (.8 * 1.28))
    assert abs(full.balance_error_kg) < 1e-12


def test_large_steady_tracer_preserves_small_source_normalization():
    grid = CartesianGrid((12000, 1, 1), (1., 1., 1.))
    network = build_cut_network(grid, rasterize_prisms(grid))
    ambient = np.zeros((*grid.cells[::-1], 3))
    ambient[..., 0] = 2.
    flow = project_cut_flow(network, ambient, ambient)
    source = np.zeros(len(network.parent))
    source[0] = 1e-17

    concentration, outflow = steady_cut_tracer(flow, source)

    np.testing.assert_allclose(concentration / source[0], .5, atol=0., rtol=1e-9)
    assert outflow / source[0] == pytest.approx(1., rel=1e-9)


def test_elevated_plate_keeps_under_and_above_part_of_one_cell_separate():
    grid = CartesianGrid((1, 1, 1), (1., 1., 1.))
    prism = dict(footprint_xy_m=[(0., 0.), (1., 0.), (1., 1.), (0., 1.)], z_bounds_m=[.3, .4])
    cut = rasterize_prisms(grid, [prism])
    net = build_cut_network(grid, cut)
    assert net.node_at((.5, .5, .2)) != net.node_at((.5, .5, .8))
    np.testing.assert_allclose(net.volume_m3, [.3, .6])
    assert len(net.link_ends) == 0


def test_channel_resistance_requires_overlapping_shelter_and_reduces_crosswind():
    grid = CartesianGrid((8, 6, 2), (1., 1., 1.))
    ambient = np.zeros((*grid.cells[::-1], 3))
    ambient[..., :2] = (1., 1.)
    direction = (1., 1., 0.)
    walls = [
        dict(footprint_xy_m=[(1., y), (7., y), (7., y + .2), (1., y + .2)],
             z_bounds_m=[0., 1.])
        for y in (1., 4.)
    ]
    single, _ = seed_prism_wakes(grid, ambient, direction, walls[:1])
    single_option, _ = seed_prism_wakes(grid, ambient, direction, walls[:1], channel_resistance=True)
    np.testing.assert_array_equal(single, single_option)
    base, mixing = seed_prism_wakes(grid, ambient, direction, walls)
    adjusted, adjusted_mixing = seed_prism_wakes(grid, ambient, direction, walls, channel_resistance=True)
    np.testing.assert_array_equal(base[..., 0], adjusted[..., 0])
    np.testing.assert_array_equal(mixing, adjusted_mixing)
    assert adjusted[0, 2, 3, 1] < base[0, 2, 3, 1]


def test_recirculation_depth_moves_the_roll_without_changing_diffusivity():
    grid = CartesianGrid((12, 8, 8), (.25, .25, .25))
    ambient = np.zeros((*grid.cells[::-1], 3))
    ambient[..., 0] = 1.
    prism = dict(footprint_xy_m=[(.5, .5), (1., .5), (1., 1.5), (.5, 1.5)],
                 z_bounds_m=(0., 1.))
    original, diffusivity = seed_prism_wakes(grid, ambient, (1., 0., 0.), [prism])
    shallow, shallow_diffusivity = seed_prism_wakes(
        grid, ambient, (1., 0., 0.), [prism], recirculation_depth_ratio=.25)
    above_roll = grid.centers_xyz_m[2] >= .75
    assert np.any(original[above_roll, ..., 2] != 0.)
    np.testing.assert_array_equal(shallow[above_roll, ..., 2], 0.)
    np.testing.assert_array_equal(shallow_diffusivity, diffusivity)


def test_tip_vortex_pair_is_wall_tangent_and_transversely_solenoidal():
    y = np.array([-.6, 0., .6])

    def velocities(y, z):
        return _tip_vortex_velocities(1., y, z, 1., .5, 1., 1.)

    side, vertical = velocities(y, .6)
    np.testing.assert_allclose(side, -side[::-1])
    np.testing.assert_allclose(vertical, vertical[::-1])
    assert vertical[1] < 0.
    np.testing.assert_array_equal(velocities(y, 0.)[1], 0.)
    step = 1e-5
    div = ((velocities(y + step, .6)[0] - velocities(y - step, .6)[0])
           + (velocities(y, .6 + step)[1] - velocities(y, .6 - step)[1])) / (2.*step)
    np.testing.assert_allclose(div, 0., atol=1e-9)


def test_horseshoe_streamfunction_is_wall_tangent_and_transversely_solenoidal():
    y = np.array([-.7, -.4, 0., .4, .7])

    def velocities(y, z):
        return _horseshoe_velocities(1., y, z, 1., .5, 1., .14)

    side, vertical = velocities(y, .12)
    np.testing.assert_allclose(side, -side[::-1])
    np.testing.assert_allclose(vertical, vertical[::-1])
    np.testing.assert_array_equal(velocities(y, 0.), 0.)
    step = 1e-5
    div = ((velocities(y + step, .12)[0] - velocities(y - step, .12)[0])
           + (velocities(y, .12 + step)[1] - velocities(y, .12 - step)[1])) / (2.*step)
    np.testing.assert_allclose(div, 0., atol=1e-8)
