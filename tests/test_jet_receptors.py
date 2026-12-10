import numpy as np

from swiftflow_dispersion.jet import JetSection, integrate_gas_jet
from swiftflow_dispersion.jet_receptors import combine_jet_probe, jet_probe_hits
from swiftflow_dispersion.moisture import CP_H2, JetMoistAir


def test_jet_probe_samples_only_between_nozzle_and_handoff():
    sections = (
        JetSection((0., 1., 1.), 0., .1, 100.),
        JetSection((2., 1., 1.), .2, .5, 20.),
    )
    hits = jet_probe_hits(sections, [(1., 1.2, 1.), (1., 1.4, 1.), (2.1, 1., 1.)])
    np.testing.assert_allclose(hits[0], [.1, 60.])
    assert hits[1:] == [None, None]


def test_ground_projection_does_not_create_an_instantaneous_jet_exposure():
    sections = (
        JetSection((0., 0., .5), 0., .05, 100.),
        JetSection((1., 0., .4), .2, .05, 40.),
        JetSection((1., 0., 0.), .2, .05, 40.),
        JetSection((2., 0., 0.), .4, .06, 20.),
    )
    hits = jet_probe_hits(sections, [(1., 0., .2), (1.5, 0., .025)])
    assert hits[0] is None
    np.testing.assert_allclose(hits[1], [.3, 30.])


def test_jet_probe_uses_exact_time_overlap_without_double_counting():
    result, contribution, coverage = combine_jet_probe(
        [(.5, 1.5, 40.), (1., 2., 70.), (2., 2.5, 10.)],
        [[0., 1.], [1., 2.], [2., 3.]], [10., np.nan, np.nan],
    )
    np.testing.assert_allclose(result, [25., 70., np.nan])
    np.testing.assert_allclose(contribution, [20., 70., 5.])
    np.testing.assert_allclose(coverage, [.5, 1., .5])


def test_flight_sections_preserve_the_handoff_and_dilute_the_jet():
    params = dict(start_xyz_m=(1., 3., 1.), direction_xyz=(1., 0., 0.), hydrogen_kg_s=.02,
                  exit_speed_m_s=25., inlet_temperature_k=150., ambient_temperature_k=285.,
                  ambient_pressure_pa=101325., ambient_velocity_xyz_m_s=(1., 0., 0.), path_limit_m=1.,
                  entrainment_coefficient=.075, weather_in_flight=[(5., (1., 0., 0.))])
    original = integrate_gas_jet(**params)
    profiled = integrate_gas_jet(**params, record_sections=True)
    assert profiled.position_xyz_m == original.position_xyz_m
    assert profiled.travel_time_s == original.travel_time_s
    assert profiled.sections[0].hydrogen_volpct == 100.
    assert 0. < profiled.sections[-1].hydrogen_volpct < 100.


def test_projected_crossflow_increases_entrainment_without_changing_hydrogen_flux():
    params = dict(start_xyz_m=(1., 3., 1.), direction_xyz=(1., 0., 0.), hydrogen_kg_s=.02,
                  exit_speed_m_s=4., inlet_temperature_k=150., ambient_temperature_k=285.,
                  ambient_pressure_pa=101325., ambient_velocity_xyz_m_s=(0., 3., 0.),
                  path_limit_m=.5, entrainment_coefficient=.075)
    for weather in (None, [(5., (0., 3., 0.))]):
        base = integrate_gas_jet(**params, weather_in_flight=weather)
        projected = integrate_gas_jet(**params, weather_in_flight=weather,
                                      projected_crossflow_entrainment=True)
        assert projected.hydrogen_kg_s == base.hydrogen_kg_s == .02
        assert projected.entrained_air_kg_s > base.entrained_air_kg_s
        assert projected.position_xyz_m[1] > base.position_xyz_m[1]


def test_height_resolved_crossflow_follows_a_rising_jet():
    wind = (0., 2., 0.)
    params = dict(start_xyz_m=(1., 3., .5), direction_xyz=(1., 0., 1.), hydrogen_kg_s=.02,
                  exit_speed_m_s=8., inlet_temperature_k=150., ambient_temperature_k=285.,
                  ambient_pressure_pa=101325., ambient_velocity_xyz_m_s=wind,
                  path_limit_m=1., entrainment_coefficient=.075, weather_in_flight=[(5., wind)])
    constant = integrate_gas_jet(**params)
    height_resolved = integrate_gas_jet(**params, crossflow_roughness_m=.03)
    assert height_resolved.hydrogen_kg_s == constant.hydrogen_kg_s
    assert height_resolved.position_xyz_m[1] > constant.position_xyz_m[1]


def test_moist_jet_equilibrium_conserves_sensible_and_latent_heat():
    phase = JetMoistAir(290., 101325., .8)
    temperature, _, cold_air, condensate = phase.mix(22., .02, .01, 1., 10.)
    assert 22. < temperature < 273.16
    assert 0. < condensate < .02
    np.testing.assert_allclose(cold_air + 1. - 10., CP_H2 * .01 * (temperature - 22.), rtol=1e-8)


def test_buoyant_ground_contact_can_transfer_to_the_grid_early():
    params = dict(start_xyz_m=(1., 3., .3), direction_xyz=(1., 0., -1.), hydrogen_kg_s=.02,
                  exit_speed_m_s=25., inlet_temperature_k=120., ambient_temperature_k=285.,
                  ambient_pressure_pa=101325., ambient_velocity_xyz_m_s=(0., 0., 0.),
                  path_limit_m=2., entrainment_coefficient=.075, weather_in_flight=[(5., (0., 0., 0.))],
                  integral_buoyancy=True, retain_ground_jet=True)
    baseline = integrate_gas_jet(**params)
    lifted = integrate_gas_jet(**params, handoff_at_neutral_buoyancy=True)
    assert lifted.ground_attached and lifted.handoff_reason == "neutral_buoyancy"
    assert lifted.position_xyz_m[2] == 0.
    assert lifted.path_m < baseline.path_m
    assert lifted.hydrogen_kg_s == baseline.hydrogen_kg_s
