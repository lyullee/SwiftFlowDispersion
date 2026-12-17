import numpy as np

from swiftflow_dispersion.jet import JetSection, integrate_gas_jet
from swiftflow_dispersion.jet_edge import reconstruct_edge
from swiftflow_dispersion.jet_radial import CoupledDryJetSection, GaussianDryJetSection, reconstruct_radial_zones
from swiftflow_dispersion.jet_receptors import combine_jet_probe, combine_jet_probe_pair, jet_probe_hits
from swiftflow_dispersion.jet_wall import above_wall_moments, exposed_perimeter_ratio, wall_radius
from swiftflow_dispersion.moisture import CP_AIR, CP_H2, JetMoistAir


def test_jet_probe_samples_only_between_nozzle_and_handoff():
    sections = (
        JetSection((0., 1., 1.), 0., .1, 100., 90., vapor_mass_fraction=.2),
        JetSection((2., 1., 1.), .2, .5, 20., 210., vapor_mass_fraction=.8),
    )
    hits = jet_probe_hits(sections, [(1., 1.2, 1.), (1., 1.4, 1.), (2.1, 1., 1.)])
    np.testing.assert_allclose(hits[0], [.1, 60.])
    assert hits[1:] == [None, None]
    thermal = jet_probe_hits(sections, [(1., 1.2, 1.), (1., 1.4, 1.)], include_temperature=True)
    np.testing.assert_allclose(thermal[0], [.1, 60., 150.])
    assert thermal[1] is None
    phase = jet_probe_hits(sections, [(1., 1.2, 1.), (1., 1.4, 1.)], include_temperature=True,
                           include_radial_weight=True, include_vapor_mass_fraction=True)
    np.testing.assert_allclose(phase[0], [.1, 60., 150., 5./9., .5])
    assert phase[1] is None


def test_entrainment_heating_accounts_for_kinetic_power_lost_to_mixing():
    mass_rate, source_speed, inlet, ambient = .004, 400., 50., 293.15
    air_speed = 2.
    inputs = ((0., 0., 1.), (0., 0., 1.), mass_rate, source_speed, inlet, ambient, 101325.,
              (0., 0., air_speed), .18)
    for weather in (None, [(1., (0., 0., air_speed))]):
        section = integrate_gas_jet(*inputs, entrainment_coefficient=.075, weather_in_flight=weather,
                                    entrainment_heating=True)
        air = section.entrained_air_kg_s
        sensible = (mass_rate * CP_H2 * (section.temperature_k - inlet)
                    + air * CP_AIR * (section.temperature_k - ambient))
        kinetic = (.5 * (mass_rate * source_speed**2 + air * air_speed**2)
                   - .5 * (mass_rate + air) * section.speed_m_s**2)
        np.testing.assert_allclose([sensible, section.entrainment_heat_w], kinetic, rtol=1e-6)


def test_coupled_dry_section_preserves_mass_momentum_and_sensible_energy():
    from scipy.integrate import quad_vec
    from swiftflow_dispersion.moisture import CP_AIR, CP_H2

    hydrogen, air, speed, bulk, ambient, pressure = .001, .017, 45., 160., 293.15, 101325.
    sensible = (hydrogen * CP_H2 + air * CP_AIR) * (ambient - bulk)
    sections = []
    for width in (None, 1.05, 1.71):
        section = CoupledDryJetSection.reconstruct(
            hydrogen, air, speed, bulk, ambient, pressure, scalar_to_velocity_width=1.14,
            thermal_to_velocity_width=width,
        )

        def cylindrical_flux(radius):
            return 2. * np.pi * radius * np.asarray(section.flux_densities(radius))

        totals, _ = quad_vec(cylindrical_flux, 0., 10.*section.velocity_width_m)
        np.testing.assert_allclose(totals, [hydrogen, air, (hydrogen + air) * speed, sensible], rtol=2e-6)
        sections.append(section)

    assert sections[1].sample(0.)[2] < sections[0].sample(0.)[2] < sections[2].sample(0.)[2]
    with np.testing.assert_raises_regex(ValueError, "No bounded dry Gaussian"):
        CoupledDryJetSection.reconstruct(
            .02, .00001, speed, bulk, ambient, pressure, scalar_to_velocity_width=1.14
        )


def test_gaussian_dry_jet_section_closes_fluxes_in_dilute_and_rich_sections():
    radius = .015
    radial = np.linspace(0., 6. * radius, 4097)
    area_weight = 2. * np.pi * radial
    for hydrogen, air in ((.001, .02), (.02, .003), (.01, 0.)):
        section = GaussianDryJetSection(radius, hydrogen, air, 180., 293.15)
        q_h2, q_air, q_heat = section.flux_densities(radial)
        flux = np.trapezoid(np.array([q_h2, q_air, q_heat]) * area_weight, radial, axis=-1)
        expected_heat = (hydrogen * CP_H2 + air * CP_AIR) * (293.15 - 180.)
        np.testing.assert_allclose(flux, [hydrogen, air, expected_heat], rtol=8.e-6, atol=1.e-12)
        moment = np.trapezoid((q_h2 + q_air) * radius**-2 * radial**2 * area_weight, radial)
        np.testing.assert_allclose(moment, .5 * (hydrogen + air), rtol=8.e-6)
        c, t = section.sample(radial)
        assert np.all((c >= 0.) & (c <= 100.))
        assert np.all(np.diff(t) >= -1.e-10)


def test_probe_uses_the_shared_section_in_a_bend():
    sections = (
        JetSection((-1., 0., 1.), 0., .1, 100., 90.),
        JetSection((0., 0., 1.), .2, .1, 40., 150.),
        JetSection((0., 1., 1.), .4, .1, 20., 210.),
    )
    points = [(.06, -.06, 1.), (.15, -.06, 1.), (-1.01, 0., 1.), (0., 1.01, 1.)]
    assert jet_probe_hits(sections, points) == [None] * len(points)
    hits = jet_probe_hits(sections, points, include_temperature=True, join_continuous_sections=True)
    np.testing.assert_allclose(hits[0], [.2, 40., 150.])
    assert hits[1:] == [None, None, None]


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


def test_probe_sweep_keeps_input_priority_and_skips_output_gaps():
    exposures = [(1., 4., 20., 100., .5), (0., 2., 80., 200., .5)]
    bounds = [(0., 1.5), (2.5, 4.)]
    c, temperature = combine_jet_probe_pair(exposures, bounds, [0., 0.], [290., 290.])
    np.testing.assert_allclose(c, [30., 10.])
    np.testing.assert_array_less(temperature, [260., 210.])
    gas_only = [(lo, hi, gas, weight) for lo, hi, gas, _, weight in exposures]
    np.testing.assert_allclose(combine_jet_probe(gas_only, bounds, [0., 0.])[0], c)


def test_premixed_vapor_source_preserves_inlet_state_and_sensible_heat():
    from swiftflow_dispersion.moisture import CP_AIR, CP_H2, M_AIR, M_H2, R

    hydrogen, initial_air = .265, .4461812
    ambient, inlet, pressure = 288.862, 20.0138, 101325.
    mole_rate = hydrogen / M_H2 + initial_air / M_AIR
    area = .0196984
    speed = mole_rate * R * inlet / (pressure * area)
    result = integrate_gas_jet(
        (0., 0., .5), (1., 0., 0.), hydrogen, speed, inlet, ambient,
        pressure, (0., 0., 0.), 1., entrainment_coefficient=.075,
        weather_in_flight=[(20., (0., 0., 0.))], record_sections=True,
        initial_air_to_hydrogen_mass_ratio=initial_air / hydrogen,
    )
    first, last = result.sections[0], result.sections[-1]
    np.testing.assert_allclose([first.temperature_k, first.entrained_air_kg_s, np.pi * first.radius_m**2],
                               [inlet, initial_air, area], rtol=1e-12)
    assert last.temperature_k > inlet and last.entrained_air_kg_s > initial_air
    source_deficit = (hydrogen * CP_H2 + initial_air * CP_AIR) * (ambient - inlet)
    handoff_deficit = hydrogen * CP_H2 * (ambient - result.temperature_k) + result.air_enthalpy_deficit_w
    np.testing.assert_allclose(handoff_deficit, source_deficit, rtol=1e-12)
    np.testing.assert_allclose(result.speed_m_s * (hydrogen + result.entrained_air_kg_s),
                               speed * (hydrogen + initial_air), rtol=1e-12)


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



def test_radial_zones_preserve_sensible_enthalpy_and_resolve_probe_position():
    zones = reconstruct_radial_zones(.2, .003, .7, 170., 20., 288., 101325.)
    core_capacity = zones.core_vapor_share * .2 * CP_H2 + .35 * CP_AIR
    outer_capacity = (1. - zones.core_vapor_share) * .2 * CP_H2 + .35 * CP_AIR
    power = core_capacity * (288. - zones.core_temperature_k) + outer_capacity * (288. - zones.annulus_temperature_k)
    np.testing.assert_allclose(power, (.2 * CP_H2 + .7 * CP_AIR) * (288. - 170.))
    assert 20. <= zones.core_temperature_k < zones.annulus_temperature_k <= 288.
    assert 0. < zones.core_radius_fraction < 1.
    sections = (
        JetSection((0., 0., 1.), 0., 1., 0., radial_zones=zones),
        JetSection((2., 0., 1.), .2, 1., 0., radial_zones=zones),
    )
    outer_r = (1. + zones.core_radius_fraction) * .5
    hits = jet_probe_hits(sections, [(1., 0., 1.), (1., outer_r, 1.)], include_temperature=True)
    np.testing.assert_allclose(hits, [[.1, zones.core_volpct, zones.core_temperature_k],
                                      [.1, zones.annulus_volpct, zones.annulus_temperature_k]])

def test_clipped_wall_section_preserves_area_and_has_continuous_limits():
    from scipy.integrate import quad

    radius = .47
    for gap in (0., .06, .28, radius, 2.*radius):
        opened = wall_radius(radius, gap)
        area_start = max(-gap, -opened)

        def chord(z):
            return 2. * np.sqrt(max(0., opened**2 - z**2))

        area = quad(chord, area_start, opened)[0]
        z1 = quad(lambda z: (z + gap) * chord(z), area_start, opened)[0] / area
        z2 = quad(lambda z: (z + gap)**2 * chord(z), area_start, opened)[0] / area
        np.testing.assert_allclose(area, np.pi * radius**2, rtol=1e-9)
        np.testing.assert_allclose(above_wall_moments(opened, gap, 1.),
                                   [gap + opened, z1, np.sqrt(z2 - z1*z1),
                                    area / (np.pi * opened**2)], rtol=1e-9)
    np.testing.assert_allclose(exposed_perimeter_ratio(radius, 0.), 1. / np.sqrt(2.))
    assert exposed_perimeter_ratio(radius, radius) == 1.

def test_compact_edge_normalizes_hydrogen_and_cold_flux_over_wall_section():
    from scipy.integrate import quad

    hydrogen, air, bulk, ambient, inlet = .23, .4, 32., 285., 20.
    for plane_gap in (0., .36, 1.):
        edge = reconstruct_edge(hydrogen, air, ambient, inlet, bulk, plane_gap)

        def arc(radius):
            if radius <= plane_gap:
                return 2. * np.pi
            return np.pi + 2. * np.arcsin(plane_gap / radius)

        def flux_average(weight):
            area = quad(lambda r: r * arc(r), 0., 1., points=[plane_gap])[0]
            return quad(lambda r: weight(r) * r * arc(r), 0., 1., points=[plane_gap])[0] / area

        def profile(r):
            return (1. - r*r) / edge.mean_shape

        np.testing.assert_allclose(flux_average(profile), 1.)
        np.testing.assert_allclose(flux_average(lambda r: edge.cold_shape_fraction * profile(r)
                                               + edge.cold_uniform_fraction), 1.)
        center_c, center_t = edge.sample(0.)
        edge_c, edge_t = edge.sample(1.)
        assert 0. == edge_c < center_c < 100.
        assert inlet - 1e-12 <= center_t < edge_t <= ambient

def test_exposed_arc_exchange_retains_free_limit_and_masks_buried_arc():
    from swiftflow_dispersion.jet_intake import audit_uniform_arc, log_wind_arc_exchange

    radius = .4
    velocity = np.array((8., 0., 0.))
    stationary = np.zeros(3)
    free, momentum = log_wind_arc_exchange(radius, 1., 1., velocity, stationary, .03, .5)
    np.testing.assert_allclose(free, np.pi * radius * 8.)
    np.testing.assert_array_equal(momentum, 0.)
    attached, _ = log_wind_arc_exchange(radius, 0., 1., velocity, stationary, .03, .5)
    np.testing.assert_allclose(attached.sum(), np.pi * np.sqrt(2.) * radius * 8.)
    assert 0. < attached[0] < attached[1]
    virtual = audit_uniform_arc(radius, .05, 1., False, False)
    exposed = audit_uniform_arc(radius, .05, 1., False, True)
    assert virtual[2] > 0.
    np.testing.assert_allclose(exposed.sum(), 1.)
    np.testing.assert_allclose(exposed[2], 0., atol=1e-14)

def test_tapered_probe_reaches_grid_at_edge_and_jet_on_axis():
    sections = [JetSection((0., 0., 1.), 0., 1., 50., 120.),
                JetSection((2., 0., 1.), 1., 1., 50., 120.)]
    hits = jet_probe_hits(sections, [(1., 0., 1.), (1., .5, 1.), (1., 1., 1.)],
                         include_temperature=True, include_radial_weight=True)
    for (_, concentration, _, weight), expected in zip(hits, (50., 40., 10.), strict=True):
        merged, _, _ = combine_jet_probe([(0., 1., concentration, weight)], [[0., 1.]], [10.])
        np.testing.assert_allclose(merged, [expected])

def test_smooth_probe_vanishes_at_handoff_and_outer_radius():
    sections = [JetSection((0., 0., 1.), 0., 1., 50., 120.),
                JetSection((2., 0., 1.), 1., 1., 50., 120.)]
    locations = [(1., 0., 1.), (1.5, 0., 1.), (2., 0., 1.), (1., 1., 1.)]
    hits = jet_probe_hits(sections, locations, include_temperature=True, smooth_handoff=True)
    np.testing.assert_array_equal([hit[-1] for hit in hits], [1., .5, 0., 0.])


def test_probe_pair_reuses_weight_and_conserves_molar_sensible_enthalpy():
    from swiftflow_dispersion.moisture import CP_AIR, CP_H2, M_AIR, M_H2

    def cp(concentration):
        x = concentration / 100.
        return x * M_H2 * CP_H2 + (1. - x) * M_AIR * CP_AIR

    exposures = [(0., 1., 60., 120., .75), (0., 1., 30., 90., .2)]
    concentration, temp = combine_jet_probe_pair(exposures, [[0., 1.]], [10.], [290.])
    np.testing.assert_allclose(concentration, [47.5])
    np.testing.assert_allclose(cp(concentration) * temp, .75 * cp(60.) * 120. + .25 * cp(10.) * 290.)
    # No grid value is needed during an entirely occupied time bin.
    c, t = combine_jet_probe_pair([(0., 1., 60., 120., 1.)], [[0., 1.]], [np.nan], [np.nan])
    np.testing.assert_array_equal(c, [60.])
    np.testing.assert_array_equal(t, [120.])


def test_dry_temperature_dependent_enthalpy_conserves_evaporating_jet_balance():
    from pytest import importorskip

    importorskip("CoolProp")
    from scipy.integrate import quad
    from CoolProp.CoolProp import PropsSI

    hydrogen, temperature, ambient, latent = .26, 20., 288., 446_000.
    wind = (2., 1., 0.)
    options = dict(entrainment_coefficient=.075, weather_in_flight=[(20., wind)],
                   initial_vapor_fraction=.10, latent_heat_j_kg=latent, liquid_density_kg_m3=70.,
                   interfacial_drop_diameter_m=.001, entrainment_heating=True)
    inputs = ((0., 0., .75), (1., 0., 0.), hydrogen, 33., temperature, ambient, 101325., wind, 5.)
    control = integrate_gas_jet(*inputs, **options)
    candidate = integrate_gas_jet(*inputs, **options, hydrogen_enthalpy_fluid="Hydrogen")
    assert control.dry_sensible_deficit_w is None
    assert candidate.temperature_k > control.temperature_k
    assert .10 < candidate.vapor_mass_fraction <= 1.
    ideal_deficit, _ = quad(lambda t: PropsSI("CP0MASS", "T|gas", t, "P", 100., "Hydrogen"),
                           temperature, ambient, epsabs=.01)
    evaporated = hydrogen * (candidate.vapor_mass_fraction - .10)
    expected = hydrogen * candidate.vapor_mass_fraction * ideal_deficit + evaporated * latent
    expected -= candidate.entrainment_heat_w
    np.testing.assert_allclose(candidate.dry_sensible_deficit_w, expected, rtol=1e-6)
    np.testing.assert_allclose(candidate.evaporation_power_w, evaporated * latent, rtol=1e-12)



def test_droplet_spectrum_preserves_sauter_diameter_and_liquid_mass():
    from swiftflow_dispersion.jet_droplets import drop_mass_quadrature, polydisperse_evaporated_fraction

    diameter_sq, weights = drop_mass_quadrature(2.)
    np.testing.assert_allclose(weights.sum(), 1., atol=1e-15)
    np.testing.assert_allclose(np.dot(weights, 1. / np.sqrt(diameter_sq)), 1., atol=1e-15)
    exposure = np.r_[1., .9, .5, 0., 1. - diameter_sq[-1]]
    evaporated = [polydisperse_evaporated_fraction(ratio, diameter_sq, weights) for ratio in exposure]
    assert np.all(np.diff(evaporated) >= 0.)
    np.testing.assert_allclose([evaporated[0], evaporated[-1]], [0., 1.], atol=1e-15)

    mono = drop_mass_quadrature(1.)
    np.testing.assert_allclose(polydisperse_evaporated_fraction(.5, *mono), 1. - .5**1.5, atol=1e-15)
