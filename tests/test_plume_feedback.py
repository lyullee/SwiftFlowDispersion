"""Conservation checks for dry cloud heat transfer and signed vertical slip."""

import unittest

import numpy as np

from swiftflow_dispersion import CartesianGrid, ReleaseHistory
from swiftflow_dispersion.plume import (
    GRAVITY, PlumeCoupling, _drift, _implicit_drag_step, _mixture_momentum_step, run_plume,
)
from swiftflow_dispersion.plume_mixing import advance_developing_mixing, advance_vertical_enhancement
from swiftflow_dispersion.transport import face_transport_operator
from swiftflow_dispersion.wind import FaceWind


class PlumeFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.grid = CartesianGrid((1, 1, 4), (1., 1., .5))
        self.wind = FaceWind(np.zeros((4, 1, 2)), np.zeros((4, 2, 1)), np.zeros((5, 1, 1)))
        self.history = ReleaseHistory((0., 1.), (0.1,))
        self.solid = np.zeros((4, 1, 1), dtype=bool)

    def simulate(self, layer, coupling, density, *, compile_flux=False, jet_momentum=None, max_step_s=.05):
        def diagnose(mass, cold):
            return None, np.full_like(mass, 100.), np.full_like(mass, density)

        impulse = (jet_momentum,) if jet_momentum is not None else ()
        return run_plume(
            self.grid, self.wind, self.solid, [((0, 0, layer), self.history, 30., *impulse)],
            diagnose=diagnose, ambient_density_kg_m3=1.2, ambient_temperature_k=290.,
            coupling=coupling, duration_s=2., output_interval_s=1., max_step_s=max_step_s, compile_flux=compile_flux,
        )

    def test_ground_heat_only_removes_cold_content(self):
        passive = self.simulate(0, PlumeCoupling(), density=1.2)
        heated = self.simulate(0, PlumeCoupling(ground_heat_w_m2_k=20.), density=1.2)
        np.testing.assert_array_equal(passive.means[..., 0], heated.means[..., 0])
        self.assertGreater(heated.ground_heat_j, 0.)
        self.assertAlmostEqual(heated.emitted[0], heated.retained[0], places=12)
        self.assertAlmostEqual(heated.emitted[1] - heated.retained[1], heated.ground_heat_j, places=8)
        self.assertTrue((heated.exited == 0.).all())

    def test_ground_heat_mask_selects_horizontal_cells(self):
        grid = CartesianGrid((2, 1, 2), (1., 1., .5))
        wind = FaceWind(np.zeros((2, 1, 3)), np.zeros((2, 2, 2)), np.zeros((3, 1, 2)))
        solid = np.zeros((2, 1, 2), dtype=bool)
        sources = [((i, 0, k), self.history, 30.) for k in range(2) for i in range(2)]

        def diagnose(mass, cold):
            return None, np.full_like(mass, 100.), np.full_like(mass, 1.2)

        for compiled, buoyancy_model in ((True, "terminal"), (True, "mixture_inertia"), (False, "terminal")):
            with self.subTest(compiled=compiled, buoyancy_model=buoyancy_model):
                options = dict(
                    diagnose=diagnose, ambient_density_kg_m3=1.2, ambient_temperature_k=290.,
                    coupling=PlumeCoupling(ground_heat_w_m2_k=20., buoyancy_length_m=.75,
                                           buoyancy_model=buoyancy_model),
                    duration_s=2., output_interval_s=1., max_step_s=.05, compile_flux=compiled,
                )
                full = run_plume(grid, wind, solid, sources, **options)
                local = run_plume(grid, wind, solid, sources, ground_heat_mask=[[True, False]], **options)
                cold = run_plume(grid, wind, solid, sources, ground_heat_mask=[[False, False]], **options)
                np.testing.assert_array_equal(local.means[..., 0], cold.means[..., 0])
                np.testing.assert_array_equal(local.means[:, 0, 0, 0, 1], full.means[:, 0, 0, 0, 1])
                np.testing.assert_array_equal(local.means[:, 0, 0, 1, 1], cold.means[:, 0, 0, 1, 1])
                np.testing.assert_array_equal(local.means[:, 1, ..., 1], cold.means[:, 1, ..., 1])
                self.assertGreater(local.ground_heat_j, 0.)
                self.assertAlmostEqual(local.ground_heat_j * 2., full.ground_heat_j, places=8)
                self.assertAlmostEqual(local.emitted[1] - local.retained[1], local.ground_heat_j, places=8)
                with self.assertRaisesRegex(ValueError, "Ground heat mask"):
                    run_plume(grid, wind, solid, sources, ground_heat_mask=[[True]], **options)

    def test_source_tag_shares_mass_flux_and_does_not_change_feedback(self):
        wind = FaceWind(np.ones((4, 1, 2)), self.wind.v, self.wind.w)
        tagged = ReleaseHistory((0., 1.), (.3,))
        sources = [((0, 0, 0), self.history, 30.), ((0, 0, 0), tagged, 30.)]

        def diagnose(mass, cold):
            return None, np.full_like(mass, 100.), np.full_like(mass, 1.1)

        for compiled in (False, True):
            with self.subTest(compiled=compiled):
                options = dict(
                    diagnose=diagnose, ambient_density_kg_m3=1.2, ambient_temperature_k=290.,
                    coupling=PlumeCoupling(ground_heat_w_m2_k=20., buoyancy_length_m=.75),
                    duration_s=2., output_interval_s=.5, max_step_s=.05, compile_flux=compiled,
                )
                control = run_plume(self.grid, wind, self.solid, sources, **options)
                trace = run_plume(self.grid, wind, self.solid, sources, tagged_source_indices=(1,), **options)
                np.testing.assert_array_equal(trace.means, control.means)
                np.testing.assert_array_equal(trace.emitted, control.emitted)
                np.testing.assert_allclose(trace.tagged_vapor_means, .75 * control.means[..., 0], rtol=1e-7)
                emitted, retained, exited = trace.tagged_vapor_budget_kg
                self.assertAlmostEqual(emitted, tagged.supplied_mass_kg, places=12)
                self.assertGreater(exited, 0.)
                self.assertAlmostEqual(emitted - retained - exited, 0., places=12)
                with self.assertRaisesRegex(ValueError, "out of range"):
                    run_plume(self.grid, wind, self.solid, sources, tagged_source_indices=(2,), **options)

    def test_source_tag_window_partitions_one_history_without_changing_transport(self):
        source = ((0, 0, 0), ReleaseHistory((0., 1.), (.3,)), 30.)

        def diagnose(mass, cold):
            return None, np.full_like(mass, 100.), np.full_like(mass, 1.1)

        for compiled in (False, True):
            with self.subTest(compiled=compiled):
                options = dict(
                    diagnose=diagnose, ambient_density_kg_m3=1.2, ambient_temperature_k=290.,
                    coupling=PlumeCoupling(buoyancy_length_m=.75),
                    duration_s=2., output_interval_s=.5, max_step_s=.05, compile_flux=compiled,
                    center_source_in_step=True, tagged_source_indices=(0,),
                )
                full = run_plume(self.grid, self.wind, self.solid, [source], **options)
                early = run_plume(self.grid, self.wind, self.solid, [source],
                                  tagged_source_window_s=(0., .5), **options)
                late = run_plume(self.grid, self.wind, self.solid, [source],
                                 tagged_source_window_s=(.5, 1.), **options)
                np.testing.assert_array_equal(early.means, full.means)
                np.testing.assert_array_equal(late.means, full.means)
                np.testing.assert_allclose(early.tagged_vapor_means + late.tagged_vapor_means,
                                           full.tagged_vapor_means, rtol=2e-7, atol=1e-9)
                self.assertAlmostEqual(early.tagged_vapor_budget_kg[0], .15, places=12)
                self.assertAlmostEqual(late.tagged_vapor_budget_kg[0], .15, places=12)
                with self.assertRaisesRegex(ValueError, "output clock"):
                    run_plume(self.grid, self.wind, self.solid, [source],
                              tagged_source_window_s=(0., .4), **options)

    def test_retained_air_condensate_changes_buoyancy_and_conserves_species(self):
        settings = PlumeCoupling(buoyancy_length_m=.75, buoyancy_model="mixture_inertia")
        cell = (0, 0, 1)
        n2 = ReleaseHistory((0., 1.), (.24,))
        o2 = ReleaseHistory((0., 1.), (.12,))

        def diagnose(mass, cold):
            return None, np.full_like(mass, 100.), np.full_like(mass, 1.1)

        control = self.simulate(1, settings, density=1.1)
        states = [run_plume(
            self.grid, self.wind, self.solid, [(cell, self.history, 30.)],
            diagnose=diagnose, ambient_density_kg_m3=1.2, ambient_temperature_k=290.,
            coupling=settings, duration_s=2., output_interval_s=1., max_step_s=.05,
            compile_flux=compiled, retained_air_condensate=((cell, n2, o2),),
        ) for compiled in (False, True)]
        for state in states:
            self.assertEqual(control.max_sink_m_s, 0.)
            self.assertLess(state.max_sink_m_s, 0.)
            self.assertGreater(state.means[-1, 0, 0, 0, 0], control.means[-1, 0, 0, 0, 0])
            np.testing.assert_allclose(state.emitted[-2:], [n2.supplied_mass_kg, o2.supplied_mass_kg])
            np.testing.assert_allclose(state.emitted[:2], control.emitted[:2], rtol=1e-14)
            np.testing.assert_allclose(state.retained[[0, 1, 3, 4]], state.emitted[[0, 1, 3, 4]], rtol=1e-13)
            self.assertAlmostEqual(state.vertical_impulse.balance_error_ns, 0., places=12)
        np.testing.assert_allclose(states[0].means, states[1].means, rtol=1e-7, atol=1e-9)

    def test_vertical_enhancement_responds_to_stable_stratification(self):
        state = np.array((2., 8., 0., 0.)).reshape(2, 1, 1, 2)
        rate = np.ones((1, 1, 1))
        density = np.array([1.4, 1.2]).reshape(2, 1, 1)
        calm = advance_vertical_enhancement(state, rate, rate * 0., density, 1.2, .5, .1, True)
        weak = advance_vertical_enhancement(state, rate, rate, density, 1.2, .5, .1, True)
        neutral = advance_vertical_enhancement(state, rate, rate, density, 1.2, .5, .1, False)
        inverted = advance_vertical_enhancement(state, rate, rate, density[::-1], 1.2, .5, .1, True)
        np.testing.assert_array_equal(calm, state)
        np.testing.assert_array_equal(inverted, neutral)
        self.assertGreater(weak[-1, 0, 0, 0], 0.)
        self.assertLess(weak[-1, 0, 0, 0], neutral[-1, 0, 0, 0])
        np.testing.assert_allclose(weak.sum(axis=0), state.sum(axis=0))

    def test_vertical_enhancement_is_positive_and_conservative_with_two_open_faces(self):
        state = np.zeros((4, 1, 1, 3))
        state[1, 0, 0] = (1., 7., -2.)
        rate = np.array([1., 1., 0.]).reshape(3, 1, 1)
        density = np.ones(state.shape[:3])
        result = advance_vertical_enhancement(state, rate, rate, density, 1., .1, 2., True)
        np.testing.assert_array_equal(result[:, 0, 0, 0], [.5, 0., .5, 0.])
        self.assertTrue((result[..., :2] >= 0.).all())
        np.testing.assert_array_equal(result.sum(axis=0), state.sum(axis=0))

    def test_density_limited_mixing_diagnoses_density_without_buoyant_drift(self):
        def diagnose(mass, cold):
            return None, np.full_like(mass, 100.), 1.2 + mass

        solutions = {}
        for variant in ("neutral", "density_limited"):
            solutions[variant] = run_plume(
                self.grid, self.wind, self.solid, [((0, 0, 0), self.history, 30.)],
                diagnose=diagnose, ambient_density_kg_m3=1.2, ambient_temperature_k=290.,
                coupling=PlumeCoupling(), duration_s=2., output_interval_s=1., max_step_s=.05,
                diffusivity_xyz_m2_s=(0., 0., .04), vertical_mixing_enhancement=variant,
            )
            result = solutions[variant]
            np.testing.assert_allclose(result.retained, result.emitted, rtol=1e-13)
            self.assertEqual(result.max_rise_m_s, 0.)
        self.assertLess(solutions["density_limited"].means[-1, 1, 0, 0, 0],
                        solutions["neutral"].means[-1, 1, 0, 0, 0])

    def test_mixing_development_uses_concentration_weighted_depth(self):
        state = np.zeros((5, 1, 2, 3))
        state[2, 0, 0] = (2., 8., 2.)
        state[0, 0, 1] = state[4, 0, 1] = (1., 4., 1.)
        vertical = np.full(state.shape[:3], .03)
        result = advance_developing_mixing(state, vertical[:-1].copy(), vertical,
                                          .1, 2, scale_by_column=True, dz=.5)
        expected_thin = 2. * np.exp(-.03 * .1 / (.5**2 / 12.))
        expected_thick = 2. * np.exp(-.03 * .1 / (.5**2 * (4. + 1. / 12.)))
        np.testing.assert_array_equal(result[..., :2], state[..., :2])
        np.testing.assert_allclose(result[..., 2].sum(axis=(0, 1)), [expected_thin, expected_thick])
        self.assertTrue(np.all(result[..., 2] <= result[..., 0]))

        mature = state.copy()
        mature[..., 2] = 0.
        density = np.linspace(1.3, 1.1, len(state))[:, None, None] * np.ones((1, 1, 2))
        still = np.zeros_like(vertical[:-1])
        stable = advance_developing_mixing(mature, vertical[:-1].copy(), vertical, .1, 2,
                                           scale_by_column=True, dz=.5, density=density, shear_squared=still)
        np.testing.assert_array_equal(stable, mature)
        neutral = advance_developing_mixing(mature, vertical[:-1].copy(), vertical, .1, 2,
                                            scale_by_column=True, dz=.5)
        inverted = advance_developing_mixing(mature, vertical[:-1].copy(), vertical, .1, 2,
                                             scale_by_column=True, dz=.5, density=density[::-1], shear_squared=still)
        np.testing.assert_array_equal(inverted, neutral)
        np.testing.assert_allclose(inverted.sum(axis=(0, 1, 2)), mature.sum(axis=(0, 1, 2)))

    def test_centered_source_partly_advects_in_the_first_step(self):
        grid = CartesianGrid((3, 1, 1), (1., 1., 1.))
        wind = FaceWind(np.full((1, 1, 4), .5), np.zeros((1, 2, 3)), np.zeros((2, 1, 3)))
        solid = np.zeros(grid.cells[::-1], dtype=bool)
        history = ReleaseHistory((0., 1.), (1.,))
        for compiled in (False, True):
            with self.subTest(compiled=compiled):
                output = run_plume(grid, wind, solid, [((0, 0, 0), history, 290.)], diagnose=None,
                                   ambient_density_kg_m3=1.2, ambient_temperature_k=290.,
                                   coupling=PlumeCoupling(), duration_s=1., output_interval_s=1.,
                                   max_step_s=1., compile_flux=compiled, center_source_in_step=True)
                np.testing.assert_array_equal(output.means[0, 0, 0, :, 0], [.375, .125, 0.])
                np.testing.assert_array_equal(output.retained + output.exited, output.emitted)

    def test_signed_slip_conserves_mass_and_respects_closed_faces(self):
        settings = PlumeCoupling(buoyancy_length_m=.75)
        lighter = self.simulate(1, settings, density=.8)
        heavier = self.simulate(1, settings, density=1.4)
        self.assertGreater(lighter.max_rise_m_s, 0.)
        self.assertLess(heavier.max_sink_m_s, 0.)
        self.assertTrue(np.any(lighter.means[-1, 2:, 0, 0, 0] > 0.))
        self.assertGreater(heavier.means[-1, 0, 0, 0, 0], 0.)
        for run in (lighter, heavier):
            np.testing.assert_allclose(run.retained, run.emitted, rtol=1e-13, atol=0.)
            np.testing.assert_array_equal(run.exited, 0.)

        self.solid[2, 0, 0] = True
        blocked = self.simulate(1, settings, density=.8)
        self.assertTrue(np.isnan(blocked.means[:, 2, 0, 0, 0]).all())
        np.testing.assert_array_equal(blocked.means[:, 3, 0, 0, 0], 0.)
        np.testing.assert_allclose(blocked.retained, blocked.emitted, rtol=1e-13, atol=0.)

    def test_compiled_terminal_drift_matches_numpy_at_both_faces(self):
        from swiftflow_dispersion.fast_flux import terminal_vertical_exchange

        rng = np.random.default_rng(23)
        solid = rng.random((8, 5, 6)) < .2
        slip = rng.uniform(-2., 2., solid.shape)
        state = rng.random((*solid.shape, 2))
        state[solid] = 0.
        expected = _drift(state, slip, solid, .15)
        actual = terminal_vertical_exchange(state, slip, solid, .15)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(actual.sum(axis=(0, 1, 2)), state.sum(axis=(0, 1, 2)), rtol=1e-14)

    def test_transient_drag_converges_to_constant_acceleration_solution(self):
        length_m = .75
        gravity = np.array([2., -2.])
        target = np.sign(gravity) * np.sqrt(np.abs(gravity) * length_m) * np.tanh(2 * np.sqrt(np.abs(gravity) / length_m))
        errors = []
        for steps in (20, 40, 80):
            dt = 2. / steps
            velocity = np.zeros(2)
            cumulative_drag = np.zeros(2)
            for _ in range(steps):
                velocity, drag = _implicit_drag_step(velocity, gravity, length_m, dt)
                cumulative_drag += drag
            np.testing.assert_allclose(velocity + cumulative_drag, 2 * gravity, atol=1e-14)
            errors.append(float(np.max(np.abs(target - velocity))))
        self.assertLess(errors[-1], errors[0] / 3)

    def test_transient_slip_and_jet_use_separate_impulse_ledgers(self):
        settings = PlumeCoupling(buoyancy_length_m=.75, buoyancy_model="transient", momentum_decay_s=.5)
        states = [self.simulate(1, settings, density=.8, compile_flux=compiled, jet_momentum=[0., 0., .3])
                  for compiled in (False, True)]
        terminal = self.simulate(1, PlumeCoupling(buoyancy_length_m=.75), density=.8)
        for state in states:
            self.assertGreater(state.vertical_impulse.drag_ns, 0.)
            self.assertAlmostEqual(state.vertical_impulse.balance_error_ns, 0., places=12)
            np.testing.assert_allclose(state.emitted[2:5] - state.retained[2:5] - state.exited[2:5],
                                       state.damped_momentum_ns, atol=1e-14)
            np.testing.assert_allclose(state.retained[:2], state.emitted[:2], rtol=1e-13)
            self.assertLess(state.max_rise_m_s, terminal.max_rise_m_s)
        np.testing.assert_allclose(states[0].means, states[1].means, rtol=1e-7, atol=1e-9)

    def test_time_averaged_jet_drift_agrees_across_backends_and_retains_its_ledger(self):
        settings = PlumeCoupling(momentum_decay_s=.5, time_average_momentum_drift=True)
        states = [self.simulate(1, settings, density=1.2, compile_flux=compiled, jet_momentum=[0., 0., 1.],
                                max_step_s=.25) for compiled in (False, True)]
        baseline = self.simulate(1, PlumeCoupling(momentum_decay_s=.5), density=1.2,
                                 jet_momentum=[0., 0., 1.], max_step_s=.25)
        for state in states:
            np.testing.assert_allclose(state.emitted[2:5] - state.retained[2:5] - state.exited[2:5],
                                       state.damped_momentum_ns, atol=1e-14)
            np.testing.assert_allclose(state.emitted[:2], state.retained[:2], rtol=1e-13)
            self.assertLess(state.means[0, -1, 0, 0, 0], baseline.means[0, -1, 0, 0, 0])
        np.testing.assert_allclose(states[0].means, states[1].means, rtol=1e-7, atol=1e-9)

    def test_time_averaged_drift_weight_scales_the_full_velocity(self):
        from swiftflow_dispersion.fast_flux import momentum_velocity, momentum_velocity_parallel

        state = np.zeros((2, 1, 1, 5))
        state[0, 0, 0, 2:5] = [3., 4., 0.]
        state[1, 0, 0, 2:5] = [1., 0., 0.]
        full, max_full, active_full = momentum_velocity(state, air_kg=1., cap=2.)
        weight = -np.expm1(-1.)
        np.testing.assert_allclose(full[:, 0, 0, 0], [1.2, 1.6, 0.])
        for velocity, peak, active in (momentum_velocity(state, 1., 2., weight),
                                       momentum_velocity_parallel(state, 1., 2., 2, weight)):
            np.testing.assert_allclose(velocity, weight * full, rtol=1e-15)
            self.assertAlmostEqual(peak, weight * max_full)
            np.testing.assert_array_equal(active, active_full)

    def test_mixture_momentum_uses_cell_weight_and_accounts_for_limit(self):
        stored = np.array([5., 0., .1, 0.])
        before = stored.sum()
        slip, drive, drag, limited = _mixture_momentum_step(
            stored, np.array([True, True, False, True]), np.array([.8, 1.4, np.nan]),
            np.array([True, True, False]), 1.2, .5, .75, .05, .5,
        )
        self.assertAlmostEqual(drive, GRAVITY * ((1.2 - .8) + (1.2 - 1.4)) * .5 * .05)
        self.assertGreater(limited, 0.)
        self.assertAlmostEqual(stored.sum(), before + drive - drag - limited)
        self.assertEqual(slip[0], .5)
        self.assertLess(slip[1], 0.)
        self.assertGreater(slip[2], 0.)
        self.assertEqual(slip[3], 0.)

    def test_mixture_buoyancy_does_not_transport_through_solid(self):
        self.solid[2, 0, 0] = True
        settings = PlumeCoupling(buoyancy_length_m=.75, buoyancy_model="mixture_inertia")
        result = self.simulate(1, settings, density=.8)
        self.assertGreater(result.vertical_impulse.buoyancy_ns, 0.)
        self.assertAlmostEqual(result.vertical_impulse.balance_error_ns, 0., places=12)
        self.assertAlmostEqual(float(result.retained[0]), float(result.emitted[0]))
        np.testing.assert_array_equal(result.means[:, 3, 0, 0, 0], 0.)

    def test_parallel_face_loops_preserve_transport_and_closed_faces(self):
        from swiftflow_dispersion.fast_flux import internal_exchange, internal_exchange_parallel

        rng = np.random.default_rng(731)
        grid = CartesianGrid((17, 11, 7), (1., .75, .5))
        nz, ny, nx = grid.cells[::-1]
        wind = FaceWind(rng.normal(size=(nz, ny, nx + 1)), rng.normal(size=(nz, ny + 1, nx)),
                        rng.normal(size=(nz + 1, ny, nx)))
        solid = rng.random((nz, ny, nx)) < .1
        for velocities, axis in zip((wind.u, wind.v, wind.w), (2, 1, 0), strict=True):
            faces = np.moveaxis(velocities, axis, 0)
            blocked = np.moveaxis(solid, axis, 0)
            faces[0][blocked[0]] = 0.
            faces[-1][blocked[-1]] = 0.
            faces[1:-1][blocked[:-1] | blocked[1:]] = 0.
        state = rng.normal(size=(*solid.shape, 6))
        state[solid] = 0.
        serial, _ = face_transport_operator(grid, wind, solid, None, compile_flux=True)
        parallel, _ = face_transport_operator(grid, wind, solid, None, compile_flux=True,
                                              parallel_flux=True)
        expected, loss = serial(state, .025)
        actual, parallel_loss = parallel(state, .025)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(parallel_loss, loss, atol=1e-13, rtol=1e-13)
        np.testing.assert_array_equal(actual[solid], 0.)
        speed = rng.normal(size=solid.shape)
        for axis in range(3):
            with self.subTest(axis=axis):
                expected = internal_exchange(state, speed, solid, .025, axis)
                actual = internal_exchange_parallel(state, speed, solid, .025, axis, band_count=3)
                np.testing.assert_array_equal(actual, expected)

    def test_parallel_damping_and_averaging_keep_the_same_cell_updates(self):
        from swiftflow_dispersion.fast_flux import damp_and_accumulate, damp_and_accumulate_parallel

        rng = np.random.default_rng(508)
        before = rng.normal(size=(7, 11, 17, 6))
        original = rng.normal(size=before.shape)
        serial, parallel = original.copy(), original.copy()
        serial_mean = np.zeros(before.shape[:-1] + (2,))
        parallel_mean = serial_mean.copy()
        serial_loss = damp_and_accumulate(serial_mean, before, serial, .025, .08)
        parallel_loss = damp_and_accumulate_parallel(parallel_mean, before, parallel, .025, .08)
        np.testing.assert_array_equal(parallel, serial)
        np.testing.assert_array_equal(parallel_mean, serial_mean)
        np.testing.assert_allclose(parallel_loss, serial_loss, rtol=1e-13, atol=1e-13)

    def test_inactive_source_clock_can_be_omitted(self):
        source = ((0, 0, 1), self.history, 30.)
        inactive = ((0, 0, 1), ReleaseHistory((0., .039, .11, .713), (0., 0., 0.)), 30.)
        settings = dict(diagnose=lambda mass, cold: (None, cold, mass),
                        ambient_density_kg_m3=1.2, ambient_temperature_k=290.,
                        coupling=PlumeCoupling(), duration_s=2., output_interval_s=1., max_step_s=.05)
        expected = run_plume(self.grid, self.wind, self.solid, [source], **settings)
        actual = run_plume(self.grid, self.wind, self.solid, [inactive, source],
                           omit_inactive_source_edges=True, **settings)
        np.testing.assert_array_equal(actual.means, expected.means)
        np.testing.assert_array_equal(actual.emitted, expected.emitted)

    def test_opposing_face_outflows_share_one_speed_bound(self):
        from swiftflow_dispersion.fast_flux import internal_exchange

        state = np.array([0., 1., 0.]).reshape(3, 1, 1, 1)
        speed = np.array([-2., .25, 2.]).reshape(3, 1, 1)
        solid = np.zeros(speed.shape, dtype=bool)
        updated = internal_exchange(state, speed, solid, .5, 0)
        np.testing.assert_array_equal(updated.ravel(), [.4375, 0., .5625])


if __name__ == "__main__":
    unittest.main()

def test_developing_mixing_starts_at_background_then_exchanges_scalars():
    from swiftflow_dispersion.plume_mixing import advance_developing_mixing

    state = np.zeros((2, 1, 1, 4))
    state[0, 0, 0] = [1., 20., 3., 1.]
    extra_rate = np.ones((1, 1, 1))
    relaxation = np.full((2, 1, 1), .5)
    first = advance_developing_mixing(state, extra_rate, relaxation, .5, 3)
    np.testing.assert_array_equal(first[..., :3], state[..., :3])
    np.testing.assert_allclose(first[0, 0, 0, 3], np.exp(-.25))
    second = advance_developing_mixing(first, extra_rate, relaxation, .5, 3)
    assert second[1, 0, 0, 0] > 0.
    assert np.all((second[..., 3] >= 0.) & (second[..., 3] <= second[..., 0]))
    np.testing.assert_allclose(second[..., :2].sum(axis=(0, 1, 2)), [1., 20.])
    np.testing.assert_array_equal(second[..., 2], state[..., 2])
    boundary = advance_developing_mixing(first, np.zeros_like(extra_rate), relaxation, .5, 3)
    np.testing.assert_array_equal(boundary[..., :3], first[..., :3])
