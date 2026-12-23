import unittest
from decimal import Decimal

import numpy as np

from experiments.strand_dynamics.cosserat_objective_reference import (
    decimal_block_objective_reference,
)
from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    _assemble_gauss_newton_bands,
    _mass_blocks,
    _objective_component_absolute_sums,
    _objective_evaluation_operation_count,
    _block_tridiagonal_spectral_condition,
    assemble_implicit_euler_newton_system,
    block_tridiagonal_matvec,
    circular_section_properties,
    implicit_euler_step,
    lumped_mass_properties,
    lumped_mass_properties_variable_density,
    solve_block_tridiagonal_spd,
    implicit_euler_batch,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp, so3_log


def make_rod(node_count=5, *, curvature=False, stiffness=1.0):
    parameter = np.linspace(0.0, 1.0, node_count)
    if curvature:
        positions = np.column_stack((
            0.12 * np.cos(0.8 * np.pi * parameter),
            0.08 * np.sin(0.8 * np.pi * parameter),
            0.7 * parameter,
        ))
    else:
        positions = np.column_stack((
            np.zeros(node_count),
            np.zeros(node_count),
            0.7 * parameter,
        ))
    rotations = np.broadcast_to(np.eye(3), (node_count, 3, 3)).copy()
    shear = np.diag((2.0 * stiffness, 2.0 * stiffness, 4.0 * stiffness))
    curvature_metric = np.diag((0.08 * stiffness, 0.08 * stiffness, 0.04 * stiffness))
    return DiscreteCosseratRod(
        positions, rotations,
        shear_stiffness=shear,
        curvature_stiffness=curvature_metric,
    )


def make_mass(rod, radius=0.01):
    area, moments = circular_section_properties(radius)
    return lumped_mass_properties(
        rod, density=1000.0, cross_section_area=area,
        second_moments=moments,
    )


def make_state(rod, *, velocity_scale=0.0, perturb=False):
    positions = rod.rest_positions.copy()
    rotations = rod.rest_rotations.copy()
    count = len(positions)
    if perturb:
        positions += np.column_stack((
            0.003 * np.sin(np.linspace(0.0, np.pi, count)),
            0.001 * np.cos(np.linspace(0.0, np.pi, count)),
            np.zeros(count),
        ))
        rotations = np.stack([
            so3_exp(np.array((0.012 * i, -0.007 * i, 0.004 * i))) @ rotations[i]
            for i in range(count)
        ])
    linear = np.zeros_like(positions)
    linear[:, 0] = velocity_scale
    angular = np.zeros_like(positions)
    angular[:, 1] = 0.1 * velocity_scale
    return RodDynamicState(positions, rotations, linear, angular, 0.25)


class CosseratDynamicsTests(unittest.TestCase):
    def test_lumped_mass_and_sectional_rotary_inertia(self):
        rod = make_rod(7)
        radius = 0.012
        area, moments = circular_section_properties(radius)
        density = 850.0
        properties = lumped_mass_properties(
            rod, density=density, cross_section_area=area,
            second_moments=moments,
        )
        self.assertAlmostEqual(
            float(np.sum(properties.masses)),
            density * area * float(np.sum(rod.rest_lengths)),
            places=13,
        )
        self.assertTrue(np.all(properties.masses > 0.0))
        for tensor in properties.body_rotational_inertia:
            self.assertTrue(np.all(np.linalg.eigvalsh(tensor) > 0.0))
            self.assertAlmostEqual(tensor[2, 2], tensor[0, 0] + tensor[1, 1], places=20)
        self.assertAlmostEqual(properties.masses[0], properties.masses[-1], places=14)

    def test_block_tridiagonal_ldlt_matches_dense_reference(self):
        rng = np.random.default_rng(1729)
        count, block_size = 6, 6
        diagonal = np.stack([
            np.diag(rng.uniform(3.0, 5.0, size=block_size))
            + 0.03 * (rng.normal(size=(block_size, block_size))
                      + rng.normal(size=(block_size, block_size)).T)
            for _ in range(count)
        ])
        diagonal = 0.5 * (diagonal + np.swapaxes(diagonal, 1, 2))
        lower = 0.04 * rng.normal(size=(count - 1, block_size, block_size))
        dense = np.zeros((count * block_size, count * block_size))
        for index in range(count):
            sl = slice(block_size * index, block_size * (index + 1))
            dense[sl, sl] = diagonal[index]
            if index + 1 < count:
                next_sl = slice(block_size * (index + 1), block_size * (index + 2))
                dense[next_sl, sl] = lower[index]
                dense[sl, next_sl] = lower[index].T
        np.linalg.cholesky(dense)
        rhs = rng.normal(size=count * block_size)
        result = solve_block_tridiagonal_spd(diagonal, lower, rhs)
        reference = np.linalg.solve(dense, rhs)
        np.testing.assert_allclose(result.solution, reference, rtol=2e-12, atol=2e-12)
        self.assertLess(result.relative_residual, 2e-12)
        np.testing.assert_allclose(
            block_tridiagonal_matvec(diagonal, lower, result.solution),
            rhs,
            rtol=2e-12,
            atol=2e-12,
        )

    def test_block_ldlt_uses_symmetric_gram_update_for_ill_conditioned_spd_system(self):
        rng = np.random.default_rng(123)
        block_size = 6
        factor = rng.normal(size=(block_size, block_size))
        first_diagonal = factor @ factor.T + np.eye(block_size)
        lower_rng = np.random.default_rng(456)
        lower = 1e3 * lower_rng.normal(size=(1, block_size, block_size))

        # Construct a symmetric Schur complement with a small positive
        # margin. The direct product L S^{-1} L^T has enough scale for its
        # roundoff asymmetry to exceed the legacy absolute symmetry threshold.
        old_multiplier = np.linalg.solve(
            first_diagonal, lower[0].T
        ).T
        old_product = old_multiplier @ lower[0].T
        old_schur = 0.1 * np.eye(block_size)
        second_diagonal = (
            0.5 * (old_product + old_product.T) + old_schur
        )
        diagonal = np.stack((first_diagonal, second_diagonal))

        dense = np.zeros((2 * block_size, 2 * block_size))
        dense[:block_size, :block_size] = first_diagonal
        dense[block_size:, :block_size] = lower[0]
        dense[:block_size, block_size:] = lower[0].T
        dense[block_size:, block_size:] = second_diagonal
        np.linalg.cholesky(dense)

        legacy_schur = second_diagonal - old_product
        legacy_asymmetry = float(
            np.max(np.abs(legacy_schur - legacy_schur.T))
        )
        self.assertGreater(legacy_asymmetry, 5e-10)

        rhs = rng.normal(size=2 * block_size)
        result = solve_block_tridiagonal_spd(diagonal, lower, rhs)
        reference = np.linalg.solve(dense, rhs)
        np.testing.assert_allclose(
            result.solution, reference, rtol=2e-6, atol=2e-8
        )
        self.assertLess(result.relative_residual, 1e-5)

    def test_block_tridiagonal_spectral_condition_matches_dense_reference(self):
        diagonal = np.stack((
            np.diag((4.0, 5.0)),
            np.diag((6.0, 7.0)),
            np.diag((8.0, 9.0)),
        ))
        lower = np.array((
            ((0.12, -0.03), (0.04, 0.08)),
            ((-0.06, 0.02), (0.01, 0.09)),
        ))
        dense = np.zeros((6, 6))
        for index in range(3):
            current = slice(2 * index, 2 * (index + 1))
            dense[current, current] = diagonal[index]
            if index < 2:
                following = slice(2 * (index + 1), 2 * (index + 2))
                dense[following, current] = lower[index]
                dense[current, following] = lower[index].T
        eigenvalues = np.linalg.eigvalsh(dense)
        minimum, maximum, condition = _block_tridiagonal_spectral_condition(
            diagonal, lower
        )
        self.assertAlmostEqual(minimum, float(eigenvalues[0]), places=12)
        self.assertAlmostEqual(maximum, float(eigenvalues[-1]), places=12)
        self.assertAlmostEqual(condition, float(eigenvalues[-1] / eigenvalues[0]), places=12)

    def test_block_solver_rejects_non_spd_pivot_and_invalid_shapes(self):
        diagonal = np.stack((np.eye(6), -np.eye(6)))
        lower = np.zeros((1, 6, 6))
        with self.assertRaises(np.linalg.LinAlgError):
            solve_block_tridiagonal_spd(diagonal, lower, np.ones(12))
        with self.assertRaises(ValueError):
            solve_block_tridiagonal_spd(np.eye(6)[None, :, :], lower, np.ones(6))

    def test_chart_gradient_matches_finite_difference_at_nonzero_increment(self):
        rod = make_rod(4, curvature=True)
        state = make_state(rod, perturb=True)
        delta = np.zeros((4, 6))
        delta[:, :3] = np.array((0.001, -0.0005, 0.0002))
        for index in range(4):
            delta[index, 3:] = np.array((0.025, -0.018, 0.012)) * (index + 1)
        positions = state.positions + delta[:, :3]
        rotations = np.stack([
            so3_exp(delta[index, 3:]) @ state.rotations[index]
            for index in range(4)
        ])
        _, _, analytic = _assemble_gauss_newton_bands(
            rod, positions, rotations, delta
        )
        numerical = np.empty_like(analytic)
        step = 1e-6
        for node in range(4):
            for component in range(6):
                plus = delta.copy()
                minus = delta.copy()
                plus[node, component] += step
                minus[node, component] -= step
                xp = state.positions + plus[:, :3]
                xm = state.positions + minus[:, :3]
                rp = np.stack([
                    so3_exp(plus[i, 3:]) @ state.rotations[i] for i in range(4)
                ])
                rm = np.stack([
                    so3_exp(minus[i, 3:]) @ state.rotations[i] for i in range(4)
                ])
                numerical[node, component] = (
                    rod.elastic_energy(xp, rp)["total"]
                    - rod.elastic_energy(xm, rm)["total"]
                ) / (2.0 * step)
        np.testing.assert_allclose(analytic, numerical, rtol=3e-5, atol=2e-7)

    def test_dynamic_objective_directional_derivative_matches_residual(self):
        rod = make_rod(5, curvature=True, stiffness=5.0)
        state = make_state(rod, velocity_scale=0.03, perturb=True)
        linear_velocities = state.linear_velocities.copy()
        angular_velocities = state.angular_velocities.copy()
        linear_velocities[0] = 0.0
        angular_velocities[0] = 0.0
        state = RodDynamicState(
            state.positions, state.rotations, linear_velocities,
            angular_velocities, state.time,
        )
        mass = make_mass(rod)
        dt = 1.0 / 120.0
        options = ImplicitEulerOptions(
            mass_damping=0.08, stiffness_damping=0.002, fixed_nodes=(0,)
        )
        increment = np.zeros((5, 6))
        for node in range(1, 5):
            increment[node, :3] = np.array((0.0002, -0.0001, 0.00005)) * node
            increment[node, 3:] = np.array((0.004, -0.003, 0.002)) * node

        system = assemble_implicit_euler_newton_system(
            rod, state, mass, dt, gravity=np.array((0.0, -9.81, 0.0)),
            options=options, increment=increment,
        )
        scaled_direction = solve_block_tridiagonal_spd(
            np.asarray(system["diagonal"]),
            np.asarray(system["lower"]),
            np.asarray(system["rhs"]),
        ).solution.reshape(-1, 6)
        directional_derivative = float(
            np.sum(np.asarray(system["residual"]) * scaled_direction)
        )
        self.assertLess(directional_derivative, 0.0)
        self.assertGreater(float(system["objective_roundoff_estimate"]), 0.0)
        self.assertTrue(np.isfinite(float(system["objective_roundoff_estimate"])))

        physical_direction = np.zeros_like(increment)
        physical_direction[np.asarray(system["free_nodes"])] = (
            scaled_direction * np.asarray(system["coordinate_scale"])[None, :]
        )

        def objective_at(parameter):
            trial = increment + parameter * physical_direction
            return float(assemble_implicit_euler_newton_system(
                rod, state, mass, dt,
                gravity=np.array((0.0, -9.81, 0.0)),
                options=options, increment=trial,
            )["objective"])

        errors = []
        for step in (1e-3, 3e-4, 1e-4):
            numerical = (objective_at(step) - objective_at(-step)) / (2.0 * step)
            errors.append(abs(numerical - directional_derivative))
        self.assertLess(
            min(errors),
            2e-5 * abs(directional_derivative) + 1e-13,
        )

    def test_implicit_newton_system_is_spd_and_matches_dense_solve(self):
        rod = make_rod(5, curvature=True, stiffness=5.0)
        state = make_state(rod, velocity_scale=0.03, perturb=True)
        mass = make_mass(rod)
        options = ImplicitEulerOptions(mass_damping=0.08, stiffness_damping=0.002)
        system = assemble_implicit_euler_newton_system(
            rod, state, mass, 1.0 / 120.0,
            gravity=np.array((0.0, -9.81, 0.0)), options=options,
        )
        diagonal = np.asarray(system["diagonal"])
        lower = np.asarray(system["lower"])
        rhs = np.asarray(system["rhs"]).reshape(-1)
        count = len(diagonal)
        dense = np.zeros((6 * count, 6 * count))
        for index in range(count):
            sl = slice(6 * index, 6 * (index + 1))
            dense[sl, sl] = diagonal[index]
            if index + 1 < count:
                next_sl = slice(6 * (index + 1), 6 * (index + 2))
                dense[next_sl, sl] = lower[index]
                dense[sl, next_sl] = lower[index].T
        np.linalg.cholesky(dense)
        result = solve_block_tridiagonal_spd(diagonal, lower, rhs)
        reference = np.linalg.solve(dense, rhs)
        np.testing.assert_allclose(result.solution.reshape(-1), reference, rtol=2e-10, atol=2e-10)
        self.assertLess(result.relative_residual, 2e-10)
        component_sum = (
            system["inertial_component_norm"]
            + system["rhs_component_norm"]
            + system["elastic_component_norm"]
        )
        self.assertAlmostEqual(system["residual_component_sum_norm"], component_sum, places=14)
        self.assertGreaterEqual(system["residual_cancellation_ratio"], 0.0)
        self.assertLessEqual(system["residual_cancellation_ratio"], 1.0 + 1e-14)
        np.testing.assert_allclose(
            system["relative_residual"],
            np.linalg.norm(system["residual"]) / system["scale"],
            rtol=1e-14,
            atol=1e-14,
        )
        expected_scale = 1.0 / float(np.sum(rod.rest_lengths))
        np.testing.assert_allclose(
            system["coordinate_scale"],
            np.array((1.0, 1.0, 1.0, expected_scale, expected_scale, expected_scale)),
            rtol=1e-14,
            atol=1e-14,
        )

    def test_free_uniform_translation_is_integrated_exactly(self):
        rod = make_rod(6)
        state = make_state(rod, velocity_scale=0.4)
        state = RodDynamicState(
            state.positions, state.rotations, state.linear_velocities,
            np.zeros_like(state.angular_velocities), state.time,
        )
        result = implicit_euler_step(rod, state, make_mass(rod), 0.01)
        self.assertTrue(result.success, result.diagnostics.status)
        np.testing.assert_allclose(
            result.state.positions,
            state.positions + 0.01 * state.linear_velocities,
            rtol=1e-11,
            atol=1e-12,
        )
        np.testing.assert_allclose(result.state.linear_velocities, state.linear_velocities, atol=1e-11)
        np.testing.assert_allclose(result.state.angular_velocities, state.angular_velocities, atol=1e-10)
        self.assertLess(result.diagnostics.final_relative_residual, 1e-9)

    def test_single_step_nonlinear_iteration_limit_rolls_back_full_state(self):
        rod = make_rod(5, curvature=True, stiffness=24.0)
        state = make_state(rod, velocity_scale=0.4, perturb=True)
        linear_velocities = state.linear_velocities.copy()
        angular_velocities = state.angular_velocities.copy()
        linear_velocities[0] = 0.0
        angular_velocities[0] = 0.0
        state = RodDynamicState(
            state.positions, state.rotations, linear_velocities,
            angular_velocities, state.time,
        )
        original = state.copy()
        result = implicit_euler_step(
            rod,
            state,
            make_mass(rod),
            1.0 / 240.0,
            gravity=np.array((0.0, -9.81, 0.0)),
            options=ImplicitEulerOptions(
                fixed_nodes=(0,),
                max_iterations=0,
                absolute_tolerance=1e-16,
                relative_tolerance=1e-14,
            ),
        )
        self.assertFalse(result.success)
        self.assertEqual(result.diagnostics.status, "nonlinear_iteration_limit")
        self.assertEqual(result.diagnostics.iterations, 0)
        self.assertGreater(result.diagnostics.initial_residual, 1e-16)
        np.testing.assert_array_equal(result.state.positions, original.positions)
        np.testing.assert_array_equal(result.state.rotations, original.rotations)
        np.testing.assert_array_equal(
            result.state.linear_velocities, original.linear_velocities
        )
        np.testing.assert_array_equal(
            result.state.angular_velocities, original.angular_velocities
        )
        self.assertEqual(result.state.time, original.time)
        np.testing.assert_array_equal(state.positions, original.positions)
        np.testing.assert_array_equal(state.rotations, original.rotations)
        np.testing.assert_array_equal(
            state.linear_velocities, original.linear_velocities
        )
        np.testing.assert_array_equal(
            state.angular_velocities, original.angular_velocities
        )
        self.assertEqual(state.time, original.time)

    def test_gravity_step_converges_and_preserves_finite_state(self):
        rod = make_rod(6, stiffness=20.0)
        state = make_state(rod)
        result = implicit_euler_step(
            rod, state, make_mass(rod), 1.0 / 120.0,
            gravity=np.array((0.0, -9.81, 0.0)),
            options=ImplicitEulerOptions(mass_damping=0.02),
        )
        self.assertTrue(result.success, result.diagnostics.status)
        self.assertTrue(np.all(np.isfinite(result.state.positions)))
        self.assertTrue(np.all(np.isfinite(result.state.rotations)))
        self.assertTrue(np.all(np.isfinite(result.state.linear_velocities)))
        self.assertTrue(np.all(np.isfinite(result.state.angular_velocities)))
        self.assertGreater(result.state.time, state.time)
        self.assertGreater(float(np.max(np.abs(result.state.positions[:, 1]))), 0.0)
        self.assertLess(result.diagnostics.final_relative_residual, 1e-8)

    def test_damped_perturbed_step_reports_nonnegative_dissipation(self):
        rod = make_rod(5, curvature=True, stiffness=30.0)
        state = make_state(rod, velocity_scale=0.02, perturb=True)
        result = implicit_euler_step(
            rod, state, make_mass(rod), 1.0 / 240.0,
            options=ImplicitEulerOptions(mass_damping=0.1, stiffness_damping=0.001),
        )
        self.assertTrue(result.success, result.diagnostics.status)
        self.assertGreaterEqual(result.diagnostics.damping_dissipation_estimate, 0.0)
        self.assertTrue(np.isfinite(result.diagnostics.mechanical_energy_change))

    def test_discrete_energy_balance_separates_algorithmic_and_inertia_terms(self):
        rod = make_rod(5, curvature=True, stiffness=30.0)
        state = make_state(rod, velocity_scale=0.02, perturb=True)
        mass = make_mass(rod)
        dt = 1.0 / 240.0
        gravity = np.array((0.0, -9.81, 0.0))
        external_force = np.zeros((5, 6))
        external_force[:, 0] = 0.015
        options = ImplicitEulerOptions(
            mass_damping=0.1, stiffness_damping=0.001
        )
        result = implicit_euler_step(
            rod, state, mass, dt,
            external_force=external_force, gravity=gravity, options=options,
        )
        self.assertTrue(result.success, result.diagnostics.status)

        increment = np.zeros((5, 6))
        increment[:, :3] = result.state.positions - state.positions
        increment[:, 3:] = np.stack([
            so3_log(result.state.rotations[i] @ state.rotations[i].T)
            for i in range(5)
        ])
        old_velocity = np.column_stack((
            state.linear_velocities, state.angular_velocities
        ))
        new_velocity = np.column_stack((
            result.state.linear_velocities, result.state.angular_velocities
        ))
        velocity_change = new_velocity - old_velocity
        mass_old = _mass_blocks(state, mass)
        mass_new = _mass_blocks(result.state, mass)
        algorithmic_dissipation = 0.5 * float(np.sum(
            velocity_change * np.einsum(
                "nij,nj->ni", mass_old, velocity_change
            )
        ))
        inertia_update = 0.5 * float(np.sum(
            new_velocity * np.einsum(
                "nij,nj->ni", mass_new - mass_old, new_velocity
            )
        ))

        _, _, elastic_gradient = _assemble_gauss_newton_bands(
            rod, result.state.positions, result.state.rotations, increment
        )
        elastic_change = (
            float(rod.elastic_energy(
                result.state.positions, result.state.rotations
            )["total"])
            - float(rod.elastic_energy(state.positions, state.rotations)["total"])
        )
        elastic_work_defect = (
            float(np.sum(increment * elastic_gradient)) - elastic_change
        )

        total_force = external_force.copy()
        total_force[:, :3] += mass.masses[:, None] * gravity
        external_work = float(np.sum(total_force * increment))
        self.assertAlmostEqual(
            external_work, result.diagnostics.external_work_estimate, places=13
        )

        system = assemble_implicit_euler_newton_system(
            rod, state, mass, dt,
            external_force=external_force, gravity=gravity,
            options=options, increment=increment,
        )
        free_nodes = np.asarray(system["free_nodes"], dtype=np.int64)
        coordinate_scale = np.asarray(system["coordinate_scale"])
        residual_work = float(np.sum(
            (increment[free_nodes] / coordinate_scale[None, :])
            * np.asarray(system["residual"])[free_nodes]
        )) / dt**2

        decomposed_balance = (
            result.diagnostics.mechanical_energy_change
            + algorithmic_dissipation
            + result.diagnostics.damping_dissipation_estimate
            - external_work
            + elastic_work_defect
            - inertia_update
        )
        self.assertGreaterEqual(algorithmic_dissipation, 0.0)
        self.assertGreaterEqual(
            result.diagnostics.damping_dissipation_estimate, 0.0
        )
        self.assertLess(
            abs(decomposed_balance - residual_work),
            2e-10 * max(1.0, abs(decomposed_balance), abs(residual_work)),
        )

    def test_iteration_limit_rolls_back_without_mutating_input(self):
        rod = make_rod(4)
        state = make_state(rod)
        original_positions = state.positions.copy()
        original_rotations = state.rotations.copy()
        result = implicit_euler_step(
            rod, state, make_mass(rod), 0.02,
            gravity=np.array((0.0, -9.81, 0.0)),
            options=ImplicitEulerOptions(max_iterations=0),
        )
        self.assertFalse(result.success)
        self.assertEqual(result.diagnostics.status, "nonlinear_iteration_limit")
        np.testing.assert_array_equal(state.positions, original_positions)
        np.testing.assert_array_equal(state.rotations, original_rotations)
        np.testing.assert_array_equal(result.state.positions, original_positions)
        np.testing.assert_array_equal(result.state.rotations, original_rotations)

    def test_fixed_root_remains_attached_under_gravity(self):
        rod = make_rod(6, stiffness=20.0)
        state = make_state(rod)
        root_position = state.positions[0].copy()
        root_rotation = state.rotations[0].copy()
        result = implicit_euler_step(
            rod, state, make_mass(rod), 1.0 / 120.0,
            gravity=np.array((0.0, -9.81, 0.0)),
            options=ImplicitEulerOptions(fixed_nodes=(0,), mass_damping=0.02),
        )
        self.assertTrue(result.success, result.diagnostics.status)
        np.testing.assert_array_equal(result.state.positions[0], root_position)
        np.testing.assert_array_equal(result.state.rotations[0], root_rotation)
        np.testing.assert_array_equal(result.state.linear_velocities[0], np.zeros(3))
        np.testing.assert_array_equal(result.state.angular_velocities[0], np.zeros(3))
        self.assertGreater(float(np.linalg.norm(result.state.positions[-1] - state.positions[-1])), 0.0)

    def test_fixed_nodes_are_eliminated_as_a_principal_path_submatrix(self):
        rod = make_rod(6, curvature=True, stiffness=4.0)
        state = make_state(rod, perturb=True)
        fixed_nodes = (0, 3)
        options = ImplicitEulerOptions(fixed_nodes=fixed_nodes, mass_damping=0.03)
        system = assemble_implicit_euler_newton_system(
            rod, state, make_mass(rod), 1.0 / 120.0,
            gravity=np.array((0.0, -9.81, 0.0)), options=options,
        )
        free_nodes = np.array((1, 2, 4, 5))
        np.testing.assert_array_equal(system["free_nodes"], free_nodes)
        diagonal = np.asarray(system["diagonal"])
        lower = np.asarray(system["lower"])
        rhs = np.asarray(system["rhs"]).reshape(-1)
        self.assertEqual(diagonal.shape, (len(free_nodes), 6, 6))
        self.assertTrue(np.allclose(lower[1], 0.0))
        dense = np.zeros((6 * len(free_nodes), 6 * len(free_nodes)))
        for index in range(len(free_nodes)):
            current = slice(6 * index, 6 * (index + 1))
            dense[current, current] = diagonal[index]
            if index + 1 < len(free_nodes):
                following = slice(6 * (index + 1), 6 * (index + 2))
                dense[following, current] = lower[index]
                dense[current, following] = lower[index].T
        np.linalg.cholesky(dense)
        result = solve_block_tridiagonal_spd(diagonal, lower, rhs)
        reference = np.linalg.solve(dense, rhs)
        np.testing.assert_allclose(result.solution.reshape(-1), reference, rtol=2e-10, atol=2e-10)

    def test_fixed_node_velocity_and_indices_are_validated(self):
        rod = make_rod(4)
        state = make_state(rod)
        moving_root = RodDynamicState(
            state.positions, state.rotations,
            np.array(state.linear_velocities), state.angular_velocities, state.time,
        )
        moving_root.linear_velocities[0, 0] = 0.1
        with self.assertRaises(ValueError):
            implicit_euler_step(
                rod, moving_root, make_mass(rod), 0.01,
                options=ImplicitEulerOptions(fixed_nodes=(0,)),
            )
        with self.assertRaises(ValueError):
            implicit_euler_step(
                rod, state, make_mass(rod), 0.01,
                options=ImplicitEulerOptions(fixed_nodes=(4,)),
            )
        with self.assertRaises(ValueError):
            ImplicitEulerOptions(fixed_nodes=(0, 0)).validate()
        with self.assertRaises(ValueError):
            ImplicitEulerOptions(rotation_length_scale=0.0).validate()
        with self.assertRaises(ValueError):
            ImplicitEulerOptions(rotation_length_scale=float("nan")).validate()

    def test_rotational_coordinate_scaling_is_a_consistent_congruence(self):
        rod = make_rod(5, curvature=True, stiffness=12.0)
        state = make_state(rod, perturb=True)
        mass = make_mass(rod)
        dt = 1.0 / 120.0
        first = assemble_implicit_euler_newton_system(
            rod, state, mass, dt,
            gravity=np.array((0.0, -9.81, 0.0)),
            options=ImplicitEulerOptions(fixed_nodes=(0,), rotation_length_scale=0.2),
        )
        second = assemble_implicit_euler_newton_system(
            rod, state, mass, dt,
            gravity=np.array((0.0, -9.81, 0.0)),
            options=ImplicitEulerOptions(fixed_nodes=(0,), rotation_length_scale=0.8),
        )
        p_first = np.asarray(first["coordinate_scale"])
        p_second = np.asarray(second["coordinate_scale"])
        expected_first = np.array((1.0, 1.0, 1.0, 5.0, 5.0, 5.0))
        np.testing.assert_allclose(p_first, expected_first, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(p_second[3:], 1.25, rtol=0.0, atol=1e-14)
        ratio = p_second / p_first
        np.testing.assert_allclose(
            second["diagonal"],
            np.asarray(first["diagonal"]) * ratio[None, :, None] * ratio[None, None, :],
            rtol=2e-12,
            atol=2e-12,
        )
        np.testing.assert_allclose(
            second["lower"],
            np.asarray(first["lower"]) * ratio[None, :, None] * ratio[None, None, :],
            rtol=2e-12,
            atol=2e-12,
        )
        np.testing.assert_allclose(
            second["rhs"], np.asarray(first["rhs"]) * ratio[None, :],
            rtol=2e-12, atol=2e-12,
        )
        first_step = solve_block_tridiagonal_spd(
            first["diagonal"], first["lower"], first["rhs"]
        )
        second_step = solve_block_tridiagonal_spd(
            second["diagonal"], second["lower"], second["rhs"]
        )
        physical_first = first_step.solution.reshape(-1, 6) * p_first[None, :]
        physical_second = second_step.solution.reshape(-1, 6) * p_second[None, :]
        np.testing.assert_allclose(physical_first, physical_second, rtol=2e-9, atol=2e-11)

    def test_physical_step_is_invariant_to_rotation_coordinate_scale(self):
        rod = make_rod(6, curvature=True, stiffness=18.0)
        state = make_state(rod, perturb=True)
        mass = make_mass(rod)
        gravity = np.array((0.0, -9.81, 0.0))
        common = dict(
            max_iterations=40,
            relative_tolerance=1e-11,
            absolute_tolerance=1e-14,
            mass_damping=0.04,
            stiffness_damping=0.001,
            fixed_nodes=(0,),
        )
        short_scale = implicit_euler_step(
            rod, state, mass, 1.0 / 240.0,
            gravity=gravity,
            options=ImplicitEulerOptions(**common, rotation_length_scale=0.2),
        )
        long_scale = implicit_euler_step(
            rod, state, mass, 1.0 / 240.0,
            gravity=gravity,
            options=ImplicitEulerOptions(**common, rotation_length_scale=1.6),
        )
        self.assertTrue(
            short_scale.success,
            f"{short_scale.diagnostics.status}: {short_scale.diagnostics.iteration_history!r}",
        )
        self.assertTrue(long_scale.success, long_scale.diagnostics.status)
        np.testing.assert_allclose(short_scale.state.positions, long_scale.state.positions, rtol=2e-8, atol=2e-10)
        np.testing.assert_allclose(short_scale.state.rotations, long_scale.state.rotations, rtol=2e-8, atol=2e-10)
        np.testing.assert_allclose(short_scale.state.linear_velocities, long_scale.state.linear_velocities, rtol=2e-8, atol=2e-9)
        np.testing.assert_allclose(short_scale.state.angular_velocities, long_scale.state.angular_velocities, rtol=2e-8, atol=2e-9)

    def test_independent_rod_batch_matches_individual_steps(self):
        rods = [
            make_rod(5, curvature=True, stiffness=12.0),
            make_rod(7, curvature=False, stiffness=18.0),
            make_rod(4, curvature=True, stiffness=8.0),
        ]
        states = [make_state(rod, perturb=True) for rod in rods]
        masses = [make_mass(rod) for rod in rods]
        forces = []
        options = []
        for index, rod in enumerate(rods):
            force = np.zeros((len(rod.rest_positions), 6))
            force[:, 0] = 1e-4 * (index + 1)
            forces.append(force)
            options.append(ImplicitEulerOptions(
                fixed_nodes=(0,),
                mass_damping=0.03,
                rotation_length_scale=0.2 + 0.1 * index,
            ))

        batch = implicit_euler_batch(
            rods,
            states,
            masses,
            1.0 / 240.0,
            gravity=np.array((0.0, -9.81, 0.0)),
            external_forces=forces,
            options=options,
        )
        self.assertEqual(len(batch), len(rods))
        self.assertTrue(all(result.success for result in batch), [r.diagnostics.status for r in batch])
        for index in range(len(rods)):
            reference = implicit_euler_step(
                rods[index],
                states[index],
                masses[index],
                1.0 / 240.0,
                gravity=np.array((0.0, -9.81, 0.0)),
                external_force=forces[index],
                options=options[index],
            )
            self.assertTrue(reference.success, reference.diagnostics.status)
            np.testing.assert_allclose(batch[index].state.positions, reference.state.positions, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(batch[index].state.rotations, reference.state.rotations, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(batch[index].state.linear_velocities, reference.state.linear_velocities, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(batch[index].state.angular_velocities, reference.state.angular_velocities, rtol=1e-12, atol=1e-12)

    def test_independent_rod_batch_isolates_nonlinear_failure(self):
        rods = [make_rod(5, stiffness=15.0), make_rod(5, stiffness=15.0)]
        states = [make_state(rod) for rod in rods]
        masses = [make_mass(rod) for rod in rods]
        original_second = states[1].copy()
        result = implicit_euler_batch(
            rods,
            states,
            masses,
            1.0 / 120.0,
            gravity=np.array((0.0, -9.81, 0.0)),
            options=(
                ImplicitEulerOptions(fixed_nodes=(0,)),
                ImplicitEulerOptions(fixed_nodes=(0,), max_iterations=0),
            ),
        )
        self.assertTrue(result[0].success, result[0].diagnostics.status)
        self.assertFalse(result[1].success)
        self.assertEqual(result[1].diagnostics.status, "nonlinear_iteration_limit")
        np.testing.assert_array_equal(result[1].state.positions, original_second.positions)
        np.testing.assert_array_equal(result[1].state.rotations, original_second.rotations)
        np.testing.assert_array_equal(states[1].positions, original_second.positions)

    def test_independent_rod_batch_rejects_inconsistent_input_lengths(self):
        rod = make_rod(4)
        state = make_state(rod)
        mass = make_mass(rod)
        with self.assertRaises(ValueError):
            implicit_euler_batch([rod], [state], [], 0.01)
        with self.assertRaises(ValueError):
            implicit_euler_batch([rod], [state], [mass], 0.01, external_forces=[])

    def test_invalid_timestep_and_mass_are_rejected(self):
        rod = make_rod(3)
        state = make_state(rod)
        with self.assertRaises(ValueError):
            implicit_euler_step(rod, state, make_mass(rod), 0.0)
        with self.assertRaises(ValueError):
            lumped_mass_properties(
                rod, density=1000.0, cross_section_area=1.0,
                second_moments=(1.0, 0.0),
            )


    def test_parameterized_material_and_mass_cases_preserve_physical_invariants(self):
        from experiments.strand_dynamics.run_cosserat_dynamics import _build_case

        baseline_rod, baseline_mass, _ = _build_case(5)
        varied_rod, varied_mass, _ = _build_case(
            5, axial_scale=2.0, transverse_shear_scale=0.5,
            bending_scale=1.5, twist_scale=0.75, mass_gradient=0.5,
        )
        self.assertAlmostEqual(
            float(np.sum(varied_mass.masses)),
            float(np.sum(baseline_mass.masses)),
            places=14,
        )
        np.testing.assert_allclose(
            varied_rod.shear_stiffness[2, 2],
            2.0 * baseline_rod.shear_stiffness[2, 2],
            rtol=1e-14, atol=0.0,
        )
        np.testing.assert_allclose(
            varied_rod.shear_stiffness[0, 0],
            0.5 * baseline_rod.shear_stiffness[0, 0],
            rtol=1e-14, atol=0.0,
        )
        np.testing.assert_allclose(
            varied_rod.curvature_stiffness[0, 0],
            1.5 * baseline_rod.curvature_stiffness[0, 0],
            rtol=1e-14, atol=0.0,
        )
        np.testing.assert_allclose(
            varied_rod.curvature_stiffness[2, 2],
            0.75 * baseline_rod.curvature_stiffness[2, 2],
            rtol=1e-14, atol=0.0,
        )
        self.assertGreater(varied_mass.masses[-1], varied_mass.masses[0])
        self.assertTrue(np.all(np.linalg.eigvalsh(varied_mass.body_rotational_inertia) > 0.0))


class CosseratRestGeometryTests(unittest.TestCase):
    def test_curved_and_twisted_rest_states_are_stress_free(self):
        from experiments.strand_dynamics.run_cosserat_dynamics import _build_case

        cases = (
            {"rest_curvature": 0.5},
            {"rest_curvature": -0.5},
            {"rest_curvature": 0.35, "rest_twist_rate": 0.75},
            {"rest_curvature": -0.35, "rest_twist_rate": -0.75},
        )
        for parameters in cases:
            with self.subTest(parameters=parameters):
                rod, mass, state = _build_case(9, **parameters)
                shear, curvature = rod.segment_strains()
                np.testing.assert_allclose(shear, 0.0, rtol=0.0, atol=2e-12)
                np.testing.assert_allclose(curvature, 0.0, rtol=0.0, atol=2e-12)
                expected_rest_shear = np.broadcast_to(
                    np.array((0.0, 0.0, 1.0)), rod.rest_shear.shape
                )
                np.testing.assert_allclose(
                    rod.rest_shear, expected_rest_shear, rtol=0.0, atol=2e-12
                )
                self.assertLess(rod.elastic_energy()["total"], 1e-20)
                np.testing.assert_allclose(
                    np.swapaxes(rod.rest_rotations, 1, 2) @ rod.rest_rotations,
                    np.broadcast_to(np.eye(3), rod.rest_rotations.shape),
                    rtol=0.0,
                    atol=2e-12,
                )
                self.assertTrue(np.all(np.isfinite(mass.masses)))
                self.assertTrue(np.all(np.isfinite(state.positions)))
                if parameters.get("rest_curvature", 0.0) != 0.0:
                    self.assertGreater(
                        float(np.linalg.norm(rod.rest_positions[-1] - rod.rest_positions[0])),
                        0.0,
                    )
                    self.assertGreater(
                        float(np.linalg.norm(rod.rest_relative_rotations - np.eye(3))),
                        0.0,
                    )

class CosseratFailureReportingTests(unittest.TestCase):
    def test_roundoff_limited_full_step_completes_with_controlled_residual(self):
        from experiments.strand_dynamics.run_cosserat_dynamics import run_case

        metrics, state = run_case(33, 1.0 / 240.0, 1.0 / 30.0)
        self.assertEqual(metrics["failure_count"], 0)
        self.assertEqual(metrics["steps_completed"], metrics["steps"])
        self.assertLess(metrics["maximum_relative_nonlinear_residual"], 2e-9)
        self.assertEqual(
            metrics["roundoff_residual_fallback_count"],
            len(metrics["roundoff_residual_fallback_events"]),
        )
        events = metrics["roundoff_residual_fallback_events"]
        self.assertEqual(len(events), metrics["roundoff_residual_fallback_count"])
        for event in events:
            self.assertEqual(event["acceptance_mode"], "residual_merit_roundoff")
            self.assertGreater(event["step_length"], 0.0)
            self.assertLessEqual(event["step_length"], 1.0)
            self.assertLess(event["residual_after"], event["residual_before"])
            self.assertAlmostEqual(
                event["residual_reduction_ratio"],
                (event["residual_before"] - event["residual_after"])
                / event["residual_before"],
                delta=2e-15,
            )
            self.assertLessEqual(event["residual_after"], event["residual_merit_bound"])
            self.assertLessEqual(
                abs(event["actual_reduction"]),
                event["objective_difference_error_bound"],
            )
        self.assertTrue(np.all(np.isfinite(state.positions)))
        self.assertTrue(np.all(np.isfinite(state.rotations)))

    def test_roundoff_fallback_diagnostics_across_mass_and_initial_velocity(self):
        from experiments.strand_dynamics.run_cosserat_dynamics import run_case

        cases = (
            {"mass_gradient": -0.5},
            {"mass_gradient": 0.5},
            {"initial_velocity_scale": 0.5},
            {"initial_velocity_scale": 1.5},
            {"rest_curvature": 0.5},
            {"rest_curvature": -0.5},
            {"rest_curvature": 0.35, "rest_twist_rate": 0.75},
            {"rest_twist_rate": -0.75},
            {"rest_curvature": -0.35, "rest_twist_rate": -0.75},
        )
        for parameters in cases:
            with self.subTest(parameters=parameters):
                metrics, state = run_case(
                    33, 1.0 / 240.0, 1.0 / 60.0, **parameters
                )
                self.assertIn(metrics["failure_count"], (0, 1))
                self.assertGreaterEqual(metrics["steps_completed"], 0)
                self.assertLessEqual(metrics["steps_completed"], metrics["steps"])
                self.assertAlmostEqual(
                    metrics["simulated_time"],
                    metrics["steps_completed"] * metrics["dt"],
                    delta=8.0 * np.spacing(max(metrics["simulated_time"], 1e-300)),
                )
                failure = metrics["failure_diagnostics"]
                if failure is None:
                    self.assertEqual(metrics["failure_count"], 0)
                    self.assertEqual(metrics["steps_completed"], metrics["steps"])
                else:
                    self.assertEqual(metrics["failure_count"], 1)
                    self.assertEqual(
                        failure["step"], metrics["steps_completed"] + 1
                    )
                    self.assertTrue(
                        failure["status"] in (
                            "line_search_failed",
                            "nonlinear_iteration_limit",
                            "linear_true_residual_failed",
                            "non_descent_newton_direction",
                        )
                        or failure["status"].startswith(
                            ("assembly_failed:", "linear_solve_failed:")
                        )
                    )
                    self.assertGreaterEqual(failure["iterations"], 0)
                    if not failure["status"].startswith("assembly_failed:"):
                        self.assertTrue(np.isfinite(failure["initial_residual"]))
                        self.assertTrue(np.isfinite(failure["final_residual"]))
                        self.assertTrue(np.isfinite(failure["final_relative_residual"]))
                    self.assertTrue(
                        np.isfinite(failure["maximum_linear_relative_residual"])
                    )
                    self.assertIsInstance(failure["iteration_history"], list)
                self.assertTrue(np.all(np.isfinite(state.positions)))
                self.assertTrue(np.all(np.isfinite(state.rotations)))
                self.assertEqual(
                    metrics["roundoff_residual_fallback_count"],
                    len(metrics["roundoff_residual_fallback_events"]),
                )
                for event in metrics["roundoff_residual_fallback_events"]:
                    self.assertEqual(event["acceptance_mode"], "residual_merit_roundoff")
                    self.assertGreater(event["step_length"], 0.0)
                    self.assertLessEqual(event["step_length"], 1.0)
                    self.assertLess(event["residual_after"], event["residual_before"])
                    self.assertAlmostEqual(
                        event["residual_reduction_ratio"],
                        (event["residual_before"] - event["residual_after"])
                        / event["residual_before"],
                        delta=2e-15,
                    )
                    self.assertLessEqual(
                        event["residual_after"], event["residual_merit_bound"]
                    )
                    self.assertLessEqual(
                        abs(event["actual_reduction"]),
                        event["objective_difference_error_bound"],
                    )
                if metrics["failure_count"]:
                    failure = metrics["failure_diagnostics"]
                    self.assertIsNotNone(failure)
                    self.assertEqual(
                        metrics["steps_completed"], failure["step"] - 1
                    )
                    self.assertTrue(failure["status"])

    def test_fine_rod_failure_is_reported_with_last_valid_state(self):
        from experiments.strand_dynamics.run_cosserat_dynamics import run_case

        metrics, state = run_case(33, 1.0 / 120.0, 1.0 / 30.0)
        self.assertIn(metrics["failure_count"], (0, 1))
        self.assertGreaterEqual(metrics["steps_completed"], 0)
        self.assertLessEqual(metrics["steps_completed"], metrics["steps"])
        self.assertTrue(np.all(np.isfinite(state.positions)))
        self.assertTrue(np.all(np.isfinite(state.rotations)))
        if metrics["failure_count"]:
            self.assertIsNotNone(metrics["failure_diagnostics"])
            self.assertIn("status", metrics["failure_diagnostics"])
            self.assertTrue(metrics["failure_diagnostics"]["iteration_history"])
            history = metrics["failure_diagnostics"]["iteration_history"]
            self.assertIn("predicted_reduction_over_ulp", history[-1])
            self.assertIn("residual_cancellation_ratio", history[-1])
            self.assertIn("gauss_newton_condition_number", history[-1])
            self.assertIn("full_step_residual_norm", history[-1])
            self.assertIn("full_step_residual_reduction_ratio", history[-1])
            if history[-1]["full_step_residual_norm"] is not None:
                self.assertTrue(np.isfinite(history[-1]["full_step_residual_norm"]))
            self.assertGreaterEqual(history[-1]["residual_cancellation_ratio"], 0.0)
            self.assertLessEqual(history[-1]["residual_cancellation_ratio"], 1.0 + 1e-14)
            if history[-1]["gauss_newton_condition_number"] is not None:
                self.assertGreater(history[-1]["gauss_newton_condition_number"], 0.0)
            self.assertEqual(metrics["steps_completed"], metrics["failure_diagnostics"]["step"] - 1)


class VariableDensityMassQuadratureTests(unittest.TestCase):
    def test_constant_density_matches_uniform_dual_length_lumping(self):
        rod = make_rod(7)
        area, moments = circular_section_properties(0.004)
        density = 1200.0
        uniform = lumped_mass_properties(
            rod, density=density, cross_section_area=area, second_moments=moments
        )
        variable = lumped_mass_properties_variable_density(
            rod, nodal_density=np.full(7, density),
            cross_section_area=area, second_moments=moments,
        )
        np.testing.assert_allclose(variable.masses, uniform.masses, rtol=1e-14, atol=0.0)
        np.testing.assert_allclose(
            variable.body_rotational_inertia,
            uniform.body_rotational_inertia,
            rtol=1e-14, atol=0.0,
        )

    def test_linear_density_quadrature_preserves_integrated_mass_and_inertia(self):
        rod = make_rod(7)
        area, moments = circular_section_properties(0.004)
        density = 1200.0
        coordinate = np.linspace(-1.0, 1.0, 7)
        nodal_density = density * (1.0 + 0.5 * coordinate)
        mass = lumped_mass_properties_variable_density(
            rod, nodal_density=nodal_density,
            cross_section_area=area, second_moments=moments,
        )
        length = float(np.sum(rod.rest_lengths))
        self.assertAlmostEqual(float(np.sum(mass.masses)), density * area * length, places=13)
        expected_inertia = density * length * np.diag(
            (moments[0], moments[1], sum(moments))
        )
        np.testing.assert_allclose(
            np.sum(mass.body_rotational_inertia, axis=0),
            expected_inertia,
            rtol=1e-13, atol=1e-20,
        )
        self.assertTrue(np.all(mass.masses > 0.0))
        self.assertGreater(mass.masses[-1], mass.masses[0])


class CosseratObjectiveAccumulationReferenceTests(unittest.TestCase):
    def test_objective_absolute_sum_retains_cancelled_block_matvec_products(self):
        diagonal = np.array((((1.0,),), ((1.0,),)))
        lower = np.array((((-1.0,),),))
        increment = np.ones((2, 1), dtype=np.float64)
        rhs = np.zeros((2, 1), dtype=np.float64)
        inertial_product = block_tridiagonal_matvec(diagonal, lower, increment)
        old_cancelled_sum = 0.5 * float(
            np.sum(np.abs(increment * inertial_product))
        )
        total, inertial, rhs_sum, elastic = _objective_component_absolute_sums(
            diagonal, lower, increment, rhs, 0.1,
            np.zeros(0), np.zeros(0),
        )
        self.assertEqual(old_cancelled_sum, 0.0)
        self.assertEqual(inertial, 2.0)
        self.assertEqual(rhs_sum, 0.0)
        self.assertEqual(elastic, 0.0)
        self.assertGreater(total, inertial)

    def test_objective_operation_count_includes_block_matvec_work(self):
        total, matvec, dot, energy = _objective_evaluation_operation_count(
            node_count=2,
            block_size=1,
            shear_term_count=1,
            curvature_term_count=1,
            element_energy_operation_allowance=0,
        )
        self.assertEqual(matvec, 6)
        self.assertEqual(dot, 6)
        self.assertEqual(energy, 1)
        self.assertEqual(total, 18)
        total, matvec, dot, energy = _objective_evaluation_operation_count(
            node_count=2,
            block_size=2,
            shear_term_count=0,
            curvature_term_count=0,
            element_energy_operation_allowance=0,
        )
        self.assertEqual(matvec, 28)
        self.assertEqual(dot, 14)
        self.assertEqual(energy, 0)
        self.assertEqual(total, 47)

    def test_decimal_reference_recomputes_symmetric_block_tridiagonal_objective(self):
        diagonal = np.array((((2.0, 0.0), (0.0, 3.0)), ((5.0, 0.0), (0.0, 7.0))))
        lower = np.array((((11.0, 13.0), (17.0, 19.0)),))
        increment = np.array(((1.0, 2.0), (3.0, 4.0)))
        rhs = np.array(((1.0, 2.0), (3.0, 4.0)))
        reference = decimal_block_objective_reference(
            diagonal, lower, increment, rhs, 0.5,
            np.array((2.0, 3.0)), np.array((4.0,)),
        )
        self.assertEqual(reference['inertial_term'], Decimal('416.5'))
        self.assertEqual(reference['rhs_term'], Decimal('-30'))
        self.assertEqual(reference['elastic_term'], Decimal('2.25'))
        self.assertEqual(reference['objective'], Decimal('388.75'))

    def test_decimal_reference_detects_float64_product_rounding(self):
        diagonal = np.array((((0.1,),),))
        lower = np.empty((0, 1, 1), dtype=np.float64)
        increment = np.array(((0.1,),))
        rhs = np.zeros((1, 1), dtype=np.float64)
        reference = decimal_block_objective_reference(
            diagonal, lower, increment, rhs, 1.0,
            np.zeros(0), np.zeros(0),
        )
        inertial_product = diagonal[0, 0, 0] * increment[0, 0]
        float64_objective = 0.5 * np.sum(increment * np.array(((inertial_product,),)))
        product_and_sum_error = abs(
            Decimal.from_float(float(float64_objective)) - reference['objective']
        )
        self.assertGreater(product_and_sum_error, Decimal(0))

    def test_implicit_step_records_decimal_objective_diagnostics(self):
        rod = make_rod(3, curvature=True, stiffness=1e3)
        mass = make_mass(rod)
        state = make_state(rod, velocity_scale=0.5, perturb=True)
        result = implicit_euler_step(
            rod, state, mass, 1.0 / 240.0,
            gravity=np.array((0.0, 0.0, -9.81)),
            options=ImplicitEulerOptions(
                max_iterations=3, relative_tolerance=1e-12,
                absolute_tolerance=1e-15, fixed_nodes=(),
            ),
            include_decimal_objective_reference=True,
        )
        history = result.diagnostics.iteration_history
        self.assertTrue(history)
        current_entries = [
            entry for entry in history
            if entry.get('objective_decimal_abs_error') is not None
        ]
        self.assertTrue(current_entries)
        for entry in current_entries:
            self.assertTrue(np.isfinite(entry['objective_decimal_abs_error']))
            self.assertTrue(np.isfinite(entry['objective_decimal_error_over_estimate']))
        candidate_entries = [
            entry for entry in history
            if entry.get('candidate_objective_decimal_abs_error') is not None
        ]
        for entry in candidate_entries:
            self.assertTrue(np.isfinite(entry['candidate_objective_decimal_abs_error']))
            self.assertTrue(np.isfinite(entry['candidate_objective_decimal_error_over_estimate']))

    def test_operation_count_estimate_covers_fsum_accumulation_difference(self):
        cases = (
            (3, False, 1.0, 2e-4, 1.0 / 120.0, 0.2, 0.0),
            (5, True, 1e3, 1e-5, 1.0 / 240.0, 0.5, -0.5),
            (9, True, 1e5, 2e-6, 1.0 / 120.0, 0.2, 0.5),
            (17, False, 1e2, 5e-5, 1.0 / 480.0, 0.0, -0.25),
            (33, True, 1e4, 1e-6, 1.0 / 240.0, 1.0, 0.25),
        )
        for (
            node_count, curved, stiffness, amplitude, dt,
            velocity_scale, density_gradient,
        ) in cases:
            with self.subTest(
                node_count=node_count, curved=curved,
                stiffness=stiffness, amplitude=amplitude, dt=dt,
                velocity_scale=velocity_scale, density_gradient=density_gradient,
            ):
                rod = make_rod(
                    node_count, curvature=curved, stiffness=stiffness
                )
                density_parameter = np.linspace(0.0, 1.0, node_count)
                nodal_density = 1000.0 * (
                    1.0 + density_gradient * (2.0 * density_parameter - 1.0)
                )
                area, moments = circular_section_properties(0.01)
                mass = lumped_mass_properties_variable_density(
                    rod,
                    nodal_density=nodal_density,
                    cross_section_area=area,
                    second_moments=moments,
                )
                state = make_state(
                    rod, velocity_scale=velocity_scale, perturb=True
                )
                increment = np.zeros((node_count, 6), dtype=np.float64)
                parameter = np.linspace(0.0, 1.0, node_count)
                increment[:, 0] = amplitude * parameter
                increment[:, 4] = -0.3 * amplitude * parameter
                system = assemble_implicit_euler_newton_system(
                    rod,
                    state,
                    mass,
                    dt,
                    gravity=np.array((0.0, 0.0, -9.81)),
                    options=ImplicitEulerOptions(),
                    increment=increment,
                    include_decimal_objective_reference=True,
                )
                objective = float(system["objective"])
                reference = float(system["objective_fsum_reference"])
                accumulation_error = float(
                    system["objective_accumulation_abs_error"]
                )
                estimate = float(system["objective_roundoff_estimate"])
                decimal_reference = float(system["objective_decimal_reference"])
                decimal_error = float(system["objective_decimal_abs_error"])
                fsum_decimal_error = float(system["objective_fsum_decimal_abs_error"])
                self.assertTrue(np.isfinite(reference))
                self.assertTrue(np.isfinite(accumulation_error))
                self.assertTrue(np.isfinite(estimate))
                self.assertTrue(np.isfinite(decimal_reference))
                self.assertTrue(np.isfinite(decimal_error))
                self.assertTrue(np.isfinite(fsum_decimal_error))
                self.assertEqual(system["objective_decimal_reference_precision"], 120)
                self.assertGreaterEqual(accumulation_error, 0.0)
                self.assertGreaterEqual(estimate, 0.0)
                self.assertEqual(
                    accumulation_error, abs(objective - reference)
                )
                self.assertLessEqual(
                    accumulation_error,
                    estimate + 8.0 * np.spacing(max(abs(objective), abs(reference), 1e-300)),
                )
                self.assertLessEqual(
                    decimal_error,
                    estimate + 8.0 * np.spacing(
                        max(abs(objective), abs(decimal_reference), 1e-300)
                    ),
                )


if __name__ == "__main__":
    unittest.main()
