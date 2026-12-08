import unittest

import numpy as np

from experiments.solver_baselines.lattice_2d import TriangularSpringLattice
from experiments.solver_baselines.linear_chain import SolverConvergenceError


class TwoLevelPreconditionerTests(unittest.TestCase):
    def make_lattice(self, size=3, tolerance=1e-10, max_iterations=None):
        count = size * size
        grid = np.arange(count, dtype=np.float64)
        positions = np.column_stack((
            0.01 * np.sin(0.15 * grid),
            0.01 * np.cos(0.13 * grid),
        ))
        velocities = np.column_stack((
            0.02 * np.cos(0.17 * grid),
            0.015 * np.sin(0.11 * grid),
        ))
        return TriangularSpringLattice(
            size,
            size,
            np.geomspace(1.0, 3.0, count),
            np.geomspace(10.0, 100.0, (size - 1) * (3 * size - 1)),
            positions,
            velocities,
            mass_damping=0.03,
            stiffness_damping=0.002,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )

    @staticmethod
    def dense_prolongation(lattice, groups, coarse_count):
        prolongation = np.zeros(
            (lattice.degree_of_freedom_count, 2 * coarse_count),
            dtype=np.float64,
        )
        for node, group in enumerate(groups):
            prolongation[2 * node, 2 * group] = 1.0
            prolongation[2 * node + 1, 2 * group + 1] = 1.0
        return prolongation

    def test_galerkin_coarse_matrix_matches_dense_reference(self):
        lattice = self.make_lattice(size=3)
        dt = 1.0 / 60.0
        groups, coarse_count = lattice._coarse_grid_map(aggregate_size=2)
        actual = lattice._galerkin_coarse_matrix(dt, groups, coarse_count)
        prolongation = self.dense_prolongation(lattice, groups, coarse_count)
        expected = (
            prolongation.T
            @ lattice.dense_system_matrix(dt)
            @ prolongation
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(len(np.unique(groups)), coarse_count)

    def test_two_level_action_matches_explicit_additive_matrix(self):
        lattice = self.make_lattice(size=3)
        dt = 1.0 / 60.0
        groups, coarse_count = lattice._coarse_grid_map(aggregate_size=2)
        prolongation = self.dense_prolongation(lattice, groups, coarse_count)
        coarse = (
            prolongation.T
            @ lattice.dense_system_matrix(dt)
            @ prolongation
        )

        local_inverse = np.zeros(
            (lattice.degree_of_freedom_count, lattice.degree_of_freedom_count)
        )
        for node, block in enumerate(lattice._system_diagonal_blocks(dt)):
            local_inverse[2*node:2*node+2, 2*node:2*node+2] = np.linalg.inv(block)
        expected = (
            local_inverse
            + prolongation @ np.linalg.solve(coarse, prolongation.T)
        )

        apply = lattice._two_level_block_jacobi(dt)
        rng = np.random.default_rng(61)
        first = rng.normal(size=lattice.degree_of_freedom_count)
        second = rng.normal(size=lattice.degree_of_freedom_count)
        np.testing.assert_allclose(
            apply(first), expected @ first, rtol=1e-11, atol=1e-11
        )
        self.assertAlmostEqual(
            float(first @ apply(second)),
            float(second @ apply(first)),
            places=9,
        )
        self.assertGreater(float(first @ apply(first)), 0.0)

    def test_two_level_pcg_matches_dense_implicit_solution(self):
        lattice = self.make_lattice(size=4)
        dt = 1.0 / 60.0
        old_positions = lattice.positions.copy()
        old_velocities = lattice.velocities.copy()
        rhs = (
            lattice.masses[:, None] * old_velocities
            - dt * lattice.stiffness_matvec(old_positions)
        ).reshape(-1)
        expected = np.linalg.solve(lattice.dense_system_matrix(dt), rhs)
        report = lattice.step(
            dt, preconditioner="two_level_block_jacobi"
        )
        np.testing.assert_allclose(
            lattice.velocities.reshape(-1), expected, rtol=1e-9, atol=1e-10
        )
        self.assertLessEqual(report["relative_residual"], lattice.tolerance)
        self.assertEqual(report["preconditioner"], "two_level_block_jacobi")
        self.assertLessEqual(report["energy_change"], 0.0)

    def test_failed_two_level_solve_rolls_back_state(self):
        lattice = self.make_lattice(size=4, tolerance=1e-15, max_iterations=1)
        dt = 1.0 / 30.0
        old_positions = lattice.positions.copy()
        old_velocities = lattice.velocities.copy()
        with self.assertRaises(SolverConvergenceError):
            lattice.step(dt, preconditioner="two_level_block_jacobi")
        np.testing.assert_array_equal(lattice.positions, old_positions)
        np.testing.assert_array_equal(lattice.velocities, old_velocities)
        self.assertEqual(lattice.steps, 0)

    def test_singleton_aggregation_is_identity_prolongation(self):
        lattice = self.make_lattice(size=3)
        groups, coarse_count = lattice._coarse_grid_map(aggregate_size=1)
        self.assertEqual(coarse_count, lattice.node_count)
        np.testing.assert_array_equal(groups, np.arange(lattice.node_count))



    def test_prepared_two_level_preconditioner_is_reused_across_steps(self):
        lattice = self.make_lattice(size=4)
        dt = 1.0 / 60.0
        prepared = lattice.prepare_preconditioner(
            dt, "two_level_block_jacobi", aggregate_size=2
        )
        for _ in range(3):
            report = lattice.step(
                dt,
                preconditioner="two_level_block_jacobi",
                prepared_preconditioner=prepared,
            )
            self.assertLessEqual(report["relative_residual"], lattice.tolerance)
            self.assertEqual(report["preconditioner"], "two_level_block_jacobi")
        self.assertEqual(lattice.steps, 3)

    def test_prepared_preconditioner_rejects_wrong_owner_or_timestep(self):
        lattice = self.make_lattice(size=3)
        dt = 1.0 / 60.0
        prepared = lattice.prepare_preconditioner(
            dt, "two_level_block_jacobi"
        )
        other = self.make_lattice(size=3)
        with self.assertRaises(ValueError):
            other.step(
                dt,
                preconditioner="two_level_block_jacobi",
                prepared_preconditioner=prepared,
            )
        with self.assertRaises(ValueError):
            lattice.step(
                1.0 / 30.0,
                preconditioner="two_level_block_jacobi",
                prepared_preconditioner=prepared,
            )


    def test_multilevel_action_matches_dense_additive_reference(self):
        lattice = self.make_lattice(size=5)
        dt = 1.0 / 60.0
        fine_matrix = lattice.dense_system_matrix(dt)
        expected = np.zeros_like(fine_matrix)
        for node, block in enumerate(lattice._system_diagonal_blocks(dt)):
            expected[2*node:2*node+2, 2*node:2*node+2] = np.linalg.inv(block)

        local_inverse = expected.copy()
        for aggregate_size in (2, 4):
            groups, coarse_count = lattice._coarse_grid_map(aggregate_size)
            prolongation = self.dense_prolongation(
                lattice, groups, coarse_count
            )
            coarse_matrix = prolongation.T @ fine_matrix @ prolongation
            coarse_inverse = np.zeros_like(coarse_matrix)
            for group in range(coarse_count):
                block = slice(2*group, 2*group+2)
                coarse_inverse[block, block] = np.linalg.inv(
                    coarse_matrix[block, block]
                )
            expected += prolongation @ coarse_inverse @ prolongation.T

        rng = np.random.default_rng(67)
        first = rng.normal(size=lattice.degree_of_freedom_count)
        second = rng.normal(size=lattice.degree_of_freedom_count)
        for weight in (0.025, 0.1, 0.25, 1.0):
            with self.subTest(coarse_weight=weight):
                apply = lattice._multilevel_block_jacobi(
                    dt, (2, 4), coarse_weight=weight
                )
                actual_matrix = (
                    expected - local_inverse
                ) * weight + local_inverse
                np.testing.assert_allclose(
                    apply(first), actual_matrix @ first, rtol=1e-11, atol=1e-11
                )
                self.assertAlmostEqual(
                    float(first @ apply(second)),
                    float(second @ apply(first)),
                    places=9,
                )
                self.assertGreater(float(first @ apply(first)), 0.0)

    def test_multilevel_prepared_pcg_matches_dense_reference(self):
        lattice = self.make_lattice(size=5)
        dt = 1.0 / 60.0
        old_positions = lattice.positions.copy()
        old_velocities = lattice.velocities.copy()
        rhs = (
            lattice.masses[:, None] * old_velocities
            - dt * lattice.stiffness_matvec(old_positions)
        ).reshape(-1)
        expected = np.linalg.solve(lattice.dense_system_matrix(dt), rhs)
        prepared = lattice.prepare_preconditioner(
            dt,
            "multilevel_block_jacobi",
            multilevel_aggregate_sizes=(2, 4),
        )
        report = lattice.step(
            dt,
            preconditioner="multilevel_block_jacobi",
            prepared_preconditioner=prepared,
        )
        np.testing.assert_allclose(
            lattice.velocities.reshape(-1), expected, rtol=1e-9, atol=1e-10
        )
        self.assertLessEqual(report["relative_residual"], lattice.tolerance)
        self.assertEqual(report["preconditioner"], "multilevel_block_jacobi")
        self.assertLessEqual(report["energy_change"], 0.0)

    def test_multilevel_preconditioner_rejects_repeated_aggregate_levels(self):
        lattice = self.make_lattice(size=4)
        with self.assertRaises(ValueError):
            lattice.prepare_preconditioner(
                1.0 / 60.0,
                "multilevel_block_jacobi",
                multilevel_aggregate_sizes=(2, 2, 4),
            )


    def q1_dense_prolongation(self, coarse_ids, weights, coarse_count):
        node_count = coarse_ids.shape[0]
        prolongation = np.zeros((2 * node_count, 2 * coarse_count))
        for node in range(node_count):
            for slot in range(coarse_ids.shape[1]):
                group = int(coarse_ids[node, slot])
                weight = float(weights[node, slot])
                if group < 0 or weight == 0.0:
                    continue
                prolongation[2*node, 2*group] += weight
                prolongation[2*node+1, 2*group+1] += weight
        return prolongation

    def test_q1_interpolation_preserves_constants_and_matches_galerkin_diagonal(self):
        lattice = self.make_lattice(size=5)
        dt = 1.0 / 60.0
        for aggregate_size in (2, 3):
            ids, weights, coarse_count = lattice._q1_coarse_map(aggregate_size)
            np.testing.assert_allclose(
                np.sum(weights, axis=1), 1.0, rtol=0.0, atol=1e-14
            )
            prolongation = self.q1_dense_prolongation(ids, weights, coarse_count)
            expected_columns = np.linalg.matrix_rank(prolongation)
            self.assertEqual(expected_columns, 2 * coarse_count)
            coarse_dense = (
                prolongation.T
                @ lattice.dense_system_matrix(dt)
                @ prolongation
            )
            actual_blocks = lattice._q1_coarse_diagonal_blocks(
                dt, ids, weights, coarse_count
            )
            for group in range(coarse_count):
                block = slice(2*group, 2*group+2)
                np.testing.assert_allclose(
                    actual_blocks[group],
                    coarse_dense[block, block],
                    rtol=1e-12,
                    atol=1e-12,
                )

    def test_q1_coarse_action_matches_dense_block_diagonal_reference(self):
        lattice = self.make_lattice(size=5)
        dt = 1.0 / 60.0
        ids, weights, coarse_count = lattice._q1_coarse_map(2)
        prolongation = self.q1_dense_prolongation(ids, weights, coarse_count)
        coarse_dense = (
            prolongation.T
            @ lattice.dense_system_matrix(dt)
            @ prolongation
        )
        inverse_blocks = np.zeros_like(coarse_dense)
        for group in range(coarse_count):
            block = slice(2*group, 2*group+2)
            inverse_blocks[block, block] = np.linalg.inv(
                coarse_dense[block, block]
            )
        expected = prolongation @ inverse_blocks @ prolongation.T

        apply = lattice._q1_coarse_correction(dt, 2)
        rng = np.random.default_rng(79)
        first = rng.normal(size=lattice.degree_of_freedom_count)
        second = rng.normal(size=lattice.degree_of_freedom_count)
        np.testing.assert_allclose(
            apply(first), expected @ first, rtol=1e-11, atol=1e-11
        )
        self.assertAlmostEqual(
            float(first @ apply(second)),
            float(second @ apply(first)),
            places=9,
        )
        self.assertGreater(float(first @ apply(first)), 0.0)

    def test_q1_multilevel_prepared_pcg_matches_dense_reference(self):
        lattice = self.make_lattice(size=5)
        dt = 1.0 / 60.0
        old_positions = lattice.positions.copy()
        old_velocities = lattice.velocities.copy()
        rhs = (
            lattice.masses[:, None] * old_velocities
            - dt * lattice.stiffness_matvec(old_positions)
        ).reshape(-1)
        expected = np.linalg.solve(lattice.dense_system_matrix(dt), rhs)
        prepared = lattice.prepare_preconditioner(
            dt,
            "q1_multilevel_block_jacobi",
            multilevel_aggregate_sizes=(2, 4),
            multilevel_coarse_weight=0.1,
        )
        report = lattice.step(
            dt,
            preconditioner="q1_multilevel_block_jacobi",
            prepared_preconditioner=prepared,
        )
        np.testing.assert_allclose(
            lattice.velocities.reshape(-1), expected, rtol=1e-9, atol=1e-10
        )
        self.assertLessEqual(report["relative_residual"], lattice.tolerance)
        self.assertEqual(report["preconditioner"], "q1_multilevel_block_jacobi")

if __name__ == "__main__":
    unittest.main()
