import unittest

import numpy as np

from experiments.solver_baselines.run_spatial_anisotropy import (
    ORIENTATION_NAMES,
    make_spatial_lattice,
    run_case,
)
from experiments.solver_baselines.linear_chain import SolverConvergenceError


class SpatialAnisotropyTests(unittest.TestCase):
    def make_lattice(self, size=4, width=0.1):
        return make_spatial_lattice(
            size,
            anisotropy_ratio=20.0,
            transition_width=width,
            mass_ratio=3.0,
            stiffness_ratio=10.0,
            seed=1729,
            tolerance=1e-12,
        )

    def test_field_is_deterministic_and_independent_of_preconditioner(self):
        first, first_selected = self.make_lattice()
        second, second_selected = self.make_lattice()
        np.testing.assert_array_equal(first.edge_stiffness, second.edge_stiffness)
        np.testing.assert_array_equal(first.edge_orientation, second.edge_orientation)
        self.assertEqual(first_selected, second_selected)
        self.assertIn(first_selected, (0, 1, 2))

    def test_transition_width_changes_spatial_field(self):
        sharp, _ = self.make_lattice(width=0.0)
        smooth, _ = self.make_lattice(width=0.5)
        self.assertFalse(np.array_equal(sharp.edge_stiffness, smooth.edge_stiffness))

    def test_matrix_free_operator_matches_dense_reference(self):
        lattice, _ = self.make_lattice()
        dense = lattice.dense_stiffness_matrix()
        vector = np.random.default_rng(41).normal(size=lattice.degree_of_freedom_count)
        actual = lattice.stiffness_matvec(vector.reshape(lattice.node_count, 2)).reshape(-1)
        np.testing.assert_allclose(actual, dense @ vector, rtol=1e-12, atol=1e-12)

    def test_all_global_line_preconditioners_are_symmetric_positive(self):
        lattice, _ = self.make_lattice()
        dt = 1.0 / 60.0
        rng = np.random.default_rng(43)
        first = rng.normal(size=lattice.degree_of_freedom_count)
        second = rng.normal(size=lattice.degree_of_freedom_count)
        for orientation, name in enumerate(ORIENTATION_NAMES):
            apply = lattice._line_block_jacobi(dt, orientation)
            lhs = float(first @ apply(second))
            rhs = float(second @ apply(first))
            self.assertAlmostEqual(lhs, rhs, places=9, msg=name)
            self.assertGreater(float(first @ apply(first)), 0.0, msg=name)

    def test_additive_multi_line_preconditioner_is_symmetric_positive(self):
        lattice, _ = self.make_lattice()
        apply = lattice._multi_line_block_jacobi(1.0 / 60.0)
        rng = np.random.default_rng(47)
        first = rng.normal(size=lattice.degree_of_freedom_count)
        second = rng.normal(size=lattice.degree_of_freedom_count)
        self.assertAlmostEqual(
            float(first @ apply(second)),
            float(second @ apply(first)),
            places=9,
        )
        self.assertGreater(float(first @ apply(first)), 0.0)

    def test_additive_multi_line_solution_matches_dense_reference(self):
        dt = 1.0 / 120.0
        lattice, _ = self.make_lattice()
        old_positions = lattice.positions.copy()
        old_velocities = lattice.velocities.copy()
        rhs = (
            lattice.masses[:, None] * old_velocities
            - dt * lattice.stiffness_matvec(old_positions)
        ).reshape(-1)
        expected = np.linalg.solve(lattice.dense_system_matrix(dt), rhs)
        report = lattice.step(dt, preconditioner="multi_line_jacobi")
        np.testing.assert_allclose(
            lattice.velocities.reshape(-1), expected, rtol=1e-10, atol=1e-11
        )
        self.assertLessEqual(report["relative_residual"], lattice.tolerance)

    def test_explicit_line_orientation_matches_dense_implicit_solution(self):
        dt = 1.0 / 120.0
        for orientation in range(3):
            lattice, _ = self.make_lattice()
            old_positions = lattice.positions.copy()
            old_velocities = lattice.velocities.copy()
            rhs = (
                lattice.masses[:, None] * old_velocities
                - dt * lattice.stiffness_matvec(old_positions)
            ).reshape(-1)
            expected = np.linalg.solve(lattice.dense_system_matrix(dt), rhs)
            report = lattice.step(
                dt, preconditioner="line_jacobi", line_orientation=orientation
            )
            np.testing.assert_allclose(
                lattice.velocities.reshape(-1), expected, rtol=1e-10, atol=1e-11
            )
            self.assertLessEqual(report["relative_residual"], lattice.tolerance)

    def test_benchmark_runs_measured_case_with_stiffness_contrast(self):
        result = run_case(
            4,
            anisotropy_ratio=10.0,
            transition_width=0.1,
            mass_ratio=2.0,
            stiffness_ratio=5.0,
            dt=1.0 / 120.0,
            seed=1729,
            steps=1,
            repeats=1,
            warmup_steps=0,
            tolerance=1e-9,
            method="multi_line_jacobi",
        )
        self.assertEqual(result["repeats_completed"], 1)
        self.assertIsNone(result["failure"])
        self.assertTrue(result["finite"])
        self.assertLessEqual(result["max_true_relative_residual"], 1e-9)

    def test_invalid_line_orientation_is_rejected(self):
        lattice, _ = self.make_lattice()
        with self.assertRaises(ValueError):
            lattice.step(1.0 / 60.0, preconditioner="line_jacobi", line_orientation=3)

    def test_failed_solve_preserves_state_for_spatial_field(self):
        lattice, _ = make_spatial_lattice(
            5, anisotropy_ratio=100.0, transition_width=0.1,
            mass_ratio=5.0, stiffness_ratio=10.0, seed=9, tolerance=1e-15,
        )
        lattice.max_iterations = 1
        old_positions = lattice.positions.copy()
        old_velocities = lattice.velocities.copy()
        with self.assertRaises(SolverConvergenceError):
            lattice.step(1.0 / 60.0, preconditioner="line_jacobi", line_orientation=1)
        np.testing.assert_array_equal(lattice.positions, old_positions)
        np.testing.assert_array_equal(lattice.velocities, old_velocities)
        self.assertEqual(lattice.steps, 0)


if __name__ == "__main__":
    unittest.main()
