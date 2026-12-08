import unittest

import numpy as np

from experiments.solver_baselines.chebyshev import chebyshev_semi_iteration
from experiments.solver_baselines.linear_chain import conjugate_gradient


class ChebyshevSemiIterationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        orthogonal, _ = np.linalg.qr(rng.normal(size=(10, 10)))
        eigenvalues = np.geomspace(1.0, 30.0, 10)
        self.matrix = orthogonal @ np.diag(eigenvalues) @ orthogonal.T
        self.rhs = rng.normal(size=10)
        self.diagonal = np.diag(self.matrix).copy()
        inverse_sqrt = 1.0 / np.sqrt(self.diagonal)
        symmetric_preconditioned = (
            inverse_sqrt[:, None] * self.matrix * inverse_sqrt[None, :]
        )
        spectrum = np.linalg.eigvalsh(symmetric_preconditioned)
        self.bounds = (0.9 * float(spectrum[0]), 1.1 * float(spectrum[-1]))

    def apply_jacobi(self, residual):
        return residual / self.diagonal

    def test_jacobi_preconditioned_solution_matches_dense_reference(self):
        result = chebyshev_semi_iteration(
            lambda vector: self.matrix @ vector,
            self.rhs,
            self.bounds,
            preconditioner_solve=self.apply_jacobi,
            preconditioner_name="jacobi",
            iterations=80,
            tolerance=1e-10,
        )
        expected = np.linalg.solve(self.matrix, self.rhs)
        np.testing.assert_allclose(result.solution, expected, rtol=1e-9, atol=1e-10)
        self.assertTrue(result.converged)
        self.assertLessEqual(result.relative_residual, 1e-10)
        self.assertEqual(result.iterations, 80)
        self.assertEqual(result.method, "chebyshev")
        self.assertEqual(result.preconditioner, "jacobi")

    def test_chebyshev_and_pcg_agree_on_same_spd_system(self):
        chebyshev = chebyshev_semi_iteration(
            lambda vector: self.matrix @ vector,
            self.rhs,
            self.bounds,
            preconditioner_solve=self.apply_jacobi,
            preconditioner_name="jacobi",
            iterations=80,
            tolerance=1e-10,
        )
        cg = conjugate_gradient(
            lambda vector: self.matrix @ vector,
            self.rhs,
            self.diagonal,
            tolerance=1e-10,
        )
        self.assertTrue(chebyshev.converged)
        self.assertTrue(cg.converged)
        np.testing.assert_allclose(
            chebyshev.solution, cg.solution, rtol=1e-9, atol=1e-10
        )

    def test_block_preconditioned_system_matches_dense_reference(self):
        rng = np.random.default_rng(29)
        blocks = []
        for _ in range(3):
            value = rng.normal(size=(2, 2))
            blocks.append(value.T @ value + np.eye(2))
        preconditioner_matrix = np.zeros((6, 6))
        for index, block in enumerate(blocks):
            preconditioner_matrix[2*index:2*index+2, 2*index:2*index+2] = block

        orthogonal, _ = np.linalg.qr(rng.normal(size=(6, 6)))
        matrix = orthogonal @ np.diag(np.geomspace(0.5, 20.0, 6)) @ orthogonal.T
        eigenvalues, eigenvectors = np.linalg.eigh(preconditioner_matrix)
        inverse_sqrt = (
            eigenvectors * (1.0 / np.sqrt(eigenvalues))[None, :]
        ) @ eigenvectors.T
        symmetric_preconditioned = inverse_sqrt @ matrix @ inverse_sqrt
        spectrum = np.linalg.eigvalsh(symmetric_preconditioned)
        bounds = (0.9 * float(spectrum[0]), 1.1 * float(spectrum[-1]))
        rhs = rng.normal(size=6)

        def apply_block_jacobi(residual):
            return np.linalg.solve(preconditioner_matrix, residual)

        result = chebyshev_semi_iteration(
            lambda vector: matrix @ vector,
            rhs,
            bounds,
            preconditioner_solve=apply_block_jacobi,
            preconditioner_name="block_jacobi",
            iterations=100,
            tolerance=1e-10,
        )
        expected = np.linalg.solve(matrix, rhs)
        np.testing.assert_allclose(result.solution, expected, rtol=1e-9, atol=1e-10)
        self.assertTrue(result.converged)

    def test_insufficient_fixed_budget_reports_nonconvergence(self):
        result = chebyshev_semi_iteration(
            lambda vector: self.matrix @ vector,
            self.rhs,
            self.bounds,
            preconditioner_solve=self.apply_jacobi,
            preconditioner_name="jacobi",
            iterations=2,
            tolerance=1e-12,
        )
        self.assertFalse(result.converged)
        self.assertGreater(result.relative_residual, 1e-12)

    def test_invalid_spectral_bounds_are_rejected(self):
        for bounds in ((0.0, 1.0), (-1.0, 2.0), (2.0, 1.0), (1.0, float("inf"))):
            with self.subTest(bounds=bounds):
                with self.assertRaises(ValueError):
                    chebyshev_semi_iteration(
                        lambda vector: self.matrix @ vector,
                        self.rhs,
                        bounds,
                    )

    def test_zero_rhs_returns_zero_solution(self):
        result = chebyshev_semi_iteration(
            lambda vector: self.matrix @ vector,
            np.zeros_like(self.rhs),
            self.bounds,
            iterations=5,
        )
        np.testing.assert_array_equal(result.solution, 0.0)
        self.assertTrue(result.converged)
        self.assertEqual(result.iterations, 0)



    def test_implicit_triangular_lattice_step_matches_dense_reference(self):
        from experiments.solver_baselines.lattice_2d import TriangularSpringLattice

        size = 3
        count = size * size
        grid = np.arange(count, dtype=np.float64)
        positions = np.column_stack((
            0.01 * np.sin(0.15 * grid),
            0.01 * np.cos(0.13 * grid),
        ))
        lattice = TriangularSpringLattice(
            size,
            size,
            np.ones(count),
            5.0,
            positions,
            np.zeros_like(positions),
            mass_damping=0.02,
            stiffness_damping=0.001,
            tolerance=1e-9,
            max_iterations=120,
        )
        dt = 1.0 / 60.0
        system = lattice.dense_system_matrix(dt)
        blocks = lattice._system_diagonal_blocks(dt)
        inverse_sqrt = np.zeros_like(system)
        for index, block in enumerate(blocks):
            values, vectors = np.linalg.eigh(block)
            root = (vectors * (1.0 / np.sqrt(values))[None, :]) @ vectors.T
            inverse_sqrt[2*index:2*index+2, 2*index:2*index+2] = root
        symmetric_preconditioned = inverse_sqrt @ system @ inverse_sqrt
        eigenvalues = np.linalg.eigvalsh(symmetric_preconditioned)
        bounds = (0.9 * float(eigenvalues[0]), 1.1 * float(eigenvalues[-1]))
        rhs = (
            lattice.masses[:, None] * lattice.velocities
            - dt * lattice.stiffness_matvec(lattice.positions)
        ).reshape(-1)
        expected = np.linalg.solve(system, rhs)

        report = lattice.step(
            dt,
            preconditioner="block_jacobi",
            solver="chebyshev",
            spectral_bounds=bounds,
        )
        np.testing.assert_allclose(
            lattice.velocities.reshape(-1), expected, rtol=1e-8, atol=1e-9
        )
        self.assertEqual(report["solver"], "chebyshev")
        self.assertLessEqual(report["relative_residual"], lattice.tolerance)
        self.assertLessEqual(report["energy_change"], 0.0)

    def test_chebyshev_failed_step_rolls_back_lattice_state(self):
        from experiments.solver_baselines.lattice_2d import TriangularSpringLattice
        from experiments.solver_baselines.linear_chain import SolverConvergenceError

        size = 3
        count = size * size
        positions = np.zeros((count, 2), dtype=np.float64)
        positions[:, 0] = np.linspace(0.0, 0.01, count)
        lattice = TriangularSpringLattice(
            size, size, np.ones(count), 10.0, positions,
            np.zeros_like(positions), tolerance=1e-14, max_iterations=1,
        )
        dt = 1.0 / 30.0
        system = lattice.dense_system_matrix(dt)
        blocks = lattice._system_diagonal_blocks(dt)
        inverse_sqrt = np.zeros_like(system)
        for index, block in enumerate(blocks):
            values, vectors = np.linalg.eigh(block)
            root = (vectors * (1.0 / np.sqrt(values))[None, :]) @ vectors.T
            inverse_sqrt[2*index:2*index+2, 2*index:2*index+2] = root
        eigenvalues = np.linalg.eigvalsh(inverse_sqrt @ system @ inverse_sqrt)
        bounds = (0.9 * float(eigenvalues[0]), 1.1 * float(eigenvalues[-1]))
        old_positions = lattice.positions.copy()
        old_velocities = lattice.velocities.copy()
        with self.assertRaises(SolverConvergenceError):
            lattice.step(
                dt,
                preconditioner="block_jacobi",
                solver="chebyshev",
                spectral_bounds=bounds,
            )
        np.testing.assert_array_equal(lattice.positions, old_positions)
        np.testing.assert_array_equal(lattice.velocities, old_velocities)
        self.assertEqual(lattice.steps, 0)


    def test_underestimated_upper_bound_is_exposed_by_true_residual(self):
        inverse_sqrt = 1.0 / np.sqrt(self.diagonal)
        symmetric_preconditioned = (
            inverse_sqrt[:, None] * self.matrix * inverse_sqrt[None, :]
        )
        exact_upper = float(np.linalg.eigvalsh(symmetric_preconditioned)[-1])
        invalid_bounds = (self.bounds[0], 0.5 * exact_upper)
        result = chebyshev_semi_iteration(
            lambda vector: self.matrix @ vector,
            self.rhs,
            invalid_bounds,
            preconditioner_solve=self.apply_jacobi,
            preconditioner_name="jacobi",
            iterations=12,
            tolerance=1e-10,
        )
        self.assertFalse(result.converged)
        self.assertGreater(result.relative_residual, 1e-10)
        self.assertTrue(np.all(np.isfinite(result.solution)))

if __name__ == "__main__":
    unittest.main()
