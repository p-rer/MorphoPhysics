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


if __name__ == "__main__":
    unittest.main()
