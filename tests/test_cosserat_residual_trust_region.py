import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_residual_trust_region import (
    solve_residual_trust_region,
)


class CosseratResidualTrustRegionTests(unittest.TestCase):
    def test_indefinite_square_and_rectangular_systems_satisfy_kkt(self):
        generator = np.random.default_rng(1729)
        for size in (2, 6, 12):
            random_matrix = generator.normal(size=(size, size))
            orthogonal, _ = np.linalg.qr(random_matrix)
            eigenvalues = np.linspace(-2.0, 3.0, size)
            jacobian = orthogonal @ np.diag(eigenvalues) @ orthogonal.T
            residual = generator.normal(size=size)
            for radius in (0.01, 0.5, 10.0):
                with self.subTest(size=size, radius=radius):
                    result = solve_residual_trust_region(
                        jacobian, residual, radius
                    )
                    self.assertLessEqual(
                        result.step_norm, radius * (1.0 + 1e-10)
                    )
                    self.assertGreaterEqual(result.predicted_reduction, 0.0)
                    self.assertTrue(np.all(np.isfinite(result.step)))
                    if result.multiplier > 0.0:
                        self.assertAlmostEqual(
                            result.step_norm, radius, delta=2e-10
                        )
                    stationarity_scale = (
                        np.linalg.norm(jacobian.T @ residual)
                        + (
                            np.linalg.norm(jacobian, ord=2) ** 2
                            + abs(result.multiplier)
                        ) * result.step_norm
                    )
                    self.assertGreater(stationarity_scale, 0.0)
                    self.assertLessEqual(
                        result.stationarity_norm, 2e-10 * stationarity_scale
                    )

    def test_positive_definite_and_rank_deficient_cases(self):
        generator = np.random.default_rng(1730)
        for size in (2, 6, 12):
            random_matrix = generator.normal(size=(size, size))
            positive_definite = random_matrix.T @ random_matrix + 0.1 * np.eye(size)
            rank_deficient = random_matrix.copy()
            rank_deficient[-1] = rank_deficient[0]
            residual = generator.normal(size=size)
            for jacobian in (positive_definite, rank_deficient):
                result = solve_residual_trust_region(
                    jacobian, residual, radius=0.5
                )
                self.assertLessEqual(result.step_norm, 0.5 * (1.0 + 1e-10))
                self.assertGreaterEqual(result.predicted_reduction, 0.0)
                self.assertTrue(np.all(np.isfinite(result.step)))
            self.assertEqual(
                solve_residual_trust_region(
                    rank_deficient, residual, radius=10.0
                ).numerical_rank,
                size - 1,
            )

    def test_rectangular_and_zero_jacobians(self):
        generator = np.random.default_rng(1731)
        rectangular = generator.normal(size=(5, 3))
        residual = generator.normal(size=5)
        result = solve_residual_trust_region(
            rectangular, residual, radius=0.2
        )
        self.assertLessEqual(result.step_norm, 0.2 * (1.0 + 1e-10))
        self.assertGreaterEqual(result.predicted_reduction, 0.0)
        stationarity_scale = (
            np.linalg.norm(rectangular.T @ residual)
            + (
                np.linalg.norm(rectangular, ord=2) ** 2
                + abs(result.multiplier)
            ) * result.step_norm
        )
        self.assertGreater(stationarity_scale, 0.0)
        self.assertLessEqual(
            result.stationarity_norm, 2e-10 * stationarity_scale
        )

        zero = solve_residual_trust_region(
            np.zeros((3, 2)), np.array((1.0, -2.0, 0.5)), radius=0.1
        )
        self.assertEqual(zero.numerical_rank, 0)
        self.assertEqual(zero.step_norm, 0.0)
        self.assertEqual(zero.predicted_reduction, 0.0)
        self.assertFalse(zero.boundary_active)

    def test_unconstrained_least_squares_solution_is_not_artificially_limited(self):
        jacobian = np.diag((1.0, 2.0, 4.0))
        residual = np.array((0.2, -0.4, 0.1))
        expected = -np.linalg.solve(jacobian, residual)
        result = solve_residual_trust_region(
            jacobian, residual, radius=10.0
        )
        self.assertFalse(result.boundary_active)
        self.assertEqual(result.multiplier, 0.0)
        np.testing.assert_allclose(result.step, expected, rtol=1e-13, atol=1e-13)

    def test_small_radius_uses_relative_boundary_tolerance(self):
        jacobian = np.diag((1.0, 2.0, 4.0))
        residual = np.ones(3)
        radius = 1e-8
        result = solve_residual_trust_region(
            jacobian, residual, radius, relative_tolerance=1e-10
        )
        self.assertTrue(result.boundary_active)
        self.assertLessEqual(result.step_norm, radius)
        self.assertLessEqual(
            (radius - result.step_norm) / radius, 2e-10
        )

    def test_common_residual_scaling_preserves_boundary_step(self):
        jacobian = np.diag((1.0, 2.0, 4.0))
        residual = np.array((1.0, -0.5, 0.25))
        radius = 0.01
        reference = solve_residual_trust_region(jacobian, residual, radius)
        self.assertTrue(reference.boundary_active)

        for factor in (1e-8, 1e8):
            with self.subTest(factor=factor):
                result = solve_residual_trust_region(
                    factor * jacobian, factor * residual, radius
                )
                self.assertTrue(result.boundary_active)
                np.testing.assert_allclose(
                    result.step, reference.step, rtol=2e-10, atol=2e-12
                )
                self.assertAlmostEqual(
                    result.multiplier / (factor * factor),
                    reference.multiplier,
                    delta=2e-10 * reference.multiplier,
                )
                self.assertAlmostEqual(
                    result.predicted_reduction / (factor * factor),
                    reference.predicted_reduction,
                    delta=2e-10 * reference.predicted_reduction,
                )
                scale = (
                    np.linalg.norm((factor * jacobian).T @ (factor * residual))
                    + (
                        np.linalg.norm(factor * jacobian, ord=2) ** 2
                        + abs(result.multiplier)
                    ) * result.step_norm
                )
                self.assertLessEqual(
                    result.stationarity_norm / scale, 2e-10
                )

    def test_rejects_unconverged_multiplier_bisection(self):
        jacobian = np.diag((1.0, 2.0, 4.0))
        residual = np.ones(3)
        with self.assertRaisesRegex(
            FloatingPointError, "multiplier bisection did not converge"
        ):
            solve_residual_trust_region(
                jacobian, residual, radius=0.01, max_iterations=1
            )

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            solve_residual_trust_region(np.eye(2), np.ones(2), 0.0)
        with self.assertRaises(ValueError):
            solve_residual_trust_region(np.eye(2), np.ones(3), 1.0)
        with self.assertRaises(ValueError):
            solve_residual_trust_region(
                np.array(((1.0, np.nan), (0.0, 1.0))),
                np.ones(2),
                1.0,
            )


if __name__ == "__main__":
    unittest.main()
