import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_quadratic_trust_region import (
    solve_quadratic_trust_region,
)


class CosseratQuadraticTrustRegionTests(unittest.TestCase):
    def _assert_kkt(self, hessian, gradient, radius, result):
        self.assertLessEqual(result.step_norm, radius * (1.0 + 2e-10))
        self.assertGreaterEqual(result.predicted_reduction, 0.0)
        stationarity = hessian @ result.step + gradient + result.multiplier * result.step
        hessian_norm = np.linalg.norm(hessian, ord=2)
        stationarity_scale = max(
            np.linalg.norm(gradient)
            + (hessian_norm + abs(result.multiplier)) * result.step_norm,
            np.finfo(np.float64).tiny,
        )
        curvature_scale = max(
            hessian_norm, abs(result.multiplier), np.finfo(np.float64).tiny
        )
        complementarity_scale = max(
            abs(result.multiplier) * radius, np.finfo(np.float64).tiny
        )
        self.assertLessEqual(
            np.linalg.norm(stationarity), 2e-9 * stationarity_scale
        )
        self.assertGreaterEqual(
            np.min(np.linalg.eigvalsh(hessian)) + result.multiplier,
            -2e-10 * curvature_scale,
        )
        self.assertLessEqual(
            abs(result.multiplier * (result.step_norm - radius)),
            2e-9 * complementarity_scale,
        )

    def test_positive_definite_interior_and_boundary(self):
        hessian = np.diag((1.0, 2.0, 4.0))
        gradient = np.array((0.2, -0.4, 0.1))
        interior = solve_quadratic_trust_region(hessian, gradient, 10.0)
        expected = -np.linalg.solve(hessian, gradient)
        self.assertFalse(interior.boundary_active)
        np.testing.assert_allclose(interior.step, expected, rtol=1e-13, atol=1e-13)
        boundary = solve_quadratic_trust_region(hessian, gradient, 0.05)
        self.assertTrue(boundary.boundary_active)
        self._assert_kkt(hessian, gradient, 0.05, boundary)

    def test_indefinite_hard_case(self):
        hessian = np.diag((-2.0, 1.0))
        gradient = np.array((0.0, -0.5))
        radius = 1.0
        result = solve_quadratic_trust_region(hessian, gradient, radius)
        self.assertTrue(result.hard_case)
        self.assertFalse(result.multiplier_resolution_limited)
        self.assertAlmostEqual(result.multiplier, 2.0, places=12)
        self.assertAlmostEqual(result.step_norm, radius, places=12)
        self._assert_kkt(hessian, gradient, radius, result)

    def test_multiplier_resolution_limited_near_hard_case(self):
        hessian = np.diag((-1e12, 1.0, 2.0))
        gradient = np.array((3e-8, 1e6, 0.0))
        radius = 0.1
        result = solve_quadratic_trust_region(hessian, gradient, radius)

        self.assertTrue(result.boundary_active)
        self.assertFalse(result.hard_case)
        self.assertFalse(result.multiplier_resolution_limited)
        self.assertGreater(result.multiplier_shift, 0.0)
        self.assertAlmostEqual(result.multiplier, 1e12, delta=2e-4)
        self.assertAlmostEqual(result.step_norm, radius, delta=2e-14)
        self.assertLess(result.step[0], 0.0)
        self._assert_kkt(hessian, gradient, radius, result)

    def test_multiplier_resolution_limited_between_adjacent_secular_values(self):
        lower_multiplier = 1e12
        multiplier_spacing = np.nextafter(lower_multiplier, np.inf) - lower_multiplier
        unresolved_increment = 10.5 * multiplier_spacing
        hessian = np.diag((-lower_multiplier, 1.0, 2.0))
        gradient = np.array((0.1 * unresolved_increment, 0.0, 0.0))
        radius = 0.1

        result = solve_quadratic_trust_region(hessian, gradient, radius)

        self.assertTrue(result.boundary_active)
        self.assertFalse(result.hard_case)
        self.assertFalse(result.multiplier_resolution_limited)
        self.assertGreater(result.multiplier_shift, 0.0)
        self.assertAlmostEqual(
            result.multiplier_shift, unresolved_increment, delta=2e-15
        )
        self.assertAlmostEqual(
            result.multiplier,
            lower_multiplier + unresolved_increment,
            delta=multiplier_spacing,
        )
        self.assertAlmostEqual(result.step_norm, radius, delta=2e-14)
        self.assertLess(result.step[0], 0.0)
        self._assert_kkt(hessian, gradient, radius, result)

    def test_indefinite_regular_boundary_case(self):
        hessian = np.diag((-2.0, 1.0))
        gradient = np.array((0.4, -0.5))
        radius = 0.7
        result = solve_quadratic_trust_region(hessian, gradient, radius)
        self.assertTrue(result.boundary_active)
        self.assertFalse(result.multiplier_resolution_limited)
        self._assert_kkt(hessian, gradient, radius, result)

    def test_nearly_singular_positive_definite_zero_gradient_is_interior(self):
        hessian = np.diag((1.0, 1e-16))
        gradient = np.zeros(2)
        radius = 1.0
        result = solve_quadratic_trust_region(hessian, gradient, radius)
        self.assertFalse(result.hard_case)
        self.assertFalse(result.boundary_active)
        self.assertEqual(result.multiplier, 0.0)
        np.testing.assert_array_equal(result.step, np.zeros(2))
        self.assertEqual(result.predicted_reduction, 0.0)
        self._assert_kkt(hessian, gradient, radius, result)

    def test_positive_semidefinite_singular_hard_case(self):
        hessian = np.diag((0.0, 2.0))
        gradient = np.array((0.0, -0.5))
        result = solve_quadratic_trust_region(hessian, gradient, 1.0)
        self.assertTrue(result.hard_case)
        self.assertEqual(result.multiplier, 0.0)
        self._assert_kkt(hessian, gradient, 1.0, result)

    def test_singular_hard_case_regular_component_on_boundary(self):
        hessian = np.diag((0.0, 2.0))
        gradient = np.array((0.0, -2.0))
        radius = 1.0
        result = solve_quadratic_trust_region(hessian, gradient, radius)
        self.assertTrue(result.hard_case)
        self.assertTrue(result.boundary_active)
        self.assertAlmostEqual(result.step_norm, radius, places=14)
        np.testing.assert_allclose(result.step, np.array((0.0, 1.0)), atol=1e-14)
        self._assert_kkt(hessian, gradient, radius, result)

    def test_common_objective_scaling_preserves_boundary_step(self):
        hessian = np.diag((1.0, 2.0, 4.0))
        gradient = np.array((0.2, -0.4, 0.1))
        radius = 0.05
        reference = solve_quadratic_trust_region(hessian, gradient, radius)
        self.assertTrue(reference.boundary_active)

        for factor in (1e-16, 1e16):
            with self.subTest(factor=factor):
                result = solve_quadratic_trust_region(
                    factor * hessian, factor * gradient, radius
                )
                self.assertTrue(result.boundary_active)
                np.testing.assert_allclose(
                    result.step, reference.step, rtol=2e-10, atol=2e-12
                )
                self.assertAlmostEqual(
                    result.multiplier / factor,
                    reference.multiplier,
                    delta=2e-10 * reference.multiplier,
                )
                self.assertAlmostEqual(
                    result.predicted_reduction / factor,
                    reference.predicted_reduction,
                    delta=2e-10 * reference.predicted_reduction,
                )
                self._assert_kkt(
                    factor * hessian, factor * gradient, radius, result
                )

    def test_common_scaling_preserves_indefinite_hard_case(self):
        hessian = np.diag((-2.0, 1.0))
        gradient = np.array((0.0, -0.5))
        radius = 1.0
        reference = solve_quadratic_trust_region(hessian, gradient, radius)
        self.assertTrue(reference.hard_case)

        for factor in (1e-16, 1e16):
            with self.subTest(factor=factor):
                result = solve_quadratic_trust_region(
                    factor * hessian, factor * gradient, radius
                )
                self.assertTrue(result.hard_case)
                np.testing.assert_allclose(
                    result.step, reference.step, rtol=2e-10, atol=2e-12
                )
                self.assertAlmostEqual(
                    result.multiplier / factor,
                    reference.multiplier,
                    delta=2e-10 * reference.multiplier,
                )
                self.assertAlmostEqual(
                    result.predicted_reduction / factor,
                    reference.predicted_reduction,
                    delta=2e-10 * reference.predicted_reduction,
                )
                self._assert_kkt(
                    factor * hessian, factor * gradient, radius, result
                )

    def test_rejects_asymmetric_and_invalid_inputs(self):
        with self.assertRaises(ValueError):
            solve_quadratic_trust_region(np.array(((1.0, 1.0), (0.0, 1.0))), np.ones(2), 1.0)
        with self.assertRaises(ValueError):
            solve_quadratic_trust_region(np.eye(2), np.ones(3), 1.0)
        with self.assertRaises(ValueError):
            solve_quadratic_trust_region(np.eye(2), np.ones(2), 0.0)


if __name__ == "__main__":
    unittest.main()
