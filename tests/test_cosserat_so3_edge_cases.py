import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_analytic import (
    so3_left_jacobian_inverse,
)
from experiments.strand_dynamics.cosserat_rod import so3_exp, so3_log


class SO3LeftJacobianEdgeCaseTests(unittest.TestCase):
    def test_left_jacobian_inverse_differential_over_rotation_scales(self):
        direction = np.array((0.3, -0.4, 0.5))
        direction /= np.linalg.norm(direction)
        for angle in (1e-7, 1e-4, 0.1, 0.8, 2.0):
            phi = angle * np.array((0.2, -0.7, 0.5))
            phi /= np.linalg.norm(phi)
            step = min(2e-7, angle * 1e-1)
            plus = so3_exp(step * direction) @ so3_exp(phi)
            minus = so3_exp(-step * direction) @ so3_exp(phi)
            numerical = (so3_log(plus) - so3_log(minus)) / (2.0 * step)
            analytic = so3_left_jacobian_inverse(phi) @ direction
            np.testing.assert_allclose(
                analytic, numerical, rtol=2e-5, atol=2e-7
            )

    def test_small_angle_series_is_finite_and_first_order_consistent(self):
        phi = np.array((2e-9, -3e-9, 4e-9))
        result = so3_left_jacobian_inverse(phi)
        expected = np.eye(3) - 0.5 * np.array((
            (0.0, -phi[2], phi[1]),
            (phi[2], 0.0, -phi[0]),
            (-phi[1], phi[0], 0.0),
        ))
        self.assertTrue(np.all(np.isfinite(result)))
        np.testing.assert_allclose(result, expected, atol=2e-16, rtol=2e-16)


    def test_exponential_logarithm_round_trip_at_small_angles(self):
        for angle in (1e-9, 1e-7, 1e-5, 1e-4):
            phi = angle * np.array((0.2, -0.7, 0.5))
            phi /= np.linalg.norm(phi)
            np.testing.assert_allclose(
                so3_log(so3_exp(phi)), phi, rtol=2e-8, atol=2e-15
            )

    def test_invalid_shape_and_cut_locus_are_rejected(self):
        for value in (
            np.zeros(2),
            np.array((np.inf, 0.0, 0.0)),
            np.array((np.pi, 0.0, 0.0)),
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                so3_left_jacobian_inverse(value)


if __name__ == "__main__":
    unittest.main()
