import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_rotational_inertia import (
    advance_orientation_world,
    gyroscopic_torque,
    gyroscopic_torque_omega_jacobian,
    rotational_eom_jacobians,
    rotational_eom_residual,
    spatial_inertia,
    spatial_inertia_directional_derivative,
)
from experiments.strand_dynamics.cosserat_rod import so3_exp


class CosseratRotationalInertiaOracleTests(unittest.TestCase):
    def setUp(self):
        self.rotation = so3_exp(np.array((0.43, -0.27, 0.19)))
        self.body_inertia = np.array((
            (0.31, 0.025, -0.012),
            (0.025, 0.47, 0.018),
            (-0.012, 0.018, 0.62),
        ))
        self.omega = np.array((0.71, -0.38, 0.52))
        self.alpha = np.array((-0.24, 0.33, 0.17))
        self.torque = np.array((0.13, -0.21, 0.08))

    def test_spatial_inertia_is_symmetric_positive_definite_and_covariant(self):
        inertia = spatial_inertia(self.rotation, self.body_inertia)
        np.testing.assert_allclose(inertia, inertia.T, atol=2e-15, rtol=2e-15)
        self.assertGreater(float(np.linalg.eigvalsh(inertia)[0]), 0.0)

        superposed = so3_exp(np.array((-0.16, 0.29, 0.37)))
        transformed = spatial_inertia(
            superposed @ self.rotation, self.body_inertia
        )
        np.testing.assert_allclose(
            transformed,
            superposed @ inertia @ superposed.T,
            atol=3e-15,
            rtol=3e-15,
        )

    def test_spatial_inertia_directional_derivative_matches_central_difference(self):
        direction = np.array((-0.29, 0.41, 0.23))
        step = 2e-6
        plus = so3_exp(step * direction) @ self.rotation
        minus = so3_exp(-step * direction) @ self.rotation
        finite_difference = (
            spatial_inertia(plus, self.body_inertia)
            - spatial_inertia(minus, self.body_inertia)
        ) / (2.0 * step)
        analytic = spatial_inertia_directional_derivative(
            self.rotation, self.body_inertia, direction
        )
        np.testing.assert_allclose(
            analytic, finite_difference, atol=2e-10, rtol=2e-9
        )

    def test_gyroscopic_torque_is_power_orthogonal_and_zero_for_spherical_inertia(self):
        gyro = gyroscopic_torque(
            self.rotation, self.body_inertia, self.omega
        )
        self.assertAlmostEqual(float(self.omega @ gyro), 0.0, delta=2e-15)

        spherical = np.eye(3) * 0.37
        np.testing.assert_allclose(
            gyroscopic_torque(self.rotation, spherical, self.omega),
            np.zeros(3),
            atol=2e-16,
            rtol=0.0,
        )

    def test_gyroscopic_omega_jacobian_matches_central_difference(self):
        step = 2e-6
        numerical = np.empty((3, 3))
        for axis in range(3):
            direction = np.eye(3)[axis]
            plus = gyroscopic_torque(
                self.rotation, self.body_inertia, self.omega + step * direction
            )
            minus = gyroscopic_torque(
                self.rotation, self.body_inertia, self.omega - step * direction
            )
            numerical[:, axis] = (plus - minus) / (2.0 * step)
        analytic = gyroscopic_torque_omega_jacobian(
            self.rotation, self.body_inertia, self.omega
        )
        np.testing.assert_allclose(
            analytic, numerical, atol=2e-10, rtol=2e-9
        )

    def test_orientation_jacobian_of_rotational_equation_matches_central_difference(self):
        jacobians = rotational_eom_jacobians(
            self.rotation, self.body_inertia, self.omega, self.alpha
        )
        step = 2e-6
        numerical = np.empty((3, 3))
        for axis in range(3):
            direction = np.eye(3)[axis]
            plus_rotation = so3_exp(step * direction) @ self.rotation
            minus_rotation = so3_exp(-step * direction) @ self.rotation
            plus = rotational_eom_residual(
                plus_rotation, self.body_inertia,
                self.omega, self.alpha, self.torque,
            )
            minus = rotational_eom_residual(
                minus_rotation, self.body_inertia,
                self.omega, self.alpha, self.torque,
            )
            numerical[:, axis] = (plus - minus) / (2.0 * step)
        np.testing.assert_allclose(
            jacobians["orientation"], numerical, atol=3e-10, rtol=3e-9
        )

    def test_complete_rotational_equation_jacobians_match_central_difference(self):
        jacobians = rotational_eom_jacobians(
            self.rotation, self.body_inertia, self.omega, self.alpha
        )
        step = 2e-6
        numerical_omega = np.empty((3, 3))
        numerical_alpha = np.empty((3, 3))
        for axis in range(3):
            direction = np.eye(3)[axis]
            plus_omega = rotational_eom_residual(
                self.rotation, self.body_inertia,
                self.omega + step * direction, self.alpha, self.torque,
            )
            minus_omega = rotational_eom_residual(
                self.rotation, self.body_inertia,
                self.omega - step * direction, self.alpha, self.torque,
            )
            numerical_omega[:, axis] = (
                plus_omega - minus_omega
            ) / (2.0 * step)
            plus_alpha = rotational_eom_residual(
                self.rotation, self.body_inertia,
                self.omega, self.alpha + step * direction, self.torque,
            )
            minus_alpha = rotational_eom_residual(
                self.rotation, self.body_inertia,
                self.omega, self.alpha - step * direction, self.torque,
            )
            numerical_alpha[:, axis] = (
                plus_alpha - minus_alpha
            ) / (2.0 * step)
        np.testing.assert_allclose(
            jacobians["angular_velocity"], numerical_omega,
            atol=2e-10, rtol=2e-9,
        )
        np.testing.assert_allclose(
            jacobians["angular_acceleration"], numerical_alpha,
            atol=2e-12, rtol=2e-12,
        )

    def test_rotational_equation_is_objective_under_superposed_world_rotation(self):
        superposed = so3_exp(np.array((0.21, 0.34, -0.18)))
        reference = rotational_eom_residual(
            self.rotation, self.body_inertia,
            self.omega, self.alpha, self.torque,
        )
        transformed = rotational_eom_residual(
            superposed @ self.rotation,
            self.body_inertia,
            superposed @ self.omega,
            superposed @ self.alpha,
            superposed @ self.torque,
        )
        np.testing.assert_allclose(
            transformed, superposed @ reference, atol=3e-15, rtol=3e-14
        )

    def test_spatial_angular_momentum_rate_identity(self):
        inertia = spatial_inertia(self.rotation, self.body_inertia)
        step = 1e-7
        plus = advance_orientation_world(self.rotation, self.omega, step)
        minus = advance_orientation_world(self.rotation, self.omega, -step)
        rate = (
            spatial_inertia(plus, self.body_inertia) @ self.omega
            - spatial_inertia(minus, self.body_inertia) @ self.omega
        ) / (2.0 * step)
        np.testing.assert_allclose(
            rate,
            gyroscopic_torque(self.rotation, self.body_inertia, self.omega),
            atol=2e-9,
            rtol=2e-8,
        )
        self.assertTrue(np.all(np.isfinite(inertia)))

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            spatial_inertia(np.eye(3) * 2.0, self.body_inertia)
        with self.assertRaises(ValueError):
            spatial_inertia(self.rotation, np.diag((1.0, 0.0, 1.0)))
        with self.assertRaises(ValueError):
            gyroscopic_torque(self.rotation, self.body_inertia, np.array((1.0, np.nan, 0.0)))
        with self.assertRaises(ValueError):
            advance_orientation_world(self.rotation, self.omega, np.nan)


if __name__ == "__main__":
    unittest.main()
