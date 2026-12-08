import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_discrete_momentum import (
    backward_euler_spatial_momentum_jacobian,
    backward_euler_spatial_momentum_residual,
    so3_left_jacobian_directional_derivative,
)
from experiments.strand_dynamics.cosserat_dynamics import so3_left_jacobian
from experiments.strand_dynamics.cosserat_rotational_inertia import (
    spatial_inertia,
    spatial_inertia_directional_derivative,
)
from experiments.strand_dynamics.cosserat_rod import so3_exp


class CosseratDiscreteMomentumOracleTests(unittest.TestCase):
    def test_left_jacobian_directional_derivative_matches_central_difference(self):
        rng = np.random.default_rng(552901)
        for _ in range(80):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            phi = rng.uniform(0.0, 2.8) * axis
            direction = rng.normal(size=3)
            step = 1e-6
            numerical = (
                so3_left_jacobian(phi + step * direction)
                - so3_left_jacobian(phi - step * direction)
            ) / (2.0 * step)
            analytic = so3_left_jacobian_directional_derivative(phi, direction)
            np.testing.assert_allclose(analytic, numerical, rtol=2e-8, atol=2e-9)

    def test_left_jacobian_directional_derivative_has_regular_zero_limit(self):
        rng = np.random.default_rng(71)
        for scale in (0.0, 1e-10, 1e-7, 1e-4):
            phi = scale * rng.normal(size=3)
            direction = rng.normal(size=3)
            step = 2e-6
            numerical = (
                so3_left_jacobian(phi + step * direction)
                - so3_left_jacobian(phi - step * direction)
            ) / (2.0 * step)
            analytic = so3_left_jacobian_directional_derivative(phi, direction)
            np.testing.assert_allclose(analytic, numerical, rtol=2e-7, atol=2e-8)

    def test_spatial_inertia_directional_derivative_matches_rotation_perturbation(self):
        rng = np.random.default_rng(803)
        for _ in range(40):
            factor = rng.normal(size=(3, 3))
            body_inertia = factor.T @ factor + 0.2 * np.eye(3)
            rotation = so3_exp(rng.normal(size=3) * 0.6)
            direction = rng.normal(size=3)
            step = 1e-6
            numerical = (
                spatial_inertia(so3_exp(step * direction) @ rotation, body_inertia)
                - spatial_inertia(so3_exp(-step * direction) @ rotation, body_inertia)
            ) / (2.0 * step)
            analytic = spatial_inertia_directional_derivative(
                rotation, body_inertia, direction
            )
            np.testing.assert_allclose(analytic, numerical, rtol=3e-9, atol=3e-9)

    def test_full_residual_jacobian_matches_central_difference_randomized(self):
        rng = np.random.default_rng(20261208)
        for _ in range(100):
            factor = rng.normal(size=(3, 3))
            body_inertia = factor.T @ factor + 0.15 * np.eye(3)
            initial_rotation = so3_exp(rng.normal(size=3) * 0.8)
            omega_n = rng.normal(size=3)
            phi = rng.normal(size=3)
            phi *= rng.uniform(0.0, 2.7) / max(float(np.linalg.norm(phi)), 1e-15)
            dt = rng.uniform(1e-4, 0.08)
            torque_0 = rng.normal(size=3)
            gradient_0 = rng.normal(size=3)
            torque_jacobian = rng.normal(size=(3, 3)) * 0.3
            gradient_jacobian = rng.normal(size=(3, 3)) * 0.5

            def fields(value):
                return (
                    torque_0 + torque_jacobian @ value,
                    gradient_0 + gradient_jacobian @ value,
                )

            torque, gradient = fields(phi)
            analytic = backward_euler_spatial_momentum_jacobian(
                phi,
                initial_rotation,
                body_inertia,
                omega_n,
                dt,
                external_world_torque=torque,
                elastic_world_gradient=gradient,
                external_torque_increment_jacobian=torque_jacobian,
                elastic_gradient_increment_jacobian=gradient_jacobian,
            )
            numerical = np.empty((3, 3))
            step = 8e-7
            for column in range(3):
                direction = np.eye(3)[column]
                plus_torque, plus_gradient = fields(phi + step * direction)
                minus_torque, minus_gradient = fields(phi - step * direction)
                plus = backward_euler_spatial_momentum_residual(
                    phi + step * direction,
                    initial_rotation,
                    body_inertia,
                    omega_n,
                    dt,
                    external_world_torque=plus_torque,
                    elastic_world_gradient=plus_gradient,
                )
                minus = backward_euler_spatial_momentum_residual(
                    phi - step * direction,
                    initial_rotation,
                    body_inertia,
                    omega_n,
                    dt,
                    external_world_torque=minus_torque,
                    elastic_world_gradient=minus_gradient,
                )
                numerical[:, column] = (plus - minus) / (2.0 * step)
            np.testing.assert_allclose(analytic, numerical, rtol=2e-7, atol=2e-8)

    def test_residual_and_jacobian_reject_invalid_inputs(self):
        rotation = np.eye(3)
        inertia = np.eye(3)
        with self.assertRaises(ValueError):
            backward_euler_spatial_momentum_residual(
                np.array((np.pi, 0.0, 0.0)), rotation, inertia, np.zeros(3), 0.01
            )
        with self.assertRaises(ValueError):
            backward_euler_spatial_momentum_residual(
                np.zeros(3), rotation, inertia, np.zeros(3), 0.0
            )
        with self.assertRaises(ValueError):
            backward_euler_spatial_momentum_jacobian(
                np.zeros(3), rotation, inertia, np.zeros(3), 0.01,
                external_torque_increment_jacobian=np.ones((2, 2)),
            )


if __name__ == "__main__":
    unittest.main()
