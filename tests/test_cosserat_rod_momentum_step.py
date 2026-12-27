import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import RodDynamicState, RodMassProperties
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp
from experiments.strand_dynamics.cosserat_rod_momentum import (
    implicit_euler_spatial_momentum_step,
    spatial_momentum_jacobian,
    spatial_momentum_residual,
)


class CosseratRodMomentumStepTests(unittest.TestCase):
    def setUp(self):
        parameter = np.linspace(0.0, 0.6, 3)
        self.positions = np.column_stack((
            np.zeros(3),
            0.035 * np.sin(2.0 * np.pi * parameter),
            0.55 * parameter,
        ))
        self.rotations = np.stack([
            so3_exp(np.array((0.025 * i, -0.018 * i, 0.012 * i)))
            for i in range(3)
        ])
        self.rod = DiscreteCosseratRod(
            self.positions,
            self.rotations,
            shear_stiffness=np.diag((15.0, 18.0, 25.0)),
            curvature_stiffness=np.diag((0.35, 0.55, 0.22)),
        )
        self.mass = RodMassProperties(
            np.array((0.07, 0.11, 0.08)),
            np.stack([
                np.diag((2.0e-5, 1.6e-5, 2.7e-5)),
                np.diag((2.4e-5, 1.9e-5, 3.1e-5)),
                np.diag((1.8e-5, 2.5e-5, 3.0e-5)),
            ]),
        )
        self.state = RodDynamicState(
            self.positions + np.array((
                (0.0, 0.0, 0.0),
                (0.006, -0.004, 0.002),
                (0.004, -0.003, 0.001),
            )),
            np.stack([
                so3_exp(np.array((0.015, -0.011, 0.008))) @ self.rotations[0],
                so3_exp(np.array((0.028, -0.019, 0.014))) @ self.rotations[1],
                so3_exp(np.array((0.019, 0.013, -0.012))) @ self.rotations[2],
            ]),
            np.array(((0.008, -0.004, 0.006),
                      (0.005, 0.006, -0.003),
                      (-0.004, 0.003, 0.005))),
            np.array(((0.12, -0.07, 0.09),
                      (0.1, -0.05, 0.08),
                      (0.13, -0.06, 0.1))),
            0.25,
        )

    def test_dense_momentum_step_converges_and_commits_consistent_velocity(self):
        dt = 0.001
        result = implicit_euler_spatial_momentum_step(
            self.rod,
            self.state,
            self.mass,
            dt,
            external_force=np.array(((0.001, 0.0, 0.0),
                                     (0.0, -0.001, 0.0),
                                     (0.0, 0.0, 0.0005))),
            mass_damping=0.2,
            stiffness_damping=0.0002,
            absolute_tolerance=1e-13,
        )
        self.assertTrue(result.success, result.diagnostics.status)
        self.assertEqual(result.diagnostics.status, "converged")
        self.assertLess(result.diagnostics.final_relative_residual, 2e-9)
        self.assertAlmostEqual(result.state.time, self.state.time + dt)
        np.testing.assert_allclose(
            result.state.linear_velocities,
            (result.state.positions - self.state.positions) / dt,
            rtol=2e-12,
            atol=2e-12,
        )
        for node in range(3):
            relative = result.state.rotations[node] @ self.state.rotations[node].T
            from experiments.strand_dynamics.cosserat_rod import so3_log
            phi = so3_log(relative)
            np.testing.assert_allclose(
                result.state.angular_velocities[node], phi / dt,
                rtol=2e-9, atol=2e-9,
            )

    def test_frozen_inertia_jacobian_matches_its_residual(self):
        dt = 0.002
        increment = dt * np.column_stack((
            self.state.linear_velocities,
            self.state.angular_velocities,
        ))
        analytic = spatial_momentum_jacobian(
            self.rod,
            self.state,
            self.mass,
            dt,
            increment,
            inertia_mode="frozen",
            elastic_hessian_mode="exact",
        )
        numerical = np.empty_like(analytic)
        step = 2e-7
        for column in range(increment.size):
            direction = np.zeros_like(increment)
            direction.flat[column] = step
            plus = spatial_momentum_residual(
                self.rod,
                self.state,
                self.mass,
                dt,
                increment + direction,
                inertia_mode="frozen",
                elastic_hessian_mode="exact",
            )
            minus = spatial_momentum_residual(
                self.rod,
                self.state,
                self.mass,
                dt,
                increment - direction,
                inertia_mode="frozen",
                elastic_hessian_mode="exact",
            )
            numerical[:, column] = ((plus - minus) / (2.0 * step)).reshape(-1)
        np.testing.assert_allclose(analytic, numerical, rtol=3e-6, atol=3e-8)

    def test_failed_step_rolls_back_state_without_mutation(self):
        original_positions = self.state.positions.copy()
        original_rotations = self.state.rotations.copy()
        original_linear = self.state.linear_velocities.copy()
        result = implicit_euler_spatial_momentum_step(
            self.rod,
            self.state,
            self.mass,
            0.001,
            max_iterations=0,
            relative_tolerance=0.0,
            absolute_tolerance=0.0,
        )
        self.assertFalse(result.success)
        self.assertEqual(result.diagnostics.status, "nonlinear_iteration_limit")
        np.testing.assert_array_equal(result.state.positions, original_positions)
        np.testing.assert_array_equal(result.state.rotations, original_rotations)
        np.testing.assert_array_equal(result.state.linear_velocities, original_linear)
        np.testing.assert_array_equal(self.state.positions, original_positions)
        np.testing.assert_array_equal(self.state.rotations, original_rotations)

    def test_invalid_time_step_is_transactionally_rejected(self):
        result = implicit_euler_spatial_momentum_step(
            self.rod, self.state, self.mass, 0.0
        )
        self.assertFalse(result.success)
        self.assertIn("finite and positive", result.diagnostics.status)
        np.testing.assert_array_equal(result.state.positions, self.state.positions)


if __name__ == "__main__":
    unittest.main()
