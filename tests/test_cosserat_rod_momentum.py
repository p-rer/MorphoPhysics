import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    RodDynamicState,
    RodMassProperties,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp
from experiments.strand_dynamics.cosserat_rod_momentum import (
    spatial_momentum_jacobian,
    spatial_momentum_residual,
)


class CosseratRodSpatialMomentumTests(unittest.TestCase):
    def setUp(self):
        parameter = np.linspace(0.0, 0.7, 3)
        self.rest_positions = np.column_stack((
            0.12 * np.cos(parameter),
            0.12 * np.sin(parameter),
            0.5 * parameter,
        ))
        self.rest_rotations = np.stack([
            so3_exp(np.array((0.08 * i, -0.035 * i, 0.045 * i)))
            for i in range(len(parameter))
        ])
        self.shear_stiffness = np.array((
            (12.0, 0.3, 0.1),
            (0.3, 9.0, 0.2),
            (0.1, 0.2, 15.0),
        ))
        self.curvature_stiffness = np.array((
            (0.9, 0.05, 0.02),
            (0.05, 0.7, 0.03),
            (0.02, 0.03, 0.5),
        ))
        self.rod = DiscreteCosseratRod(
            self.rest_positions,
            self.rest_rotations,
            shear_stiffness=self.shear_stiffness,
            curvature_stiffness=self.curvature_stiffness,
        )
        self.masses = np.array((0.08, 0.13, 0.09))
        self.body_inertia = np.stack((
            np.diag((2.1e-5, 1.7e-5, 2.8e-5)),
            np.array(((2.5e-5, 0.2e-5, 0.0),
                      (0.2e-5, 2.0e-5, 0.1e-5),
                      (0.0, 0.1e-5, 3.0e-5))),
            np.diag((1.9e-5, 2.6e-5, 3.2e-5)),
        ))
        self.mass = RodMassProperties(self.masses, self.body_inertia)
        positions = self.rest_positions.copy()
        positions[1] += np.array((0.018, -0.011, 0.009))
        positions[2] += np.array((-0.007, 0.005, 0.004))
        rotations = self.rest_rotations.copy()
        rotations[1] = so3_exp(np.array((0.055, -0.04, 0.028))) @ rotations[1]
        rotations[2] = so3_exp(np.array((-0.035, 0.045, 0.031))) @ rotations[2]
        self.state = RodDynamicState(
            positions,
            rotations,
            np.array(((0.025, -0.01, 0.018),
                      (0.01, 0.014, -0.006),
                      (-0.012, 0.006, 0.009))),
            np.array(((0.31, -0.18, 0.22),
                      (0.27, -0.13, 0.19),
                      (0.34, -0.16, 0.25))),
            0.0,
        )
        self.increment = np.array((
            (0.0012, -0.0007, 0.0005, 0.018, -0.012, 0.009),
            (-0.0008, 0.0009, -0.0004, -0.014, 0.011, 0.016),
            (0.0006, 0.0003, -0.0009, 0.009, 0.015, -0.013),
        ))
        self.force = np.array((
            (0.012, -0.021, 0.015),
            (0.008, 0.014, -0.019),
            (-0.01, 0.006, 0.011),
        ))
        self.torque = np.array((
            (2.0e-5, -1.0e-5, 1.5e-5),
            (-0.8e-5, 1.4e-5, 0.9e-5),
            (1.2e-5, 0.7e-5, -1.1e-5),
        ))

    def test_full_residual_jacobian_matches_centered_differences(self):
        cases = (
            (0.0, 0.0, "configuration_dependent"),
            (0.35, 0.0002, "configuration_dependent"),
            (0.0, 0.0, "frozen"),
        )
        for mass_damping, stiffness_damping, inertia_mode in cases:
            with self.subTest(
                mass_damping=mass_damping,
                stiffness_damping=stiffness_damping,
                inertia_mode=inertia_mode,
            ):
                analytic = spatial_momentum_jacobian(
                    self.rod,
                    self.state,
                    self.mass,
                    0.004,
                    self.increment,
                    external_force=self.force,
                    external_torque=self.torque,
                    mass_damping=mass_damping,
                    stiffness_damping=stiffness_damping,
                    inertia_mode=inertia_mode,
                ).reshape(18, 18)
                numerical = np.empty((18, 18))
                step = 1.5e-6
                base = self.increment.reshape(-1)
                for column in range(18):
                    plus = base.copy()
                    minus = base.copy()
                    plus[column] += step
                    minus[column] -= step
                    r_plus = spatial_momentum_residual(
                        self.rod, self.state, self.mass, 0.004,
                        plus.reshape(3, 6),
                        external_force=self.force,
                        external_torque=self.torque,
                        mass_damping=mass_damping,
                        stiffness_damping=stiffness_damping,
                        inertia_mode=inertia_mode,
                    ).reshape(-1)
                    r_minus = spatial_momentum_residual(
                        self.rod, self.state, self.mass, 0.004,
                        minus.reshape(3, 6),
                        external_force=self.force,
                        external_torque=self.torque,
                        mass_damping=mass_damping,
                        stiffness_damping=stiffness_damping,
                        inertia_mode=inertia_mode,
                    ).reshape(-1)
                    numerical[:, column] = (r_plus - r_minus) / (2.0 * step)
                relative_error = np.linalg.norm(analytic - numerical) / max(
                    np.linalg.norm(numerical), np.finfo(np.float64).tiny
                )
                self.assertLess(relative_error, 2e-5)
                np.testing.assert_allclose(analytic, numerical, rtol=3e-5, atol=2e-7)


    def test_gauss_newton_is_an_explicit_jacobian_approximation(self):
        exact = spatial_momentum_jacobian(
            self.rod, self.state, self.mass, 0.004, self.increment,
            external_force=self.force, external_torque=self.torque,
            elastic_hessian_mode="exact",
        )
        gauss_newton = spatial_momentum_jacobian(
            self.rod, self.state, self.mass, 0.004, self.increment,
            external_force=self.force, external_torque=self.torque,
            elastic_hessian_mode="gauss_newton",
        )
        np.testing.assert_allclose(
            spatial_momentum_residual(
                self.rod, self.state, self.mass, 0.004, self.increment,
                external_force=self.force, external_torque=self.torque,
                elastic_hessian_mode="exact",
            ),
            spatial_momentum_residual(
                self.rod, self.state, self.mass, 0.004, self.increment,
                external_force=self.force, external_torque=self.torque,
                elastic_hessian_mode="gauss_newton",
            ),
            rtol=0.0,
            atol=0.0,
        )
        self.assertTrue(np.all(np.isfinite(gauss_newton)))
        self.assertGreater(np.linalg.norm(exact - gauss_newton), 1e-8)

    def test_residual_is_objective_under_superposed_rigid_rotation(self):
        global_rotation = so3_exp(np.array((0.32, -0.21, 0.17)))
        translation = np.array((0.4, -0.2, 0.13))
        rotated_rod = DiscreteCosseratRod(
            (global_rotation @ self.rod.rest_positions.T).T,
            np.einsum("ij,njk->nik", global_rotation, self.rod.rest_rotations),
            shear_stiffness=self.shear_stiffness,
            curvature_stiffness=self.curvature_stiffness,
        )
        rotated_state = RodDynamicState(
            (global_rotation @ self.state.positions.T).T + translation,
            np.einsum("ij,njk->nik", global_rotation, self.state.rotations),
            (global_rotation @ self.state.linear_velocities.T).T,
            (global_rotation @ self.state.angular_velocities.T).T,
            self.state.time,
        )
        rotated_increment = self.increment.copy()
        rotated_increment[:, :3] = (
            global_rotation @ self.increment[:, :3].T
        ).T
        rotated_increment[:, 3:] = (
            global_rotation @ self.increment[:, 3:].T
        ).T
        rotated_force = (global_rotation @ self.force.T).T
        rotated_torque = (global_rotation @ self.torque.T).T

        original = spatial_momentum_residual(
            self.rod, self.state, self.mass, 0.004, self.increment,
            external_force=self.force,
            external_torque=self.torque,
        )
        transformed = spatial_momentum_residual(
            rotated_rod, rotated_state, self.mass, 0.004, rotated_increment,
            external_force=rotated_force,
            external_torque=rotated_torque,
        )
        expected = original.copy()
        expected[:, :3] = (global_rotation @ original[:, :3].T).T
        expected[:, 3:] = (global_rotation @ original[:, 3:].T).T
        np.testing.assert_allclose(transformed, expected, rtol=2e-9, atol=2e-10)

    def test_rest_state_elastic_gradient_does_not_inject_momentum(self):
        rest_state = RodDynamicState(
            self.rest_positions.copy(),
            self.rest_rotations.copy(),
            np.zeros((3, 3)),
            np.zeros((3, 3)),
            0.0,
        )
        zero = np.zeros((3, 6))
        residual = spatial_momentum_residual(
            self.rod, rest_state, self.mass, 0.01, zero
        )
        np.testing.assert_allclose(residual, 0.0, atol=1e-14, rtol=0.0)

    def test_invalid_chart_and_malformed_loads_are_rejected(self):
        with self.assertRaises(ValueError):
            spatial_momentum_residual(
                self.rod, self.state, self.mass, 0.01,
                np.tile(np.array((0.0, 0.0, 0.0, np.pi, 0.0, 0.0)), (3, 1)),
            )
        with self.assertRaises(ValueError):
            spatial_momentum_jacobian(
                self.rod, self.state, self.mass, 0.01, self.increment,
                external_force=np.zeros((2, 3)),
            )
        with self.assertRaises(ValueError):
            spatial_momentum_residual(
                self.rod, self.state, self.mass, 0.01, self.increment,
                mass_damping=-0.1,
            )


if __name__ == "__main__":
    unittest.main()
