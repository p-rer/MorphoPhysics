import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    RodMassProperties,
    assemble_implicit_euler_newton_system,
)
from experiments.strand_dynamics.cosserat_exact_hessian import assemble_exact_hessian
from experiments.strand_dynamics.cosserat_analytic import assemble_gauss_newton_hessian
from experiments.strand_dynamics.cosserat_implicit_exact_hessian import (
    assemble_exact_implicit_euler_hessian,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp


class CosseratImplicitExactHessianTests(unittest.TestCase):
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
        self.mass = RodMassProperties(
            np.array((0.08, 0.13, 0.09)),
            np.stack((
                np.diag((2.1e-3, 1.7e-3, 2.8e-3)),
                np.array(((2.5e-3, 0.2e-3, 0.0),
                          (0.2e-3, 2.0e-3, 0.1e-3),
                          (0.0, 0.1e-3, 3.0e-3))),
                np.diag((1.9e-3, 2.6e-3, 3.2e-3)),
            )),
        )
        positions = self.rest_positions.copy()
        positions[1] += np.array((0.018, -0.011, 0.009))
        positions[2] += np.array((-0.007, 0.005, 0.004))
        rotations = self.rest_rotations.copy()
        rotations[1] = so3_exp(np.array((0.055, -0.04, 0.028))) @ rotations[1]
        rotations[2] = so3_exp(np.array((-0.035, 0.045, 0.031))) @ rotations[2]
        linear_velocity = np.array((
            (0.025, -0.01, 0.018),
            (0.01, 0.014, -0.006),
            (-0.012, 0.006, 0.009),
        ))
        angular_velocity = np.array((
            (0.031, -0.018, 0.022),
            (0.027, -0.013, 0.019),
            (0.034, -0.016, 0.025),
        ))
        self.state = RodDynamicState(
            positions, rotations, linear_velocity, angular_velocity, 0.0
        )
        self.increment = np.array((
            (0.0012, -0.0007, 0.0005, 0.018, -0.012, 0.009),
            (-0.0008, 0.0009, -0.0004, -0.014, 0.011, 0.016),
            (0.0006, 0.0003, -0.0009, 0.009, 0.015, -0.013),
        ))
        self.dt = 0.004
        self.options = ImplicitEulerOptions(
            mass_damping=0.35,
            stiffness_damping=0.0002,
        )

    def _system(self, increment):
        return assemble_implicit_euler_newton_system(
            self.rod,
            self.state,
            self.mass,
            self.dt,
            gravity=np.array((0.0, -9.81, 0.0)),
            options=self.options,
            increment=increment,
        )

    def test_exact_objective_hessian_matches_centered_residual_jacobian(self):
        exact = assemble_exact_implicit_euler_hessian(
            self.rod,
            self.state,
            self.mass,
            self.dt,
            gravity=np.array((0.0, -9.81, 0.0)),
            options=self.options,
            increment=self.increment,
        )["hessian"]
        reference = self._system(self.increment)
        coordinate_scale = np.tile(reference["coordinate_scale"], len(self.rest_positions))
        numerical = np.empty_like(exact)
        base = self.increment.reshape(-1)
        step = 2e-5
        for column in range(base.size):
            plus = base.copy()
            minus = base.copy()
            plus[column] += step * coordinate_scale[column]
            minus[column] -= step * coordinate_scale[column]
            residual_plus = self._system(plus.reshape(self.increment.shape))["residual"].reshape(-1)
            residual_minus = self._system(minus.reshape(self.increment.shape))["residual"].reshape(-1)
            numerical[:, column] = (residual_plus - residual_minus) / (2.0 * step)

        relative_error = np.linalg.norm(exact - numerical) / max(
            np.linalg.norm(numerical), np.finfo(np.float64).tiny
        )
        self.assertLess(relative_error, 3e-5)
        np.testing.assert_allclose(exact, exact.T, rtol=2e-10, atol=2e-9)

    def test_exact_hessian_reduces_to_gauss_newton_at_zero_strain(self):
        zero_state = RodDynamicState(
            self.rest_positions.copy(),
            self.rest_rotations.copy(),
            np.zeros((3, 3)),
            np.zeros((3, 3)),
            0.0,
        )
        zero_increment = np.zeros((3, 6))
        options = ImplicitEulerOptions()
        exact = assemble_exact_implicit_euler_hessian(
            self.rod, zero_state, self.mass, self.dt, options=options,
            increment=zero_increment,
        )["hessian"]
        system = assemble_implicit_euler_newton_system(
            self.rod, zero_state, self.mass, self.dt,
            options=options, increment=zero_increment,
        )
        diagonal = np.asarray(system["diagonal"])
        lower = np.asarray(system["lower"])
        gauss_newton = np.zeros_like(exact)
        for node in range(len(diagonal)):
            block = slice(6 * node, 6 * (node + 1))
            gauss_newton[block, block] = diagonal[node]
            if node + 1 < len(diagonal):
                following = slice(6 * (node + 1), 6 * (node + 2))
                gauss_newton[following, block] = lower[node]
                gauss_newton[block, following] = lower[node].T
        np.testing.assert_allclose(exact, gauss_newton, rtol=3e-10, atol=3e-10)

    def test_fixed_node_elimination_matches_primary_assembly(self):
        fixed_options = ImplicitEulerOptions(
            mass_damping=0.35,
            stiffness_damping=0.0002,
            fixed_nodes=(0,),
        )
        fixed_increment = self.increment.copy()
        fixed_increment[0] = 0.0
        exact = assemble_exact_implicit_euler_hessian(
            self.rod,
            self.state,
            self.mass,
            self.dt,
            options=fixed_options,
            increment=fixed_increment,
        )
        self.assertEqual(exact["free_nodes"].tolist(), [1, 2])
        self.assertEqual(exact["hessian"].shape, (12, 12))
        np.testing.assert_allclose(
            exact["hessian"], exact["hessian"].T, rtol=2e-10, atol=2e-9
        )


if __name__ == "__main__":
    unittest.main()
