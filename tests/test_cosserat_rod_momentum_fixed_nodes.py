import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    RodDynamicState,
    circular_section_properties,
    lumped_mass_properties,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp
from experiments.strand_dynamics.cosserat_rod_momentum import (
    implicit_euler_spatial_momentum_step,
    spatial_momentum_jacobian,
    spatial_momentum_residual,
)
from experiments.strand_dynamics.run_cosserat_momentum import (
    GEOMETRIES,
    build_free_case,
)


class CosseratSpatialMomentumFixedNodeTests(unittest.TestCase):
    def test_fixed_anchor_and_newton_system_are_exactly_eliminated(self):
        rod, mass, state = build_free_case(5, "curved")
        state.linear_velocities[0] = 0.0
        state.angular_velocities[0] = 0.0
        dt = 0.001
        increment = dt * np.column_stack((state.linear_velocities, state.angular_velocities))
        increment[0] = 0.0

        residual = spatial_momentum_residual(rod, state, mass, dt, increment, fixed_nodes=(0,))
        np.testing.assert_array_equal(residual[0], np.zeros(6))

        jacobian = spatial_momentum_jacobian(
            rod, state, mass, dt, increment, fixed_nodes=(0,)
        ).reshape(30, 30)
        np.testing.assert_array_equal(jacobian[:6, :6], np.eye(6))
        np.testing.assert_array_equal(jacobian[:6, 6:], np.zeros((6, 24)))
        np.testing.assert_array_equal(jacobian[6:, :6], np.zeros((24, 6)))

        result = implicit_euler_spatial_momentum_step(
            rod, state, mass, dt, fixed_nodes=(0,), max_iterations=30,
            relative_tolerance=2e-9, absolute_tolerance=1e-13,
        )
        self.assertTrue(result.success, result.diagnostics.status)
        np.testing.assert_array_equal(result.state.positions[0], state.positions[0])
        np.testing.assert_array_equal(result.state.rotations[0], state.rotations[0])
        np.testing.assert_array_equal(result.state.linear_velocities[0], np.zeros(3))
        np.testing.assert_array_equal(result.state.angular_velocities[0], np.zeros(3))

    def test_invalid_anchor_conditions_fail_without_state_mutation(self):
        rod, mass, state = build_free_case(4, "twisted")
        original = state.copy()
        moving_anchor = implicit_euler_spatial_momentum_step(
            rod, state, mass, 0.001, fixed_nodes=(0,)
        )
        self.assertFalse(moving_anchor.success)
        self.assertIn("fixed-node", moving_anchor.diagnostics.status)
        np.testing.assert_array_equal(moving_anchor.state.positions, original.positions)
        np.testing.assert_array_equal(moving_anchor.state.rotations, original.rotations)
        np.testing.assert_array_equal(moving_anchor.state.linear_velocities, original.linear_velocities)

        state.linear_velocities[0] = 0.0
        state.angular_velocities[0] = 0.0
        for indices in ((-1,), (4,), (0, 0), (0, 1, 2, 3)):
            rejected = implicit_euler_spatial_momentum_step(
                rod, state, mass, 0.001, fixed_nodes=indices
            )
            self.assertFalse(rejected.success, indices)
            np.testing.assert_array_equal(rejected.state.positions, state.positions)

    def test_spatial_momentum_step_is_objective_for_straight_curved_and_twisted_rods(self):
        rotation = so3_exp(np.array((0.29, -0.23, 0.19)))
        translation = np.array((0.41, -0.27, 0.16))
        for geometry in GEOMETRIES:
            with self.subTest(geometry=geometry):
                rod, mass, state = build_free_case(5, geometry)
                parameter = np.linspace(0.0, 1.0, len(state.positions))
                state.positions[:] += np.column_stack((
                    1.2e-4 * np.sin(np.pi * parameter),
                    -0.7e-4 * np.sin(2.0 * np.pi * parameter),
                    np.zeros_like(parameter),
                ))
                state.rotations[:] = np.stack([
                    so3_exp(np.array((0.0015, -0.001, 0.0008)) * np.sin(np.pi * parameter[i]))
                    @ state.rotations[i]
                    for i in range(len(parameter))
                ])
                state.linear_velocities[:] += (
                    0.008 * np.sin(np.pi * parameter)[:, None] * np.array((1.0, 0.0, 0.0))
                )
                state.angular_velocities[:] += (
                    0.12 * np.sin(np.pi * parameter)[:, None] * np.array((0.0, 1.0, 0.0))
                )
                state.linear_velocities[0] = 0.0
                state.angular_velocities[0] = 0.0

                transformed_rod = DiscreteCosseratRod(
                    rod.rest_positions @ rotation.T + translation,
                    np.einsum("ij,njk->nik", rotation, rod.rest_rotations),
                    shear_stiffness=rod.shear_stiffness,
                    curvature_stiffness=rod.curvature_stiffness,
                )
                transformed_state = RodDynamicState(
                    state.positions @ rotation.T + translation,
                    np.einsum("ij,njk->nik", rotation, state.rotations),
                    state.linear_velocities @ rotation.T,
                    state.angular_velocities @ rotation.T,
                    state.time,
                )
                dt = 0.001
                options = dict(
                    fixed_nodes=(0,),
                    mass_damping=0.01,
                    stiffness_damping=1e-5,
                    inertia_mode="configuration_dependent",
                    elastic_hessian_mode="exact",
                    max_iterations=30,
                    relative_tolerance=2e-9,
                    absolute_tolerance=1e-13,
                )
                reference = implicit_euler_spatial_momentum_step(
                    rod, state, mass, dt, **options
                )
                candidate = implicit_euler_spatial_momentum_step(
                    transformed_rod, transformed_state, mass, dt, **options
                )
                self.assertTrue(reference.success, reference.diagnostics.status)
                self.assertTrue(candidate.success, candidate.diagnostics.status)
                np.testing.assert_allclose(
                    candidate.state.positions,
                    reference.state.positions @ rotation.T + translation,
                    rtol=2e-8, atol=2e-9,
                )
                np.testing.assert_allclose(
                    candidate.state.rotations,
                    np.einsum("ij,njk->nik", rotation, reference.state.rotations),
                    rtol=2e-8, atol=2e-9,
                )
                np.testing.assert_allclose(
                    candidate.state.linear_velocities,
                    reference.state.linear_velocities @ rotation.T,
                    rtol=2e-8, atol=2e-9,
                )
                np.testing.assert_allclose(
                    candidate.state.angular_velocities,
                    reference.state.angular_velocities @ rotation.T,
                    rtol=2e-8, atol=2e-9,
                )
                self.assertLess(reference.diagnostics.final_relative_residual, 2e-9)
                self.assertLess(candidate.diagnostics.final_relative_residual, 2e-9)


if __name__ == "__main__":
    unittest.main()
