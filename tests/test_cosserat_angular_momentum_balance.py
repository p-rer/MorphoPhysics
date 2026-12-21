import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_analytic import analytic_energy_gradient
from experiments.strand_dynamics.cosserat_dynamics import (
    RodDynamicState,
    circular_section_properties,
    lumped_mass_properties_variable_density,
    so3_left_jacobian,
)
from experiments.strand_dynamics.cosserat_momentum import momentum_snapshot
from experiments.strand_dynamics.cosserat_rod import so3_exp
from experiments.strand_dynamics.cosserat_rod_momentum import (
    implicit_euler_spatial_momentum_step,
    spatial_momentum_residual,
)
from experiments.strand_dynamics.run_cosserat_momentum import build_free_case
from experiments.strand_dynamics.run_cosserat_momentum_ablation import run_case


class CosseratAngularMomentumBalanceTests(unittest.TestCase):
    def test_backward_euler_orbital_update_explains_angular_momentum_increment(self):
        result = run_case(
            node_count=3,
            geometry="straight",
            dt=0.001,
            final_time=0.004,
            ablation="configuration_dependent_exact",
        )
        self.assertEqual(result["failure_count"], 0)
        predicted = np.asarray(
            result["predicted_angular_momentum_change_from_backward_euler_orbital_update"]
        )
        actual = np.asarray(result["actual_angular_momentum_change"])
        np.testing.assert_allclose(actual, predicted, rtol=2e-7, atol=2e-12)
        self.assertLess(result["maximum_step_angular_momentum_balance_error"], 2e-12)


    def test_residual_corrected_angular_balance_with_roundoff_scaled_bound(self):
        epsilon = np.finfo(np.float64).eps
        unit_roundoff = 0.5 * epsilon

        for node_count in (3, 5):
            for dt in (0.00025, 0.0005):
                for geometry in ("curved", "twisted"):
                    for mass_gradient in (-0.5, 0.0, 0.5):
                            with self.subTest(
                            dt=dt,
                            node_count=node_count,
                            geometry=geometry,
                            mass_gradient=mass_gradient,
                        ):
                            rod, _, base_state = build_free_case(node_count, geometry)
                            material_coordinate = np.concatenate((
                                np.array((0.0,)),
                                np.cumsum(rod.rest_lengths),
                            )) / float(np.sum(rod.rest_lengths))
                            area, moments = circular_section_properties(0.008)
                            mass = lumped_mass_properties_variable_density(
                                rod,
                                nodal_density=950.0
                                * (1.0 + mass_gradient * (2.0 * material_coordinate - 1.0)),
                                cross_section_area=area,
                                second_moments=moments,
                            )
                            expected_total_mass = (
                                950.0 * area * float(np.sum(rod.rest_lengths))
                            )
                            self.assertLessEqual(
                                abs(float(np.sum(mass.masses)) - expected_total_mass),
                                64.0 * epsilon * expected_total_mass,
                            )
                            center = np.einsum(
                                "n,ni->i", mass.masses, base_state.positions
                            ) / float(np.sum(mass.masses))
                            angular_velocity = np.array((0.37, -0.21, 0.29))
                            translation_velocity = np.array((0.025, -0.012, 0.018))
                            rigid_linear_velocity = translation_velocity[None, :] + np.cross(
                                np.broadcast_to(angular_velocity, base_state.positions.shape),
                                base_state.positions - center[None, :],
                            )
                            excitation = np.sin(np.pi * material_coordinate)
                            initial = RodDynamicState(
                                base_state.positions,
                                base_state.rotations,
                                rigid_linear_velocity
                                + 0.04
                                * excitation[:, None]
                                * np.array((1.0, 0.0, 0.0))[None, :],
                                np.broadcast_to(
                                    angular_velocity, (node_count, 3)
                                ).copy()
                                + 0.6
                                * excitation[:, None]
                                * np.array((0.0, 1.0, 0.0))[None, :],
                                base_state.time,
                            )
    
                            step = implicit_euler_spatial_momentum_step(
                                rod,
                                initial,
                                mass,
                                dt,
                                inertia_mode="configuration_dependent",
                                elastic_hessian_mode="exact",
                                mass_damping=0.0,
                                stiffness_damping=0.0,
                                max_iterations=30,
                                relative_tolerance=2e-9,
                                absolute_tolerance=1e-13,
                                fixed_nodes=(),
                            )
                            self.assertTrue(step.success, msg=step.diagnostics.status)
    
                            # Reconstruct the endpoint from the stored backward-Euler
                            # velocities so the residual and momentum use one chart increment.
                            increment = dt * np.column_stack((
                                step.state.linear_velocities,
                                step.state.angular_velocities,
                            ))
                            endpoint_positions = initial.positions + increment[:, :3]
                            endpoint_rotations = np.stack([
                                so3_exp(increment[node, 3:]) @ initial.rotations[node]
                                for node in range(node_count)
                            ])
                            endpoint = RodDynamicState(
                                endpoint_positions,
                                endpoint_rotations,
                                increment[:, :3] / dt,
                                increment[:, 3:] / dt,
                                initial.time + dt,
                            )
    
                            origin = np.einsum(
                                "n,ni->i", mass.masses, initial.positions
                            ) / float(np.sum(mass.masses))
                            initial_momentum = momentum_snapshot(initial, mass, origin=origin)
                            endpoint_momentum = momentum_snapshot(endpoint, mass, origin=origin)
                            initial_linear_momentum = mass.masses[:, None] * initial.linear_velocities
                            orbital_backward_euler_increment = np.sum(
                                np.cross(increment[:, :3], initial_linear_momentum),
                                axis=0,
                            )
                            measured_defect = (
                                endpoint_momentum.angular
                                - initial_momentum.angular
                                - orbital_backward_euler_increment
                            )
    
                            residual = spatial_momentum_residual(
                                rod,
                                initial,
                                mass,
                                dt,
                                increment,
                                inertia_mode="configuration_dependent",
                                elastic_hessian_mode="exact",
                                mass_damping=0.0,
                                stiffness_damping=0.0,
                                fixed_nodes=(),
                            )
                            gradient = analytic_energy_gradient(
                                rod, endpoint_positions, endpoint_rotations
                            )
                            pulled_back_rotation_residual = np.stack([
                                np.linalg.solve(
                                    so3_left_jacobian(increment[node, 3:]).T,
                                    residual[node, 3:],
                                )
                                for node in range(node_count)
                            ])
                            relative_positions = endpoint_positions - origin
                            residual_correction = (
                                np.sum(
                                    np.cross(relative_positions, residual[:, :3]),
                                    axis=0,
                                )
                                + np.sum(pulled_back_rotation_residual, axis=0)
                            ) / dt
                            objectivity_moment = np.sum(
                                np.cross(relative_positions, gradient[:, :3])
                                + gradient[:, 3:],
                                axis=0,
                            )
                            residual_prediction = residual_correction - dt * objectivity_moment
    
                            endpoint_linear_momentum = mass.masses[:, None] * endpoint.linear_velocities
                            initial_orbital = np.cross(
                                initial.positions - origin, initial_linear_momentum
                            )
                            endpoint_orbital = np.cross(
                                endpoint_positions - origin, endpoint_linear_momentum
                            )
                            initial_inertia_world = np.einsum(
                                "nij,njk,nlk->nil",
                                initial.rotations,
                                mass.body_rotational_inertia,
                                initial.rotations,
                            )
                            endpoint_inertia_world = np.einsum(
                                "nij,njk,nlk->nil",
                                endpoint_rotations,
                                mass.body_rotational_inertia,
                                endpoint_rotations,
                            )
                            initial_spin = np.einsum(
                                "nij,nj->ni", initial_inertia_world, initial.angular_velocities
                            )
                            endpoint_spin = np.einsum(
                                "nij,nj->ni", endpoint_inertia_world, endpoint.angular_velocities
                            )
                            residual_term_scale = (
                                np.sum(
                                    np.linalg.norm(relative_positions, axis=1)
                                    * np.linalg.norm(residual[:, :3], axis=1)
                                )
                                + np.sum(np.linalg.norm(pulled_back_rotation_residual, axis=1))
                            ) / dt
                            objectivity_term_scale = dt * np.sum(
                                np.linalg.norm(relative_positions, axis=1)
                                * np.linalg.norm(gradient[:, :3], axis=1)
                                + np.linalg.norm(gradient[:, 3:], axis=1)
                            )
                            term_scale = (
                                np.sum(np.linalg.norm(initial_orbital, axis=1))
                                + np.sum(np.linalg.norm(endpoint_orbital, axis=1))
                                + np.sum(np.linalg.norm(initial_spin, axis=1))
                                + np.sum(np.linalg.norm(endpoint_spin, axis=1))
                                + np.sum(
                                    np.linalg.norm(increment[:, :3], axis=1)
                                    * np.linalg.norm(initial_linear_momentum, axis=1)
                                )
                                + residual_term_scale
                                + objectivity_term_scale
                            )
    
                            # The operation budget is deliberately conservative for these
                            # small per-edge SO(3), strain-gradient, and momentum calculations.
                            # It is a regression envelope, not a formal BLAS/LAPACK error proof.
                            operation_budget = 4096 * node_count
                            product = operation_budget * unit_roundoff
                            self.assertLess(product, 1.0)
                            gamma = product / (1.0 - product)
                            roundoff_bound = gamma * max(
                                float(term_scale), np.finfo(np.float64).tiny
                            )
                            balance_error = float(
                                np.linalg.norm(measured_defect - residual_prediction)
                            )
                            self.assertLessEqual(
                                balance_error,
                                roundoff_bound,
                                msg=(
                                    f"balance error {balance_error:.6e} exceeds "
                                    f"roundoff envelope {roundoff_bound:.6e}"
                                ),
                            )
    
                            objectivity_scale = np.sum(
                                np.linalg.norm(relative_positions, axis=1)
                                * np.linalg.norm(gradient[:, :3], axis=1)
                                + np.linalg.norm(gradient[:, 3:], axis=1)
                            )
                            objectivity_bound = gamma * max(
                                float(objectivity_scale), np.finfo(np.float64).tiny
                            )
                            self.assertLessEqual(
                                float(np.linalg.norm(objectivity_moment)),
                                objectivity_bound,
                                msg="discrete elastic energy is not objective to the roundoff envelope",
                            )


if __name__ == "__main__":
    unittest.main()
