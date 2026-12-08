import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    implicit_euler_step,
)
from experiments.strand_dynamics.cosserat_momentum import (
    momentum_snapshot,
    relative_momentum_drift,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp
from experiments.strand_dynamics.run_cosserat_momentum import (
    GEOMETRIES,
    build_free_case,
    run_study,
)


class CosseratObjectivityMomentumTests(unittest.TestCase):
    def test_momentum_snapshot_transforms_with_world_frame_and_origin(self):
        _, mass, state = build_free_case(5, "twisted")
        rotation = so3_exp(np.array((0.31, -0.22, 0.17)))
        translation = np.array((0.7, -0.4, 0.25))
        transformed = RodDynamicState(
            state.positions @ rotation.T + translation,
            np.einsum("ij,njk->nik", rotation, state.rotations),
            state.linear_velocities @ rotation.T,
            state.angular_velocities @ rotation.T,
            state.time,
        )
        origin = np.array((-0.2, 0.1, 0.3))
        transformed_origin = rotation @ origin + translation

        reference_momentum = momentum_snapshot(state, mass, origin=origin)
        transformed_momentum = momentum_snapshot(
            transformed, mass, origin=transformed_origin
        )
        np.testing.assert_allclose(
            transformed_momentum.linear,
            rotation @ reference_momentum.linear,
            rtol=2e-12,
            atol=2e-12,
        )
        np.testing.assert_allclose(
            transformed_momentum.angular,
            rotation @ reference_momentum.angular,
            rtol=2e-12,
            atol=2e-12,
        )

    def test_dynamic_step_is_objective_under_superposed_rigid_motion(self):
        rotation = so3_exp(np.array((0.37, -0.21, 0.28)))
        translation = np.array((0.8, -0.35, 0.42))
        for geometry in GEOMETRIES:
            with self.subTest(geometry=geometry):
                rod, mass, state = build_free_case(5, geometry)
                parameter = np.linspace(0.0, 1.0, len(state.positions))
                positions = state.positions + np.column_stack((
                    2e-4 * np.sin(np.pi * parameter),
                    -1e-4 * np.sin(2.0 * np.pi * parameter),
                    np.zeros_like(parameter),
                ))
                local_perturbations = np.column_stack((
                    0.003 * parameter,
                    -0.002 * parameter,
                    0.0015 * parameter,
                ))
                rotations = np.stack([
                    so3_exp(local_perturbations[index]) @ state.rotations[index]
                    for index in range(len(parameter))
                ])
                state = RodDynamicState(
                    positions,
                    rotations,
                    state.linear_velocities,
                    state.angular_velocities,
                    state.time,
                )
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
                transformed_mass = build_free_case(5, geometry)[1]
                self.assertAlmostEqual(
                    rod.elastic_energy(state.positions, state.rotations)["total"],
                    transformed_rod.elastic_energy(
                        transformed_state.positions, transformed_state.rotations
                    )["total"],
                    delta=2e-11,
                )

                force = np.zeros((len(parameter), 6))
                force[:, :3] = np.column_stack((
                    np.linspace(1e-4, 2e-4, len(parameter)),
                    np.linspace(-2e-4, 1e-4, len(parameter)),
                    np.linspace(0.5e-4, -0.5e-4, len(parameter)),
                ))
                force[:, 3:] = np.column_stack((
                    np.linspace(1e-5, 2e-5, len(parameter)),
                    np.linspace(-1.5e-5, 0.5e-5, len(parameter)),
                    np.linspace(0.5e-5, -1e-5, len(parameter)),
                ))
                transformed_force = force.copy()
                transformed_force[:, :3] = force[:, :3] @ rotation.T
                transformed_force[:, 3:] = force[:, 3:] @ rotation.T
                options = ImplicitEulerOptions(
                    max_iterations=40,
                    relative_tolerance=2e-10,
                    absolute_tolerance=1e-13,
                    mass_damping=0.025,
                    stiffness_damping=0.0002,
                )
                reference = implicit_euler_step(
                    rod, state, mass, 1.0 / 1200.0,
                    external_force=force, options=options,
                )
                candidate = implicit_euler_step(
                    transformed_rod, transformed_state, transformed_mass,
                    1.0 / 1200.0,
                    external_force=transformed_force, options=options,
                )
                self.assertTrue(reference.success, reference.diagnostics.status)
                self.assertTrue(candidate.success, candidate.diagnostics.status)
                np.testing.assert_allclose(
                    candidate.state.positions,
                    reference.state.positions @ rotation.T + translation,
                    rtol=2e-8,
                    atol=2e-9,
                )
                np.testing.assert_allclose(
                    candidate.state.rotations,
                    np.einsum("ij,njk->nik", rotation, reference.state.rotations),
                    rtol=2e-8,
                    atol=2e-9,
                )
                np.testing.assert_allclose(
                    candidate.state.linear_velocities,
                    reference.state.linear_velocities @ rotation.T,
                    rtol=2e-8,
                    atol=2e-9,
                )
                np.testing.assert_allclose(
                    candidate.state.angular_velocities,
                    reference.state.angular_velocities @ rotation.T,
                    rtol=2e-8,
                    atol=2e-9,
                )
                self.assertLess(reference.diagnostics.final_relative_residual, 2e-9)
                self.assertLess(candidate.diagnostics.final_relative_residual, 2e-9)

    def test_free_rod_momentum_study_reports_unforced_balance_diagnostics(self):
        result = run_study(
            node_count=5,
            dts=(0.0005, 0.00025),
            final_time=0.0005,
        )
        self.assertFalse(
            result["momentum_is_expected_to_be_exactly_conserved_by_this_approximate_step"]
        )
        self.assertEqual(len(result["cases"]), len(GEOMETRIES) * 2)
        for case in result["cases"]:
            self.assertEqual(case["fixed_nodes"], [])
            self.assertFalse(case["external_generalized_loads"])
            self.assertEqual(case["rayleigh_damping"], {"mass": 0.0, "stiffness": 0.0})
            for name in (
                "final_relative_linear_momentum_drift",
                "final_relative_angular_momentum_drift",
                "maximum_relative_nonlinear_residual",
                "maximum_relative_linear_residual",
            ):
                self.assertTrue(np.isfinite(case[name]), (case["geometry"], name))
                self.assertGreaterEqual(case[name], 0.0)
            self.assertGreaterEqual(case["maximum_newton_iterations"], 0)

    def test_relative_momentum_drift_is_zero_for_identical_snapshots(self):
        _, mass, state = build_free_case(5, "curved")
        snapshot = momentum_snapshot(state, mass)
        self.assertEqual(relative_momentum_drift(snapshot, snapshot), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
