import json
import unittest
from unittest.mock import patch

import numpy as np

from experiments.strand_dynamics.run_cosserat_implicit_exact_hessian_study import (
    _indefinite_curvature_probe,
    run_study,
)

from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    RodMassProperties,
    assemble_implicit_euler_newton_system,
    implicit_euler_step,
    so3_left_jacobian,
)
from experiments.strand_dynamics.cosserat_implicit_exact_hessian import (
    _rotation_chart_curvature,
    assemble_exact_implicit_euler_hessian,
    implicit_euler_exact_newton_reference_step,
)
from experiments.strand_dynamics.cosserat_implicit_trust_region import (
    implicit_euler_exact_trust_region_reference_step,
)
from experiments.strand_dynamics.cosserat_residual_jacobian_sweep import (
    run_high_stiffness_residual_jacobian_sweep,
)
from experiments.strand_dynamics.cosserat_rod import (
    DiscreteCosseratRod,
    so3_exp,
    so3_log,
)
from experiments.strand_dynamics.cosserat_discrete_momentum import (
    so3_left_jacobian_directional_derivative,
)
from experiments.strand_dynamics.cosserat_quadratic_trust_region import (
    solve_quadratic_trust_region,
)
from experiments.strand_dynamics.export_cosserat_dynamics import (
    build_coupled_variable_density_system,
)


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

    def test_smoke_study_excludes_extended_parameter_sweeps(self):
        module = "experiments.strand_dynamics.run_cosserat_implicit_exact_hessian_study"
        with (
            patch(f"{module}._cases", return_value=[]),
            patch(f"{module}._indefinite_curvature_probe", side_effect=AssertionError),
            patch(f"{module}._globalization_parameter_matrix", side_effect=AssertionError),
            patch(
                f"{module}._residual_merit_fallback_parameter_matrix",
                return_value={"executed": True, "case_count": 1, "scope": "targeted"},
            ) as fallback_matrix,
        ):
            result = run_study(smoke=True, repeats=1)

        self.assertEqual(result["case_count"], 0)
        self.assertEqual(result["failure_count"], 0)
        self.assertFalse(result["methodology"]["extended_stress_studies_executed"])
        self.assertTrue(result["methodology"]["targeted_fallback_smoke_executed"])
        fallback_matrix.assert_called_once_with(smoke=True)
        self.assertTrue(result["residual_merit_fallback_parameter_matrix"]["executed"])
        for key in ("curvature_probe", "globalization_parameter_matrix"):
            self.assertFalse(result[key]["executed"])
            self.assertIn("bounded smoke run", result[key]["reason"])

    def test_rotation_chart_curvature_is_symmetric_and_matches_connection_form(self):
        increments = np.zeros((2, 6), dtype=np.float64)
        increments[:, 3:] = np.array((
            (0.31, -0.42, 0.17),
            (1.15, 0.48, -0.63),
        ))
        gradients = np.zeros((2, 6), dtype=np.float64)
        gradients[:, 3:] = np.array((
            (0.7, -0.1, 0.9),
            (-1.2, 0.35, 0.6),
        ))

        curvature = _rotation_chart_curvature(increments, gradients)
        np.testing.assert_array_equal(curvature, curvature.T)

        basis = np.eye(3)
        for node in range(2):
            phi = increments[node, 3:]
            gradient = gradients[node, 3:]
            jacobian = so3_left_jacobian(phi)
            derivatives = [
                so3_left_jacobian_directional_derivative(phi, basis[index])
                for index in range(3)
            ]
            for row in range(3):
                for column in range(3):
                    symmetric_form = 0.5 * float(np.dot(
                        gradient,
                        derivatives[column][:, row]
                        + derivatives[row][:, column],
                    ))
                    connection_form = float(np.dot(
                        gradient,
                        derivatives[column][:, row],
                    )) - 0.5 * float(np.dot(
                        gradient,
                        np.cross(jacobian[:, column], jacobian[:, row]),
                    ))
                    self.assertAlmostEqual(
                        symmetric_form, connection_form,
                        delta=2e-14 * max(1.0, abs(symmetric_form), abs(connection_form)),
                    )
                    identity_defect = (
                        derivatives[column] @ basis[row]
                        - derivatives[row] @ basis[column]
                        + np.cross(jacobian[:, row], jacobian[:, column])
                    )
                    np.testing.assert_allclose(
                        identity_defect, 0.0, rtol=0.0, atol=3e-14
                    )

    def test_high_stiffness_chart_hessian_passes_quadratic_symmetry_guard(self):
        values = build_coupled_variable_density_system(
            node_count=5, dt=0.1, seed=1741
        )
        rest_positions = np.asarray(values["rest_positions"], dtype=np.float64)
        rest_rotations = np.asarray(values["rest_rotations"], dtype=np.float64)
        shear_unit = np.array((
            (3.0, 0.2, 0.0),
            (0.2, 2.0, 0.1),
            (0.0, 0.1, 1.5),
        ))
        curvature_unit = np.array((
            (2.5, 0.1, 0.0),
            (0.1, 1.8, 0.15),
            (0.0, 0.15, 2.2),
        ))
        rod = DiscreteCosseratRod(
            rest_positions,
            rest_rotations,
            shear_stiffness=1e7 * shear_unit,
            curvature_stiffness=1e7 * curvature_unit,
        )
        deformation_scale = 0.5
        positions = rest_positions + deformation_scale * (
            np.asarray(values["positions"], dtype=np.float64) - rest_positions
        )
        rotations = np.stack([
            so3_exp(
                deformation_scale
                * so3_log(
                    np.asarray(values["rotations"], dtype=np.float64)[node]
                    @ rest_rotations[node].T
                )
            ) @ rest_rotations[node]
            for node in range(5)
        ])
        state = RodDynamicState(
            positions,
            rotations,
            deformation_scale
            * np.asarray(values["linear_velocities"], dtype=np.float64),
            deformation_scale
            * np.asarray(values["angular_velocities"], dtype=np.float64),
            0.0,
        )
        mass = RodMassProperties(
            0.5 * np.asarray(values["masses"], dtype=np.float64),
            0.5 * np.asarray(values["body_rotational_inertia"], dtype=np.float64),
        )
        options = ImplicitEulerOptions(
            max_iterations=100,
            relative_tolerance=1e-9,
            absolute_tolerance=1e-12,
            fixed_nodes=(),
        )
        gravity = np.array((0.0, -9.81, 0.0))
        zero_increment = np.zeros((5, 6), dtype=np.float64)
        initial = assemble_exact_implicit_euler_hessian(
            rod, state, mass, 0.1, gravity=gravity,
            options=options, increment=zero_increment,
        )
        first_step = solve_quadratic_trust_region(
            np.asarray(initial["hessian"]),
            np.asarray(initial["residual"]).reshape(-1),
            0.005,
        )
        coordinate_scale = np.asarray(initial["coordinate_scale"])
        increment = first_step.step.reshape(5, 6) * coordinate_scale[None, :]
        second = assemble_exact_implicit_euler_hessian(
            rod, state, mass, 0.1, gravity=gravity,
            options=options, increment=increment,
        )
        hessian = np.asarray(second["hessian"], dtype=np.float64)
        relative_asymmetry = float(
            np.linalg.norm(hessian - hessian.T, ord=2)
            / np.linalg.norm(hessian, ord=2)
        )
        self.assertLessEqual(
            relative_asymmetry,
            100.0 * np.finfo(np.float64).eps,
        )
        next_step = solve_quadratic_trust_region(
            hessian,
            np.asarray(second["residual"]).reshape(-1),
            0.01,
        )
        self.assertTrue(np.all(np.isfinite(next_step.step)))
        self.assertLessEqual(
            next_step.step_norm,
            0.01 * (1.0 + 100.0 * np.finfo(np.float64).eps),
        )

    def test_exact_objective_hessian_matches_centered_residual_jacobian(self):
        exact_assembly = assemble_exact_implicit_euler_hessian(
            self.rod,
            self.state,
            self.mass,
            self.dt,
            gravity=np.array((0.0, -9.81, 0.0)),
            options=self.options,
            increment=self.increment,
        )
        exact = exact_assembly["hessian"]
        reference = self._system(self.increment)
        np.testing.assert_allclose(
            exact_assembly["objective"], reference["objective"],
            rtol=1e-13, atol=1e-13,
        )
        self.assertEqual(
            exact_assembly["objective_roundoff_estimate"],
            reference["objective_roundoff_estimate"],
        )
        self.assertEqual(
            exact_assembly["objective_component_abs_sum"],
            reference["objective_component_abs_sum"],
        )
        self.assertEqual(
            exact_assembly["objective_operation_count"],
            reference["objective_operation_count"],
        )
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

    def test_exact_residual_merit_newton_matches_gauss_newton_solution(self):
        options = ImplicitEulerOptions(
            max_iterations=30,
            relative_tolerance=2e-11,
            absolute_tolerance=1e-13,
            mass_damping=0.35,
            stiffness_damping=0.0002,
        )
        gravity = np.array((0.0, -9.81, 0.0))
        gauss_newton = implicit_euler_step(
            self.rod, self.state, self.mass, self.dt,
            gravity=gravity, options=options,
        )
        exact_newton = implicit_euler_exact_newton_reference_step(
            self.rod, self.state, self.mass, self.dt,
            gravity=gravity, options=options,
        )
        self.assertTrue(gauss_newton.success, gauss_newton.diagnostics.status)
        self.assertTrue(exact_newton.success, exact_newton.diagnostics.status)
        self.assertEqual(exact_newton.diagnostics.status, "converged")
        self.assertLessEqual(exact_newton.diagnostics.final_relative_residual, 2e-11)
        self.assertLessEqual(
            exact_newton.diagnostics.maximum_linear_relative_residual, 5e-9
        )
        np.testing.assert_allclose(
            exact_newton.state.positions,
            gauss_newton.state.positions,
            rtol=2e-8,
            atol=2e-10,
        )
        np.testing.assert_allclose(
            exact_newton.state.linear_velocities,
            gauss_newton.state.linear_velocities,
            rtol=2e-7,
            atol=2e-9,
        )
        for node in range(len(self.rest_positions)):
            relative_rotation = (
                gauss_newton.state.rotations[node].T
                @ exact_newton.state.rotations[node]
            )
            self.assertLess(float(np.linalg.norm(so3_log(relative_rotation))), 2e-7)
        self.assertTrue(exact_newton.diagnostics.iteration_history)
        for entry in exact_newton.diagnostics.iteration_history:
            if entry["status"] == "accepted":
                self.assertLess(entry["merit_directional_derivative"], 0.0)
                self.assertGreater(entry["line_search_trials"], 0)

    def test_exact_hessian_trust_region_matches_gauss_newton_solution(self):
        options = ImplicitEulerOptions(
            max_iterations=40,
            relative_tolerance=2e-11,
            absolute_tolerance=1e-13,
            mass_damping=0.35,
            stiffness_damping=0.0002,
        )
        gravity = np.array((0.0, -9.81, 0.0))
        gauss_newton = implicit_euler_step(
            self.rod, self.state, self.mass, self.dt,
            gravity=gravity, options=options,
        )
        trust_region = implicit_euler_exact_trust_region_reference_step(
            self.rod, self.state, self.mass, self.dt,
            gravity=gravity, options=options,
        )
        self.assertTrue(gauss_newton.success, gauss_newton.diagnostics.status)
        self.assertTrue(trust_region.success, trust_region.diagnostics.status)
        self.assertLessEqual(
            trust_region.diagnostics.final_relative_residual, 2e-11
        )
        accepted = [
            entry for entry in trust_region.diagnostics.iteration_history
            if entry["status"] == "accepted"
        ]
        self.assertTrue(accepted)
        for entry in accepted:
            self.assertGreater(entry["actual_reduction"], 0.0)
            self.assertGreater(entry["predicted_reduction"], 0.0)
            self.assertGreater(entry["reduction_ratio"], 0.1)
            self.assertGreater(entry["increment_change_norm"], 0.0)
            self.assertFalse(entry["candidate_increment_unchanged"])
        np.testing.assert_allclose(
            trust_region.state.positions, gauss_newton.state.positions,
            rtol=3e-7, atol=3e-9,
        )
        for node in range(len(self.rest_positions)):
            relative_rotation = (
                gauss_newton.state.rotations[node].T
                @ trust_region.state.rotations[node]
            )
            self.assertLess(float(np.linalg.norm(so3_log(relative_rotation))), 3e-6)

    def test_exact_residual_trust_region_matches_gauss_newton_solution(self):
        options = ImplicitEulerOptions(
            max_iterations=40,
            relative_tolerance=2e-11,
            absolute_tolerance=1e-13,
            mass_damping=0.35,
            stiffness_damping=0.0002,
        )
        gravity = np.array((0.0, -9.81, 0.0))
        gauss_newton = implicit_euler_step(
            self.rod, self.state, self.mass, self.dt,
            gravity=gravity, options=options,
        )
        residual_trust_region = implicit_euler_exact_trust_region_reference_step(
            self.rod, self.state, self.mass, self.dt,
            gravity=gravity, options=options, merit_mode="residual",
        )
        self.assertTrue(gauss_newton.success, gauss_newton.diagnostics.status)
        self.assertTrue(
            residual_trust_region.success,
            residual_trust_region.diagnostics.status,
        )
        self.assertLessEqual(
            residual_trust_region.diagnostics.final_relative_residual, 2e-11
        )
        accepted = [
            entry for entry in residual_trust_region.diagnostics.iteration_history
            if entry["status"] == "accepted"
        ]
        self.assertTrue(accepted)
        for entry in accepted:
            self.assertEqual(entry["merit_mode"], "residual")
            self.assertGreater(entry["actual_reduction"], 0.0)
            self.assertGreater(entry["predicted_reduction"], 0.0)
            self.assertGreater(entry["reduction_ratio"], 0.1)
            self.assertGreater(entry["increment_change_norm"], 0.0)
            self.assertFalse(entry["candidate_increment_unchanged"])
        kkt_records = [
            entry for entry in residual_trust_region.diagnostics.iteration_history
            if "subproblem_stationarity_norm" in entry
        ]
        self.assertTrue(kkt_records)
        for entry in kkt_records:
            stationarity_norm = float(entry["subproblem_stationarity_norm"])
            model_scale = float(entry["subproblem_model_scale"])
            relative_stationarity = float(
                entry["subproblem_stationarity_relative"]
            )
            expected_scale = (
                float(entry["subproblem_gradient_norm"])
                + (
                    float(entry["subproblem_operator_norm"]) ** 2
                    + abs(float(entry["multiplier"]))
                ) * float(entry["step_norm"])
            )
            self.assertAlmostEqual(
                model_scale,
                expected_scale,
                delta=8.0 * np.finfo(np.float64).eps
                * max(expected_scale, model_scale, np.finfo(np.float64).tiny),
            )
            self.assertGreater(model_scale, 0.0)
            self.assertAlmostEqual(
                relative_stationarity,
                stationarity_norm / model_scale,
                delta=8.0 * np.finfo(np.float64).eps
                * max(abs(relative_stationarity), np.finfo(np.float64).tiny),
            )
            self.assertLessEqual(relative_stationarity, 2e-8)
        self.assertAlmostEqual(
            residual_trust_region.diagnostics.maximum_linear_relative_residual,
            max(
                float(entry["subproblem_stationarity_relative"])
                for entry in kkt_records
            ),
            delta=8.0 * np.finfo(np.float64).eps
            * max(
                abs(
                    residual_trust_region.diagnostics.maximum_linear_relative_residual
                ),
                np.finfo(np.float64).tiny,
            ),
        )
        np.testing.assert_allclose(
            residual_trust_region.state.positions,
            gauss_newton.state.positions,
            rtol=3e-7,
            atol=3e-9,
        )
        for node in range(len(self.rest_positions)):
            relative_rotation = (
                gauss_newton.state.rotations[node].T
                @ residual_trust_region.state.rotations[node]
            )
            self.assertLess(float(np.linalg.norm(so3_log(relative_rotation))), 3e-6)

    def test_exact_newton_chart_failure_rolls_back_complete_state(self):
        state = self.state.copy()
        state.linear_velocities[:] = 0.0
        state.angular_velocities[:] = 0.0
        state.angular_velocities[1, 0] = 100.0
        options = ImplicitEulerOptions(
            max_iterations=5,
            max_line_search_iterations=1,
            rotation_chart_limit=1e-4,
        )
        result = implicit_euler_exact_newton_reference_step(
            self.rod, state, self.mass, self.dt, options=options
        )
        self.assertFalse(result.success)
        self.assertEqual(result.diagnostics.status, "line_search_failed")
        np.testing.assert_array_equal(result.state.positions, state.positions)
        np.testing.assert_array_equal(result.state.rotations, state.rotations)
        np.testing.assert_array_equal(
            result.state.linear_velocities, state.linear_velocities
        )
        np.testing.assert_array_equal(
            result.state.angular_velocities, state.angular_velocities
        )
        self.assertEqual(result.state.time, state.time)

    def test_trust_region_uses_residual_fallback_for_unresolved_objective_reduction(self):
        values = build_coupled_variable_density_system(
            node_count=5, dt=0.1, seed=1741
        )
        rest_positions = np.asarray(values["rest_positions"], dtype=np.float64)
        rest_rotations = np.asarray(values["rest_rotations"], dtype=np.float64)
        shear_unit = np.array((
            (3.0, 0.2, 0.0),
            (0.2, 2.0, 0.1),
            (0.0, 0.1, 1.5),
        ))
        curvature_unit = np.array((
            (2.5, 0.1, 0.0),
            (0.1, 1.8, 0.15),
            (0.0, 0.15, 2.2),
        ))
        rod = DiscreteCosseratRod(
            rest_positions,
            rest_rotations,
            shear_stiffness=1e7 * shear_unit,
            curvature_stiffness=1e7 * curvature_unit,
        )
        deformation_scale = 0.5
        positions = rest_positions + deformation_scale * (
            np.asarray(values["positions"], dtype=np.float64) - rest_positions
        )
        rotations = np.stack([
            so3_exp(
                deformation_scale
                * so3_log(
                    np.asarray(values["rotations"], dtype=np.float64)[node]
                    @ rest_rotations[node].T
                )
            ) @ rest_rotations[node]
            for node in range(5)
        ])
        state = RodDynamicState(
            positions,
            rotations,
            deformation_scale
            * np.asarray(values["linear_velocities"], dtype=np.float64),
            deformation_scale
            * np.asarray(values["angular_velocities"], dtype=np.float64),
            0.0,
        )
        mass = RodMassProperties(
            0.5 * np.asarray(values["masses"], dtype=np.float64),
            0.5 * np.asarray(values["body_rotational_inertia"], dtype=np.float64),
        )
        options = ImplicitEulerOptions(
            max_iterations=100,
            relative_tolerance=1e-9,
            absolute_tolerance=1e-12,
            fixed_nodes=(),
        )
        result = implicit_euler_exact_trust_region_reference_step(
            rod,
            state,
            mass,
            0.1,
            gravity=np.array((0.0, -9.81, 0.0)),
            options=options,
            initial_radius=0.01,
            minimum_radius=1e-10,
        )
        fallback_acceptances = [
            entry for entry in result.diagnostics.iteration_history
            if entry.get("status") == "accepted"
            and entry.get("acceptance_mode") == "residual_roundoff_fallback"
        ]
        self.assertTrue(
            fallback_acceptances,
            result.diagnostics.status,
        )
        for entry in fallback_acceptances:
            self.assertTrue(entry["objective_reduction_unresolved"])
            self.assertGreater(entry["objective_roundoff_bound"], 0.0)
            self.assertGreater(entry["residual_predicted_reduction"], 0.0)
            self.assertGreater(entry["residual_actual_reduction"], 0.0)
            self.assertGreater(entry["reduction_ratio"], 0.1)
            self.assertLess(
                entry["candidate_residual_norm"], entry["residual_norm"]
            )
            self.assertTrue(np.isfinite(entry["linearized_residual_norm"]))
            self.assertTrue(np.isfinite(entry["residual_model_defect_norm"]))
            self.assertTrue(np.isfinite(entry["residual_model_defect_relative"]))
            self.assertGreaterEqual(entry["residual_model_defect_norm"], 0.0)
            self.assertGreaterEqual(entry["residual_model_defect_relative"], 0.0)
            model_scale = max(
                float(entry["residual_norm"]),
                float(entry["linearized_residual_norm"]),
                np.finfo(np.float64).tiny,
            )
            self.assertEqual(
                entry["residual_model_defect_relative"],
                entry["residual_model_defect_norm"] / model_scale,
            )
            self.assertGreaterEqual(entry["residual_cancellation_ratio"], 0.0)
            self.assertGreaterEqual(
                entry["candidate_residual_cancellation_ratio"], 0.0
            )
        if not result.success:
            np.testing.assert_array_equal(result.state.positions, state.positions)
            np.testing.assert_array_equal(result.state.rotations, state.rotations)
            np.testing.assert_array_equal(
                result.state.linear_velocities, state.linear_velocities
            )
            np.testing.assert_array_equal(
                result.state.angular_velocities, state.angular_velocities
            )
            self.assertEqual(result.state.time, state.time)

    def test_trust_region_chart_failure_exhausts_radius_and_rolls_back(self):
        state = self.state.copy()
        state.linear_velocities[:] = 0.0
        state.angular_velocities[:] = 0.0
        state.angular_velocities[1, 0] = 1000.0
        options = ImplicitEulerOptions(
            max_iterations=5,
            rotation_chart_limit=1e-4,
        )
        result = implicit_euler_exact_trust_region_reference_step(
            self.rod,
            state,
            self.mass,
            self.dt,
            options=options,
            initial_radius=100.0,
            maximum_radius=100.0,
            minimum_radius=99.0,
        )
        self.assertFalse(result.success)
        self.assertEqual(
            result.diagnostics.status, "trust_region_radius_exhausted"
        )
        self.assertEqual(
            result.diagnostics.iteration_history[-1]["status"], "rejected"
        )
        self.assertEqual(
            result.diagnostics.iteration_history[-1]["radius_after"], 99.0
        )
        self.assertGreater(
            result.diagnostics.iteration_history[-1]["increment_change_norm"],
            0.0,
        )
        self.assertFalse(
            result.diagnostics.iteration_history[-1]["candidate_increment_unchanged"]
        )
        np.testing.assert_array_equal(result.state.positions, state.positions)
        np.testing.assert_array_equal(result.state.rotations, state.rotations)
        np.testing.assert_array_equal(
            result.state.linear_velocities, state.linear_velocities
        )
        np.testing.assert_array_equal(
            result.state.angular_velocities, state.angular_velocities
        )
        self.assertEqual(result.state.time, state.time)

    def test_primary_exact_objective_hessian_can_be_indefinite_under_stiff_deformation(self):
        parameter = np.linspace(0.0, 0.8, 3)
        rest_positions = np.column_stack((
            0.25 * np.cos(parameter),
            0.25 * np.sin(parameter),
            0.1 * parameter,
        ))
        rest_rotations = np.stack([
            so3_exp(np.array((0.04 * i, -0.025 * i, 0.03 * i)))
            for i in range(len(parameter))
        ])
        shear = np.array((
            (3.0, 0.2, 0.0),
            (0.2, 2.0, 0.1),
            (0.0, 0.1, 1.5),
        ))
        curvature = np.array((
            (2.5, 0.1, 0.0),
            (0.1, 1.8, 0.15),
            (0.0, 0.15, 2.2),
        ))
        stiffness_scale = 1e7
        rod = DiscreteCosseratRod(
            rest_positions,
            rest_rotations,
            shear_stiffness=stiffness_scale * shear,
            curvature_stiffness=stiffness_scale * curvature,
        )
        positions = rest_positions.copy()
        positions[1] += np.array((0.045, -0.028, 0.021))
        positions[2] += np.array((-0.018, 0.012, 0.009))
        rotations = rest_rotations.copy()
        rotations[1] = (
            so3_exp(np.array((0.11, -0.075, 0.06))) @ rotations[1]
        )
        rotations[2] = (
            so3_exp(np.array((-0.065, 0.09, 0.08))) @ rotations[2]
        )
        state = RodDynamicState(
            positions,
            rotations,
            np.zeros((3, 3)),
            np.zeros((3, 3)),
            0.0,
        )
        mass = RodMassProperties(
            np.array((0.08, 0.13, 0.09)),
            np.stack((
                np.diag((2.1e-3, 1.7e-3, 2.8e-3)),
                np.diag((2.5e-3, 2.0e-3, 3.0e-3)),
                np.diag((1.9e-3, 2.6e-3, 3.2e-3)),
            )),
        )
        dt = 0.1
        exact = assemble_exact_implicit_euler_hessian(
            rod, state, mass, dt
        )["hessian"]
        system = assemble_implicit_euler_newton_system(
            rod, state, mass, dt, increment=np.zeros((3, 6))
        )
        diagonal = np.asarray(system["diagonal"], dtype=np.float64)
        lower = np.asarray(system["lower"], dtype=np.float64)
        gauss_newton = np.zeros_like(exact)
        for node in range(len(diagonal)):
            current = slice(6 * node, 6 * (node + 1))
            gauss_newton[current, current] = diagonal[node]
            if node + 1 < len(diagonal):
                following = slice(6 * (node + 1), 6 * (node + 2))
                gauss_newton[following, current] = lower[node]
                gauss_newton[current, following] = lower[node].T

        exact_minimum = float(np.min(np.linalg.eigvalsh(exact)))
        gauss_newton_minimum = float(np.min(np.linalg.eigvalsh(gauss_newton)))
        self.assertLess(exact_minimum, 0.0)
        self.assertGreater(gauss_newton_minimum, 0.0)
        self.assertTrue(np.all(np.isfinite(exact)))
        np.testing.assert_allclose(exact, exact.T, rtol=2e-9, atol=2e-8)

    def test_indefinite_stress_rejects_roundoff_limited_residual_worsening_gn_step(self):
        probe = _indefinite_curvature_probe()
        severe = next(
            case for case in probe["cases"]
            if case["stiffness_scale"] == 1e7
        )
        gauss_newton = severe["gauss_newton_step"]
        self.assertFalse(gauss_newton["success"])
        self.assertEqual(gauss_newton["status"], "line_search_failed")
        self.assertEqual(
            gauss_newton["terminal_acceptance_mode"],
            "roundoff_residual_merit_rejected",
        )
        self.assertTrue(gauss_newton["terminal_candidate_residual_worse"])
        self.assertTrue(gauss_newton["rollback_preserved"])

        trust_region = severe["exact_hessian_trust_region_step"]
        self.assertGreaterEqual(
            trust_region["negative_exact_hessian_iterations"], 1
        )
        if trust_region["success"]:
            self.assertTrue(np.isfinite(trust_region["final_relative_residual"]))
        else:
            self.assertTrue(trust_region["rollback_preserved"])

    def test_fixed_node_elimination_matches_primary_assembly(self):
        fixed_options = ImplicitEulerOptions(
            mass_damping=0.35,
            stiffness_damping=0.0002,
            fixed_nodes=(0,),
        )
        fixed_increment = self.increment.copy()
        fixed_increment[0] = 0.0
        fixed_state = self.state.copy()
        fixed_state.linear_velocities[0] = 0.0
        fixed_state.angular_velocities[0] = 0.0
        exact = assemble_exact_implicit_euler_hessian(
            self.rod,
            fixed_state,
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


    def test_high_stiffness_residual_jacobian_finite_difference_sweep(self):
        result = run_high_stiffness_residual_jacobian_sweep()
        self.assertEqual(result["case_count"], 8)
        for record in result["records"]:
            self.assertTrue(record["exact_hessian_finite"])
            self.assertTrue(np.isfinite(record["best_relative_frobenius_error"]))
            self.assertTrue(np.isfinite(record["best_maximum_column_relative_error"]))
            self.assertLessEqual(record["best_relative_frobenius_error"], 1e-9)
            self.assertLessEqual(record["best_maximum_column_relative_error"], 1e-8)
            self.assertLessEqual(
                record["exact_hessian_relative_asymmetry"],
                2e-9,
            )
            self.assertEqual(
                len(record["finite_difference_step_sweep"]),
                len(result["step_sizes_scaled_coordinates"]),
            )
        print(
            "HIGH_STIFFNESS_RESIDUAL_JACOBIAN_SWEEP="
            + json.dumps(result, sort_keys=True)
        )

    def test_trust_region_radius_policy_parameters_preserve_defaults(self):
        options = ImplicitEulerOptions(max_iterations=3)
        baseline = implicit_euler_exact_trust_region_reference_step(
            self.rod,
            self.state,
            self.mass,
            self.dt,
            options=options,
            initial_radius=0.01,
            merit_mode="residual",
        )
        explicit_defaults = implicit_euler_exact_trust_region_reference_step(
            self.rod,
            self.state,
            self.mass,
            self.dt,
            options=options,
            initial_radius=0.01,
            merit_mode="residual",
            radius_shrink_threshold=0.25,
            radius_growth_threshold=0.75,
            radius_shrink_factor=0.25,
            radius_growth_factor=2.0,
        )
        self.assertEqual(
            baseline.diagnostics.status,
            explicit_defaults.diagnostics.status,
        )
        baseline_radii = [
            (entry.get("radius_before"), entry.get("radius_after"))
            for entry in baseline.diagnostics.iteration_history
        ]
        explicit_default_radii = [
            (entry.get("radius_before"), entry.get("radius_after"))
            for entry in explicit_defaults.diagnostics.iteration_history
        ]
        self.assertEqual(baseline_radii, explicit_default_radii)
        self.assertEqual(
            baseline.diagnostics.final_residual,
            explicit_defaults.diagnostics.final_residual,
        )
        invalid_policies = (
            {"radius_shrink_threshold": -0.1},
            {"radius_growth_threshold": 0.25},
            {"radius_shrink_factor": 1.0},
            {"radius_growth_factor": 1.0},
        )
        for parameters in invalid_policies:
            with self.subTest(parameters=parameters):
                with self.assertRaises(ValueError):
                    implicit_euler_exact_trust_region_reference_step(
                        self.rod,
                        self.state,
                        self.mass,
                        self.dt,
                        options=options,
                        **parameters,
                    )


if __name__ == "__main__":
    unittest.main()
