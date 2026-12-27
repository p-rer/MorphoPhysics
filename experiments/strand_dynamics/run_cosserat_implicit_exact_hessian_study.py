from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    RodMassProperties,
    RodStepResult,
    assemble_implicit_euler_newton_system,
    circular_section_properties,
    implicit_euler_step,
    lumped_mass_properties_variable_density,
)
from experiments.strand_dynamics.cosserat_implicit_exact_hessian import (
    assemble_exact_implicit_euler_hessian,
    implicit_euler_exact_newton_reference_step,
)
from experiments.strand_dynamics.cosserat_implicit_trust_region import (
    implicit_euler_exact_trust_region_reference_step,
)
from experiments.strand_dynamics.cosserat_rod import (
    DiscreteCosseratRod,
    so3_exp,
    so3_log,
)
from experiments.strand_dynamics.export_cosserat_dynamics import (
    build_coupled_variable_density_system,
)
from experiments.strand_dynamics.run_cosserat_dynamics import _build_case


GRAVITY = np.array((0.0, -9.81, 0.0), dtype=np.float64)


def _state_difference(
    reference: RodDynamicState,
    candidate: RodDynamicState,
    rest_length: float,
) -> dict[str, float]:
    position_difference = candidate.positions - reference.positions
    orientation_errors = np.asarray([
        np.linalg.norm(so3_log(
            reference.rotations[index].T @ candidate.rotations[index]
        ))
        for index in range(len(reference.positions))
    ])
    linear_velocity_difference = (
        candidate.linear_velocities - reference.linear_velocities
    )
    angular_velocity_difference = (
        candidate.angular_velocities - reference.angular_velocities
    )
    position_scale = max(rest_length, np.finfo(np.float64).tiny)
    linear_velocity_scale = max(
        float(np.linalg.norm(reference.linear_velocities)),
        1e-12,
    )
    angular_velocity_scale = max(
        float(np.linalg.norm(reference.angular_velocities)),
        1e-12,
    )
    return {
        "position_rms_over_rest_length": float(
            np.sqrt(np.mean(np.sum(position_difference**2, axis=1)))
            / position_scale
        ),
        "position_max_over_rest_length": float(
            np.max(np.linalg.norm(position_difference, axis=1))
            / position_scale
        ),
        "orientation_rms_rad": float(
            np.sqrt(np.mean(orientation_errors**2))
        ),
        "orientation_max_rad": float(np.max(orientation_errors)),
        "linear_velocity_rms_relative": float(
            np.sqrt(np.mean(np.sum(linear_velocity_difference**2, axis=1)))
            / linear_velocity_scale
        ),
        "angular_velocity_rms_relative": float(
            np.sqrt(np.mean(np.sum(angular_velocity_difference**2, axis=1)))
            / angular_velocity_scale
        ),
    }


def _finite_or_none(value: float) -> float | None:
    result = float(value)
    return result if math.isfinite(result) else None


def _diagnostics(
    result: RodStepResult,
    timing_samples: list[float],
) -> dict[str, Any]:
    history = result.diagnostics.iteration_history
    eigenvalues = [
        float(entry[key])
        for entry in history
        for key in ("exact_hessian_min_eigenvalue", "minimum_hessian_eigenvalue")
        if entry.get(key) is not None
    ]
    maximum_eigenvalues = [
        float(entry[key])
        for entry in history
        for key in ("exact_hessian_max_eigenvalue", "maximum_hessian_eigenvalue")
        if entry.get(key) is not None
    ]
    samples = [float(value) for value in timing_samples]
    return {
        "success": result.success,
        "status": result.diagnostics.status,
        "iterations": result.diagnostics.iterations,
        "line_search_trials": result.diagnostics.line_search_trials,
        "initial_residual": _finite_or_none(result.diagnostics.initial_residual),
        "final_residual": _finite_or_none(result.diagnostics.final_residual),
        "final_relative_residual": _finite_or_none(
            result.diagnostics.final_relative_residual
        ),
        "maximum_linear_relative_residual": _finite_or_none(
            result.diagnostics.maximum_linear_relative_residual
        ),
        "minimum_exact_hessian_eigenvalue":
            min(eigenvalues) if eigenvalues else None,
        "maximum_exact_hessian_eigenvalue":
            max(maximum_eigenvalues) if maximum_eigenvalues else None,
        "exact_hessian_indefinite_observed": any(value < 0.0 for value in eigenvalues),
        "wall_seconds_median": float(np.median(samples)),
        "wall_seconds_min": min(samples),
        "wall_seconds_max": max(samples),
        "wall_seconds_samples": samples,
        "mechanical_energy_change": _finite_or_none(
            result.diagnostics.mechanical_energy_change
        ),
        "damping_dissipation_estimate": _finite_or_none(
            result.diagnostics.damping_dissipation_estimate
        ),
        "external_work_estimate": _finite_or_none(
            result.diagnostics.external_work_estimate
        ),
    }

def _trust_region_diagnostics(
    result: RodStepResult,
    timing_samples: list[float],
) -> dict[str, Any]:
    diagnostics = _diagnostics(result, timing_samples)
    history = result.diagnostics.iteration_history
    ratios = [
        float(entry["reduction_ratio"])
        for entry in history
        if entry.get("reduction_ratio") is not None
        and math.isfinite(float(entry["reduction_ratio"]))
    ]
    radii = [
        float(entry[key])
        for entry in history
        for key in ("radius_before", "radius_after")
        if entry.get(key) is not None
        and math.isfinite(float(entry[key]))
    ]
    diagnostics["trust_region_subproblem_solves"] = result.diagnostics.line_search_trials
    diagnostics["line_search_trials"] = 0
    diagnostics.update({
        "accepted_steps": sum(entry.get("status") == "accepted" for entry in history),
        "rejected_steps": sum(entry.get("status") == "rejected" for entry in history),
        "hard_case_steps": sum(bool(entry.get("hard_case")) for entry in history),
        "minimum_reduction_ratio": min(ratios) if ratios else None,
        "minimum_radius": min(radii) if radii else None,
        "final_radius": (
            float(history[-1]["radius_after"])
            if history and history[-1].get("radius_after") is not None
            else float(history[-1]["radius"])
            if history and history[-1].get("radius") is not None
            else None
        ),
        "iteration_history": [
            {
                key: _finite_or_none(value)
                if isinstance(value, (float, np.floating))
                else value
                for key, value in entry.items()
            }
            for entry in history
        ],
    })
    return diagnostics


def _coupled_case(node_count: int, dt: float, seed: int):
    values = build_coupled_variable_density_system(
        node_count=node_count, dt=dt, seed=seed
    )
    rod = DiscreteCosseratRod(
        np.asarray(values["rest_positions"], dtype=np.float64),
        np.asarray(values["rest_rotations"], dtype=np.float64),
        shear_stiffness=np.asarray(values["shear_stiffness"], dtype=np.float64),
        curvature_stiffness=np.asarray(values["curvature_stiffness"], dtype=np.float64),
    )
    mass = RodMassProperties(
        np.asarray(values["masses"], dtype=np.float64),
        np.asarray(values["body_rotational_inertia"], dtype=np.float64),
    )
    state = RodDynamicState(
        np.asarray(values["positions"], dtype=np.float64),
        np.asarray(values["rotations"], dtype=np.float64),
        np.asarray(values["linear_velocities"], dtype=np.float64),
        np.asarray(values["angular_velocities"], dtype=np.float64),
        0.0,
    )
    return rod, mass, state


def _indefinite_curvature_probe() -> dict[str, Any]:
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
    options = ImplicitEulerOptions(
        max_iterations=100,
        relative_tolerance=1e-9,
        absolute_tolerance=1e-12,
        fixed_nodes=(),
    )

    def step_summary(result: RodStepResult) -> dict[str, Any]:
        history = result.diagnostics.iteration_history
        negative_curvature_count = sum(
            1
            for entry in history
            if (
                entry.get("exact_hessian_min_eigenvalue") is not None
                and float(entry["exact_hessian_min_eigenvalue"]) < 0.0
            ) or (
                entry.get("minimum_hessian_eigenvalue") is not None
                and float(entry["minimum_hessian_eigenvalue"]) < 0.0
            )
        )
        rollback_preserved = (
            np.array_equal(result.state.positions, state.positions)
            and np.array_equal(result.state.rotations, state.rotations)
            and np.array_equal(
                result.state.linear_velocities, state.linear_velocities
            )
            and np.array_equal(
                result.state.angular_velocities, state.angular_velocities
            )
            and result.state.time == state.time
        )
        history_keys = (
            "iteration",
            "status",
            "residual_norm",
            "relative_residual",
            "residual_scale",
            "tolerance",
            "linear_relative_residual",
            "directional_derivative",
            "direction_norm",
            "step_length",
            "step_norm",
            "line_search_trials",
            "objective_before",
            "candidate_objective",
            "armijo_bound",
            "actual_reduction",
            "predicted_reduction",
            "objective_ulp",
            "objective_roundoff_estimate",
            "predicted_reduction_over_objective_roundoff_estimate",
            "candidate_objective_error_bound",
            "residual_merit_bound",
            "candidate_residual_norm",
            "candidate_relative_residual",
            "acceptance_mode",
            "roundoff_fallback_used",
            "predicted_reduction_over_ulp",
            "inertial_component_norm",
            "rhs_component_norm",
            "elastic_component_norm",
            "residual_component_sum_norm",
            "residual_cancellation_ratio",
            "full_step_objective",
            "full_step_actual_reduction",
            "full_step_actual_reduction_over_ulp",
            "full_step_residual_norm",
            "full_step_relative_residual",
            "full_step_residual_reduction_ratio",
            "gauss_newton_min_eigenvalue",
            "gauss_newton_max_eigenvalue",
            "gauss_newton_condition_number",
            "exact_hessian_min_eigenvalue",
            "exact_hessian_max_eigenvalue",
            "reduction_ratio",
            "radius_before",
            "radius_after",
            "multiplier",
            "minimum_hessian_eigenvalue",
            "hard_case",
            "subproblem_stationarity_norm",
        )
        accepted_entries = [
            entry for entry in history if entry.get("status") == "accepted"
        ]
        accepted_step_lengths = [
            float(entry["step_length"])
            for entry in accepted_entries
            if entry.get("step_length") is not None
        ]
        line_search_counts = [
            int(entry["line_search_trials"])
            for entry in history
            if entry.get("line_search_trials") is not None
        ]
        history_tail = [
            {
                key: _finite_or_none(entry[key])
                if isinstance(entry.get(key), (float, np.floating))
                else entry[key]
                for key in history_keys
                if key in entry
            }
            for entry in history[-8:]
        ]
        terminal_entry = history[-1] if history else {}
        terminal_candidate_residual = terminal_entry.get(
            "candidate_residual_norm"
        )
        terminal_residual = terminal_entry.get("residual_norm")
        return {
            "success": result.success,
            "status": result.diagnostics.status,
            "terminal_acceptance_mode": terminal_entry.get("acceptance_mode"),
            "terminal_candidate_residual_worse": (
                float(terminal_candidate_residual) > float(terminal_residual)
                if terminal_candidate_residual is not None
                and terminal_residual is not None else None
            ),
            "iterations": result.diagnostics.iterations,
            "line_search_trials": result.diagnostics.line_search_trials,
            "initial_residual": _finite_or_none(
                result.diagnostics.initial_residual
            ),
            "final_residual": _finite_or_none(
                result.diagnostics.final_residual
            ),
            "final_relative_residual": _finite_or_none(
                result.diagnostics.final_relative_residual
            ),
            "negative_exact_hessian_iterations": negative_curvature_count,
            "accepted_step_count": len(accepted_entries),
            "minimum_accepted_step_length": (
                min(accepted_step_lengths) if accepted_step_lengths else None
            ),
            "accepted_steps_below_1e-3": sum(
                step < 1e-3 for step in accepted_step_lengths
            ),
            "maximum_line_search_trials_per_iteration": (
                max(line_search_counts) if line_search_counts else 0
            ),
            "iteration_history_tail": history_tail,
            "rollback_preserved": (
                rollback_preserved if not result.success else None
            ),
        }

    cases: list[dict[str, Any]] = []
    for stiffness_scale in (1e3, 1e5, 1e7):
        rod = DiscreteCosseratRod(
            rest_positions,
            rest_rotations,
            shear_stiffness=stiffness_scale * shear,
            curvature_stiffness=stiffness_scale * curvature,
        )
        exact = np.asarray(assemble_exact_implicit_euler_hessian(
            rod, state, mass, dt
        )["hessian"], dtype=np.float64)
        system = assemble_implicit_euler_newton_system(
            rod, state, mass, dt, options=options,
            increment=np.zeros((3, 6))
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
        if not exact_minimum < 0.0:
            raise AssertionError(
                "stress probe failed to expose negative exact implicit-Hessian curvature "
                f"at stiffness scale {stiffness_scale:g}"
            )
        if not gauss_newton_minimum > 0.0:
            raise AssertionError(
                "Gauss-Newton reference lost positive definiteness "
                f"at stiffness scale {stiffness_scale:g}"
            )

        gauss_newton_step = implicit_euler_step(
            rod, state, mass, dt, options=options
        )
        exact_newton_step = implicit_euler_exact_newton_reference_step(
            rod, state, mass, dt, options=options
        )
        trust_region_step = implicit_euler_exact_trust_region_reference_step(
            rod, state, mass, dt, options=options
        )
        if stiffness_scale == 1e7 and not gauss_newton_step.success:
            terminal = (
                gauss_newton_step.diagnostics.iteration_history[-1]
                if gauss_newton_step.diagnostics.iteration_history else {}
            )
            if (
                gauss_newton_step.diagnostics.status != "line_search_failed"
                or terminal.get("acceptance_mode")
                != "roundoff_residual_merit_rejected"
                or not step_summary(gauss_newton_step)["rollback_preserved"]
                or float(terminal.get("candidate_residual_norm", math.inf))
                <= float(terminal.get("residual_norm", -math.inf))
            ):
                raise AssertionError(
                    "roundoff-limited residual-worsening GN candidate was not "
                    "rejected with exact rollback"
                )
        cases.append({
            "nodes": len(rest_positions),
            "dt": dt,
            "stiffness_scale": stiffness_scale,
            "exact_minimum_eigenvalue": exact_minimum,
            "gauss_newton_minimum_eigenvalue": gauss_newton_minimum,
            "exact_hessian_indefinite": True,
            "gauss_newton_hessian_positive_definite": True,
            "gauss_newton_step": step_summary(gauss_newton_step),
            "exact_newton_step": step_summary(exact_newton_step),
            "exact_hessian_trust_region_step": step_summary(trust_region_step),
        })

    return {
        "parameter_sweep": [1e3, 1e5, 1e7],
        "nonlinear_iteration_budget": 100,
        "dt": dt,
        "cases": cases,
        "interpretation": (
            "stress-only nonlinear solver probe; outcomes are diagnostic and "
            "are not included in the ordinary-case failure count"
        ),
    }


def _globalization_parameter_matrix() -> dict[str, Any]:
    """Screen exact/GN/trust-region behavior across distinct rod stress families."""
    parameter = np.linspace(0.0, 0.8, 3)
    curved_rest_positions = np.column_stack((
        0.25 * np.cos(parameter),
        0.25 * np.sin(parameter),
        0.1 * parameter,
    ))
    curved_rest_rotations = np.stack([
        so3_exp(np.array((0.04 * i, -0.025 * i, 0.03 * i)))
        for i in range(len(parameter))
    ])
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
    curved_rod = DiscreteCosseratRod(
        curved_rest_positions,
        curved_rest_rotations,
        shear_stiffness=shear_unit,
        curvature_stiffness=curvature_unit,
    )
    curved_positions = curved_rest_positions.copy()
    curved_positions[1] += np.array((0.045, -0.028, 0.021))
    curved_positions[2] += np.array((-0.018, 0.012, 0.009))
    curved_rotations = curved_rest_rotations.copy()
    curved_rotations[1] = (
        so3_exp(np.array((0.11, -0.075, 0.06))) @ curved_rotations[1]
    )
    curved_rotations[2] = (
        so3_exp(np.array((-0.065, 0.09, 0.08))) @ curved_rotations[2]
    )
    curved_state = RodDynamicState(
        curved_positions,
        curved_rotations,
        np.zeros((3, 3)),
        np.zeros((3, 3)),
        0.0,
    )
    curved_mass = RodMassProperties(
        np.array((0.08, 0.13, 0.09)),
        np.stack((
            np.diag((2.1e-3, 1.7e-3, 2.8e-3)),
            np.diag((2.5e-3, 2.0e-3, 3.0e-3)),
            np.diag((1.9e-3, 2.6e-3, 3.2e-3)),
        )),
    )
    helical_rod, helical_mass, helical_state = _coupled_case(
        5, 0.1, 1741
    )
    base_cases = {
        "curved": (curved_rod, curved_mass, curved_state),
        "helical_twisted": (helical_rod, helical_mass, helical_state),
    }
    specifications = (
        ("curved", 0.5, 1e5, 1.0, 0.05),
        ("curved", 1.0, 1e5, 0.5, 0.1),
        ("curved", 1.0, 1e7, 2.0, 0.05),
        ("helical_twisted", 0.5, 1e5, 2.0, 0.1),
        ("helical_twisted", 1.0, 1e7, 1.0, 0.05),
        ("helical_twisted", 0.5, 1e7, 0.5, 0.1),
    )
    options = ImplicitEulerOptions(
        max_iterations=30,
        relative_tolerance=1e-9,
        absolute_tolerance=1e-12,
        fixed_nodes=(),
    )
    trust_region_initial_radii = (0.01, 0.1, 1.0)
    reference_trust_region_radius = 0.1
    followup_iteration_budgets = (60, 100)

    def outcome(
        result: RodStepResult,
        initial: RodDynamicState,
        *,
        inner_residual_kind: str = "linear_system",
    ) -> dict[str, Any]:
        history = result.diagnostics.iteration_history
        negative_curvature = [
            float(entry[key])
            for entry in history
            for key in ("exact_hessian_min_eigenvalue", "minimum_hessian_eigenvalue")
            if entry.get(key) is not None
        ]
        ratios = [
            float(entry["reduction_ratio"])
            for entry in history
            if entry.get("reduction_ratio") is not None
            and math.isfinite(float(entry["reduction_ratio"]))
        ]
        rollback = (
            np.array_equal(result.state.positions, initial.positions)
            and np.array_equal(result.state.rotations, initial.rotations)
            and np.array_equal(
                result.state.linear_velocities, initial.linear_velocities
            )
            and np.array_equal(
                result.state.angular_velocities, initial.angular_velocities
            )
            and result.state.time == initial.time
        )
        history_tail = []
        for entry in history[-6:]:
            summary = {}
            for key in (
                "iteration", "status", "merit_mode", "acceptance_mode",
                "residual_norm", "relative_residual", "candidate_residual_norm",
                "candidate_relative_residual", "objective_actual_reduction",
                "objective_predicted_reduction", "objective_reduction_ratio",
                "objective_roundoff_bound", "objective_reduction_unresolved",
                "residual_merit_before", "candidate_residual_merit",
                "residual_actual_reduction", "residual_predicted_reduction",
                "residual_reduction_ratio", "linearized_residual_norm",
                "residual_model_defect_norm", "residual_model_defect_relative",
                "residual_cancellation_ratio",
                "candidate_residual_cancellation_ratio",
                "residual_component_sum_norm",
                "candidate_residual_component_sum_norm",
                "merit_before", "candidate_merit",
                "actual_reduction", "predicted_reduction", "merit_ulp",
                "actual_reduction_in_merit_ulps",
                "predicted_reduction_in_merit_ulps", "direction_norm",
                "increment_change_norm", "candidate_increment_unchanged",
                "reduction_ratio", "radius_before", "radius_after",
                "radius_shrink_threshold", "radius_growth_threshold",
                "radius_shrink_factor", "radius_growth_factor",
                "step_norm", "multiplier",
                "multiplier_shift", "minimum_hessian_eigenvalue", "hard_case",
                "multiplier_resolution_limited",
                "subproblem_numerical_rank", "subproblem_stationarity_norm",
                "subproblem_stationarity_relative", "error",
                "hessian_norm_2", "hessian_asymmetry_norm_2",
                "hessian_relative_asymmetry_2",
                "world_energy_hessian_relative_asymmetry",
                "chart_curvature_relative_asymmetry",
                "chart_energy_hessian_relative_asymmetry",
                "constant_hessian_relative_asymmetry",
                "scaled_hessian_relative_asymmetry",
                "scaled_hessian_relative_asymmetry_spectral",
            ):
                value = entry.get(key)
                if isinstance(value, (float, np.floating)):
                    summary[key] = _finite_or_none(float(value))
                elif value is not None:
                    summary[key] = value
            history_tail.append(summary)
        history_head = []
        for entry in history[:6]:
            summary = {}
            for key in (
                "iteration", "status", "merit_mode", "acceptance_mode",
                "residual_norm", "relative_residual", "candidate_residual_norm",
                "candidate_relative_residual", "objective_actual_reduction",
                "objective_predicted_reduction", "objective_reduction_ratio",
                "objective_roundoff_bound", "objective_reduction_unresolved",
                "residual_merit_before", "candidate_residual_merit",
                "residual_actual_reduction", "residual_predicted_reduction",
                "residual_reduction_ratio", "linearized_residual_norm",
                "residual_model_defect_norm", "residual_model_defect_relative",
                "residual_cancellation_ratio",
                "candidate_residual_cancellation_ratio",
                "residual_component_sum_norm",
                "candidate_residual_component_sum_norm",
                "merit_before", "candidate_merit",
                "actual_reduction", "predicted_reduction", "merit_ulp",
                "actual_reduction_in_merit_ulps",
                "predicted_reduction_in_merit_ulps", "direction_norm",
                "increment_change_norm", "candidate_increment_unchanged",
                "reduction_ratio", "radius_before", "radius_after",
                "radius_shrink_threshold", "radius_growth_threshold",
                "radius_shrink_factor", "radius_growth_factor",
                "step_norm", "multiplier",
                "multiplier_shift", "minimum_hessian_eigenvalue", "hard_case",
                "multiplier_resolution_limited",
                "subproblem_numerical_rank", "subproblem_stationarity_norm",
                "subproblem_stationarity_relative", "error",
                "hessian_norm_2", "hessian_asymmetry_norm_2",
                "hessian_relative_asymmetry_2",
                "world_energy_hessian_relative_asymmetry",
                "chart_curvature_relative_asymmetry",
                "chart_energy_hessian_relative_asymmetry",
                "constant_hessian_relative_asymmetry",
                "scaled_hessian_relative_asymmetry",
                "scaled_hessian_relative_asymmetry_spectral",
            ):
                value = entry.get(key)
                if isinstance(value, (float, np.floating)):
                    summary[key] = _finite_or_none(float(value))
                elif value is not None:
                    summary[key] = value
            history_head.append(summary)
        observed_radii = [
            float(entry[key])
            for entry in history
            for key in ("radius", "radius_before", "radius_after")
            if entry.get(key) is not None
        ]
        return {
            "success": result.success,
            "status": result.diagnostics.status,
            "iterations": result.diagnostics.iterations,
            "initial_residual": _finite_or_none(
                result.diagnostics.initial_residual
            ),
            "final_residual": _finite_or_none(
                result.diagnostics.final_residual
            ),
            "final_relative_residual": _finite_or_none(
                result.diagnostics.final_relative_residual
            ),
            "maximum_inner_residual_relative": _finite_or_none(
                result.diagnostics.maximum_linear_relative_residual
            ),
            "inner_residual_kind": inner_residual_kind,
            "mechanical_energy_change": _finite_or_none(
                result.diagnostics.mechanical_energy_change
            ),
            "negative_exact_curvature_iterations": sum(
                value < 0.0 for value in negative_curvature
            ),
            "hard_case_steps": sum(
                bool(entry.get("hard_case")) for entry in history
            ),
            "multiplier_resolution_limited_steps": sum(
                bool(entry.get("multiplier_resolution_limited")) for entry in history
            ),
            "accepted_steps": sum(
                entry.get("status") == "accepted" for entry in history
            ),
            "rejected_steps": sum(
                entry.get("status") in ("rejected", "line_search_failed")
                for entry in history
            ),
            "residual_roundoff_fallback_acceptances": sum(
                entry.get("status") == "accepted"
                and entry.get("acceptance_mode") == "residual_roundoff_fallback"
                for entry in history
            ),
            "residual_roundoff_fallback_rejections": sum(
                entry.get("status") == "rejected"
                and entry.get("acceptance_mode") == "residual_roundoff_fallback"
                for entry in history
            ),
            "minimum_reduction_ratio": min(ratios) if ratios else None,
            "last_radius": (
                _finite_or_none(float(history[-1]["radius_after"]))
                if history and history[-1].get("radius_after") is not None
                else None
            ),
            "radius_expansions": sum(
                float(entry["radius_after"]) > float(entry["radius_before"])
                for entry in history
                if entry.get("radius_after") is not None
                and entry.get("radius_before") is not None
            ),
            "radius_contractions": sum(
                float(entry["radius_after"]) < float(entry["radius_before"])
                for entry in history
                if entry.get("radius_after") is not None
                and entry.get("radius_before") is not None
            ),
            "minimum_observed_radius": (
                min(observed_radii) if observed_radii else None
            ),
            "maximum_observed_radius": (
                max(observed_radii) if observed_radii else None
            ),
            "iteration_history_head": history_head,
            "iteration_history_tail": history_tail,
            "rollback_preserved": rollback if not result.success else None,
        }

    records: list[dict[str, Any]] = []
    for geometry, deformation_scale, stiffness_scale, mass_scale, dt in specifications:
        base_rod, base_mass, base_state = base_cases[geometry]
        rod = DiscreteCosseratRod(
            base_rod.rest_positions,
            base_rod.rest_rotations,
            shear_stiffness=stiffness_scale * shear_unit,
            curvature_stiffness=stiffness_scale * curvature_unit,
        )
        positions = rod.rest_positions + deformation_scale * (
            base_state.positions - rod.rest_positions
        )
        rotations = np.stack([
            so3_exp(
                deformation_scale
                * so3_log(
                    base_state.rotations[node] @ rod.rest_rotations[node].T
                )
            ) @ rod.rest_rotations[node]
            for node in range(len(rod.rest_positions))
        ])
        state = RodDynamicState(
            positions,
            rotations,
            deformation_scale * base_state.linear_velocities,
            deformation_scale * base_state.angular_velocities,
            base_state.time,
        )
        mass = RodMassProperties(
            mass_scale * base_mass.masses,
            mass_scale * base_mass.body_rotational_inertia,
        )
        zero_increment = np.zeros((len(positions), 6))
        exact_system = assemble_exact_implicit_euler_hessian(
            rod, state, mass, dt, gravity=GRAVITY,
            options=options, increment=zero_increment,
        )
        gn_system = assemble_implicit_euler_newton_system(
            rod, state, mass, dt, gravity=GRAVITY,
            options=options, increment=zero_increment,
        )
        exact_hessian = np.asarray(exact_system["hessian"], dtype=np.float64)
        diagonal = np.asarray(gn_system["diagonal"], dtype=np.float64)
        lower = np.asarray(gn_system["lower"], dtype=np.float64)
        gn_hessian = np.zeros_like(exact_hessian)
        for node in range(len(diagonal)):
            current = slice(6 * node, 6 * (node + 1))
            gn_hessian[current, current] = diagonal[node]
            if node + 1 < len(diagonal):
                following = slice(6 * (node + 1), 6 * (node + 2))
                gn_hessian[following, current] = lower[node]
                gn_hessian[current, following] = lower[node].T

        gauss_newton = implicit_euler_step(
            rod, state, mass, dt, gravity=GRAVITY, options=options
        )
        exact_newton = implicit_euler_exact_newton_reference_step(
            rod, state, mass, dt, gravity=GRAVITY, options=options
        )
        trust_region_radius_results = [
            (
                initial_radius,
                implicit_euler_exact_trust_region_reference_step(
                    rod, state, mass, dt, gravity=GRAVITY, options=options,
                    initial_radius=initial_radius,
                ),
            )
            for initial_radius in trust_region_initial_radii
        ]
        trust_region = next(
            result for initial_radius, result in trust_region_radius_results
            if initial_radius == reference_trust_region_radius
        )
        residual_trust_region = implicit_euler_exact_trust_region_reference_step(
            rod, state, mass, dt, gravity=GRAVITY, options=options,
            initial_radius=reference_trust_region_radius,
            merit_mode="residual",
        )
        iteration_budget_results = []
        for iteration_budget in followup_iteration_budgets:
            budget_options = ImplicitEulerOptions(
                max_iterations=iteration_budget,
                relative_tolerance=options.relative_tolerance,
                absolute_tolerance=options.absolute_tolerance,
                fixed_nodes=options.fixed_nodes,
            )
            radius_results = [
                (
                    initial_radius,
                    implicit_euler_exact_trust_region_reference_step(
                        rod, state, mass, dt, gravity=GRAVITY,
                        options=budget_options, initial_radius=initial_radius,
                    ),
                )
                for initial_radius in trust_region_initial_radii
            ]
            residual_result = implicit_euler_exact_trust_region_reference_step(
                rod, state, mass, dt, gravity=GRAVITY,
                options=budget_options,
                initial_radius=reference_trust_region_radius,
                merit_mode="residual",
            )
            iteration_budget_results.append(
                (iteration_budget, radius_results, residual_result)
            )
        rest_length = float(np.sum(rod.rest_lengths))

        def difference(left: RodStepResult, right: RodStepResult):
            if left.success and right.success:
                return _state_difference(left.state, right.state, rest_length)
            return None

        focused_radius_followup: dict[str, Any] | None = None
        if (
            geometry == "helical_twisted"
            and len(positions) == 5
            and deformation_scale == 0.5
            and stiffness_scale == 1e7
            and mass_scale == 0.5
            and dt == 0.1
        ):
            # Refine the radius interval only for the unresolved 5-node,
            # stiffness-to-mass 2e7 case. Use a fixed selection rule so the
            # longer-budget follow-up is reproducible and not hand-picked.
            focused_radii = (0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02)
            focused_initial_budget = 100
            focused_options = ImplicitEulerOptions(
                max_iterations=focused_initial_budget,
                relative_tolerance=options.relative_tolerance,
                absolute_tolerance=options.absolute_tolerance,
                fixed_nodes=options.fixed_nodes,
            )
            focused_initial: dict[str, dict[float, RodStepResult]] = {
                "objective": {},
                "residual": {},
            }
            for focused_merit in ("objective", "residual"):
                for focused_radius in focused_radii:
                    focused_initial[focused_merit][focused_radius] = (
                        implicit_euler_exact_trust_region_reference_step(
                            rod, state, mass, dt, gravity=GRAVITY,
                            options=focused_options,
                            initial_radius=focused_radius,
                            merit_mode=focused_merit,
                        )
                    )
            selected_radii: dict[str, list[float]] = {}
            for focused_merit, results_by_radius in focused_initial.items():
                selected_radii[focused_merit] = sorted(
                    results_by_radius,
                    key=lambda value: (
                        results_by_radius[value].diagnostics.final_residual,
                        results_by_radius[value].diagnostics.iterations,
                        value,
                    ),
                )[:2]
            extended_results = []
            for focused_budget in (200, 500):
                budget_options = ImplicitEulerOptions(
                    max_iterations=focused_budget,
                    relative_tolerance=options.relative_tolerance,
                    absolute_tolerance=options.absolute_tolerance,
                    fixed_nodes=options.fixed_nodes,
                )
                for focused_merit, radii in selected_radii.items():
                    for focused_radius in radii:
                        result = implicit_euler_exact_trust_region_reference_step(
                            rod, state, mass, dt, gravity=GRAVITY,
                            options=budget_options,
                            initial_radius=focused_radius,
                            merit_mode=focused_merit,
                        )
                        extended_results.append({
                            "iteration_budget": focused_budget,
                            "merit_mode": focused_merit,
                            "initial_radius": focused_radius,
                            **outcome(
                                result, state,
                                inner_residual_kind="trust_region_kkt_stationarity",
                            ),
                        })

            # The baseline policy doubles the radius after rho > 0.75. The
            # first two steps in the target case had rho ~= 1, but the resulting
            # radius 0.08 overshot severely. Compare smaller growth factors and
            # delayed expansion without changing the acceptance rule.
            radius_policy_specs = (
                {
                    "name": "growth_factor_1_25",
                    "radius_growth_factor": 1.25,
                    "radius_growth_threshold": 0.75,
                },
                {
                    "name": "growth_factor_1_5",
                    "radius_growth_factor": 1.5,
                    "radius_growth_threshold": 0.75,
                },
                {
                    "name": "delayed_expansion",
                    "radius_growth_factor": 2.0,
                    "radius_growth_threshold": 1.1,
                },
            )
            policy_budget = 200
            policy_options = ImplicitEulerOptions(
                max_iterations=policy_budget,
                relative_tolerance=options.relative_tolerance,
                absolute_tolerance=options.absolute_tolerance,
                fixed_nodes=options.fixed_nodes,
            )
            policy_budget_200 = []
            policy_results_200 = []
            for policy in radius_policy_specs:
                parameters = {
                    "radius_growth_factor": policy["radius_growth_factor"],
                    "radius_growth_threshold": policy["radius_growth_threshold"],
                }
                result = implicit_euler_exact_trust_region_reference_step(
                    rod, state, mass, dt, gravity=GRAVITY,
                    options=policy_options,
                    initial_radius=0.02,
                    merit_mode="residual",
                    **parameters,
                )
                policy_results_200.append((policy, result))
                policy_budget_200.append({
                    "radius_policy": policy["name"],
                    "parameters": parameters,
                    **outcome(
                        result, state,
                        inner_residual_kind="trust_region_kkt_stationarity",
                    ),
                })
            selected_policies = sorted(
                policy_results_200,
                key=lambda item: (
                    item[1].diagnostics.final_residual,
                    item[1].diagnostics.iterations,
                    item[0]["name"],
                ),
            )[:2]
            policy_options_500 = ImplicitEulerOptions(
                max_iterations=500,
                relative_tolerance=options.relative_tolerance,
                absolute_tolerance=options.absolute_tolerance,
                fixed_nodes=options.fixed_nodes,
            )
            policy_budget_500 = []
            for policy, _ in selected_policies:
                parameters = {
                    "radius_growth_factor": policy["radius_growth_factor"],
                    "radius_growth_threshold": policy["radius_growth_threshold"],
                }
                result = implicit_euler_exact_trust_region_reference_step(
                    rod, state, mass, dt, gravity=GRAVITY,
                    options=policy_options_500,
                    initial_radius=0.02,
                    merit_mode="residual",
                    **parameters,
                )
                policy_budget_500.append({
                    "radius_policy": policy["name"],
                    "parameters": parameters,
                    **outcome(
                        result, state,
                        inner_residual_kind="trust_region_kkt_stationarity",
                    ),
                })
            baseline_budget_500 = next(
                result for result in extended_results
                if result["iteration_budget"] == 500
                and result["merit_mode"] == "residual"
                and result["initial_radius"] == 0.02
            )
            # Hold the maximum trust-region radius fixed to separate poor
            # radius expansion from a local-model/conditioning floor. These
            # runs use the same residual merit, acceptance threshold, and
            # nonlinear iteration budget; only the radius cap changes.
            radius_cap_budget = 500
            radius_cap_options = ImplicitEulerOptions(
                max_iterations=radius_cap_budget,
                relative_tolerance=options.relative_tolerance,
                absolute_tolerance=options.absolute_tolerance,
                fixed_nodes=options.fixed_nodes,
            )
            radius_cap_results = []
            for radius_cap in (0.001, 0.003, 0.01):
                result = implicit_euler_exact_trust_region_reference_step(
                    rod, state, mass, dt, gravity=GRAVITY,
                    options=radius_cap_options,
                    initial_radius=radius_cap,
                    maximum_radius=radius_cap,
                    merit_mode="residual",
                )
                radius_cap_results.append({
                    "maximum_radius": radius_cap,
                    "initial_radius": radius_cap,
                    "iteration_budget": radius_cap_budget,
                    **outcome(
                        result, state,
                        inner_residual_kind="trust_region_kkt_stationarity",
                    ),
                })
            radius_policy_sweep = {
                "initial_radius": 0.02,
                "selection_rule": (
                    "Run three alternative radius-growth policies for 200 "
                    "iterations; extend the two with the smallest final "
                    "nonlinear residual to 500 iterations. Compare against "
                    "the existing baseline policy at the same initial radius."
                ),
                "baseline_budget_100": outcome(
                    focused_initial["residual"][0.02], state,
                    inner_residual_kind="trust_region_kkt_stationarity",
                ),
                "baseline_budget_500": baseline_budget_500,
                "alternative_policy_budget_200": policy_budget_200,
                "selected_alternative_policies": [
                    policy["name"] for policy, _ in selected_policies
                ],
                "alternative_policy_budget_500": policy_budget_500,
                "fixed_radius_cap_budget": radius_cap_budget,
                "fixed_radius_cap_results": radius_cap_results,
            }
            focused_radius_followup = {
                "target_case": {
                    "geometry": geometry,
                    "nodes": len(positions),
                    "deformation_scale": deformation_scale,
                    "stiffness_scale": stiffness_scale,
                    "mass_scale": mass_scale,
                    "stiffness_to_mass_scale": stiffness_scale / mass_scale,
                    "dt": dt,
                },
                "radius_grid": list(focused_radii),
                "initial_budget": focused_initial_budget,
                "selection_rule": (
                    "For each merit mode, select the two initial radii with "
                    "the smallest raw final nonlinear residual at budget 100; "
                    "rerun those radii at budgets 200 and 500."
                ),
                "budget_100": [
                    {
                        "merit_mode": focused_merit,
                        "initial_radius": focused_radius,
                        **outcome(
                            result, state,
                            inner_residual_kind="trust_region_kkt_stationarity",
                        ),
                    }
                    for focused_merit, results_by_radius in focused_initial.items()
                    for focused_radius, result in results_by_radius.items()
                ],
                "selected_radii": selected_radii,
                "extended_budget_results": extended_results,
                "radius_policy_sweep": radius_policy_sweep,
            }

        records.append({
            "geometry": geometry,
            "focused_high_stiffness_radius_followup": focused_radius_followup,
            "nodes": len(positions),
            "deformation_scale": deformation_scale,
            "stiffness_scale": stiffness_scale,
            "mass_scale": mass_scale,
            "stiffness_to_mass_scale": stiffness_scale / mass_scale,
            "dt": dt,
            "reference_trust_region_initial_radius": reference_trust_region_radius,
            "trust_region_initial_radii": list(trust_region_initial_radii),
            "initial_exact_hessian_minimum_eigenvalue": float(
                np.min(np.linalg.eigvalsh(exact_hessian))
            ),
            "initial_gauss_newton_minimum_eigenvalue": float(
                np.min(np.linalg.eigvalsh(gn_hessian))
            ),
            "gauss_newton": outcome(gauss_newton, state),
            "exact_newton": outcome(exact_newton, state),
            "exact_hessian_trust_region": outcome(
                trust_region, state, inner_residual_kind="trust_region_kkt_stationarity"
            ),
            "exact_hessian_trust_region_radius_sweep": [
                {
                    "initial_radius": initial_radius,
                    **outcome(
                        result, state,
                        inner_residual_kind="trust_region_kkt_stationarity",
                    ),
                    "state_difference_vs_reference_radius": difference(
                        result, trust_region
                    ),
                }
                for initial_radius, result in trust_region_radius_results
            ],
            "trust_region_iteration_budget_sweep": [
                {
                    "iteration_budget": iteration_budget,
                    "objective_merit_by_radius": [
                        {
                            "initial_radius": initial_radius,
                            **outcome(
                                result, state,
                                inner_residual_kind="trust_region_kkt_stationarity",
                            ),
                            "state_difference_vs_reference_radius": difference(
                                result,
                                next(
                                    reference
                                    for radius, reference in radius_results
                                    if radius == reference_trust_region_radius
                                ),
                            ),
                        }
                        for initial_radius, result in radius_results
                    ],
                    "residual_merit_at_reference_radius": outcome(
                        residual_result, state,
                        inner_residual_kind="trust_region_kkt_stationarity",
                    ),
                    "residual_vs_objective_reference_state": difference(
                        residual_result,
                        next(
                            reference
                            for radius, reference in radius_results
                            if radius == reference_trust_region_radius
                        ),
                    ),
                }
                for iteration_budget, radius_results, residual_result
                in iteration_budget_results
            ],
            "exact_residual_trust_region": outcome(
                residual_trust_region, state,
                inner_residual_kind="trust_region_kkt_stationarity",
            ),
            "exact_newton_vs_gauss_newton": difference(exact_newton, gauss_newton),
            "trust_region_vs_gauss_newton": difference(trust_region, gauss_newton),
            "trust_region_vs_exact_newton": difference(trust_region, exact_newton),
            "residual_trust_region_vs_gauss_newton": difference(
                residual_trust_region, gauss_newton
            ),
            "residual_trust_region_vs_exact_newton": difference(
                residual_trust_region, exact_newton
            ),
            "residual_trust_region_vs_objective_trust_region": difference(
                residual_trust_region, trust_region
            ),
        })

    return {
        "case_count": len(records),
        "iteration_budget": options.max_iterations,
        "followup_iteration_budgets": list(followup_iteration_budgets),
        "reference_trust_region_initial_radius": reference_trust_region_radius,
        "trust_region_initial_radii": list(trust_region_initial_radii),
        "residual_merit_norm": (
            "Euclidean norm of the solver-scaled residual; comparisons are conditional "
            "on the generalized coordinate scaling used by the rod step"
        ),
        "matrix_type": "targeted screening set; not a full factorial design",
        "comparison_contract": (
            "same discrete geometry, initial state, mass scaling, stiffness scaling, "
            "gravity, timestep, and nonlinear stopping tolerances across methods"
        ),
        "globalization_methods": {
            "gauss_newton": "objective Armijo with roundoff-limited residual-merit fallback",
            "exact_newton": "squared-residual merit Armijo with exact objective Hessian",
            "objective_trust_region": "exact objective quadratic model with residual-merit fallback when the actual objective difference is within its estimated roundoff",
            "residual_trust_region": "exact residual-Jacobian least-squares model with actual/predicted squared-residual reduction",
        },
        "interpretation": (
            "diagnostic comparison only; solver discrepancies are not errors against "
            "an exact physical trajectory, and the synthetic stress parameters are "
            "not calibrated material data"
        ),
        "cases": records,
    }


def _residual_merit_fallback_parameter_matrix(*, smoke: bool = False) -> dict[str, Any]:
    """Probe roundoff-limited line-search behavior across dynamic rod families."""
    parameter = np.linspace(0.0, 0.8, 3)
    curved_rest_positions = np.column_stack((
        0.25 * np.cos(parameter),
        0.25 * np.sin(parameter),
        0.1 * parameter,
    ))
    curved_rest_rotations = np.stack([
        so3_exp(np.array((0.04 * i, -0.025 * i, 0.03 * i)))
        for i in range(len(parameter))
    ])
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
    curved_rod = DiscreteCosseratRod(
        curved_rest_positions,
        curved_rest_rotations,
        shear_stiffness=shear_unit,
        curvature_stiffness=curvature_unit,
    )
    curved_positions = curved_rest_positions.copy()
    curved_positions[1] += np.array((0.045, -0.028, 0.021))
    curved_positions[2] += np.array((-0.018, 0.012, 0.009))
    curved_rotations = curved_rest_rotations.copy()
    curved_rotations[1] = (
        so3_exp(np.array((0.11, -0.075, 0.06))) @ curved_rotations[1]
    )
    curved_rotations[2] = (
        so3_exp(np.array((-0.065, 0.09, 0.08))) @ curved_rotations[2]
    )
    curved_state = RodDynamicState(
        curved_positions,
        curved_rotations,
        np.column_stack((
            0.04 * np.sin(parameter),
            0.03 * np.cos(parameter),
            0.02 * parameter,
        )),
        np.column_stack((
            0.1 * parameter,
            -0.05 * parameter,
            0.08 * parameter,
        )),
        0.0,
    )
    helical_rod, _, helical_state = _coupled_case(5, 0.01, 1741)
    base_cases = {
        "curved": (curved_rod, curved_state),
        "helical_twisted": (helical_rod, helical_state),
    }
    all_specifications = (
        ("curved", 0.5, 0.0, 1e5, 1.0, -0.5, 0.05),
        ("curved", 1.0, 1.0, 1e7, 0.5, 0.5, 0.1),
        ("curved", 0.5, 1.0, 1e7, 2.0, -0.5, 0.05),
        ("helical_twisted", 0.5, 0.0, 1e5, 2.0, 0.5, 0.05),
        ("helical_twisted", 1.0, 1.0, 1e7, 1.0, -0.5, 0.1),
        ("helical_twisted", 0.5, 1.0, 1e7, 0.5, 0.5, 0.05),
    )
    targeted_smoke_specification = (
        "helical_twisted", 0.5, 0.0, 1e5, 2.0, 0.5, 0.05
    )
    specifications = (
        (targeted_smoke_specification,) if smoke else all_specifications
    )
    dt = 0.01
    options = ImplicitEulerOptions(
        max_iterations=35,
        relative_tolerance=2e-9,
        absolute_tolerance=1e-14,
        mass_damping=0.03,
        stiffness_damping=0.001,
        fixed_nodes=(),
    )
    cross_section_area, second_moments = circular_section_properties(0.1)

    def summarize_step(result: RodStepResult, previous: RodDynamicState):
        history = result.diagnostics.iteration_history
        mode_counts: dict[str, int] = {}
        for entry in history:
            mode = entry.get("acceptance_mode")
            if mode is not None:
                mode_counts[str(mode)] = mode_counts.get(str(mode), 0) + 1
        fallback_entries = [
            entry for entry in history if entry.get("roundoff_fallback_used")
        ]
        estimates = [
            float(entry["objective_roundoff_estimate"])
            for entry in history
            if entry.get("objective_roundoff_estimate") is not None
            and np.isfinite(float(entry["objective_roundoff_estimate"]))
        ]
        predicted_ratios = [
            float(entry["predicted_reduction_over_objective_roundoff_estimate"])
            for entry in history
            if entry.get("predicted_reduction_over_objective_roundoff_estimate") is not None
            and np.isfinite(float(
                entry["predicted_reduction_over_objective_roundoff_estimate"]
            ))
        ]
        accumulation_error_ratios = [
            float(entry["objective_accumulation_error_over_estimate"])
            for entry in history
            if entry.get("objective_accumulation_error_over_estimate") is not None
            and np.isfinite(float(entry["objective_accumulation_error_over_estimate"]))
        ]
        decimal_error_ratios = [
            float(entry["objective_decimal_error_over_estimate"])
            for entry in history
            if entry.get("objective_decimal_error_over_estimate") is not None
            and np.isfinite(float(entry["objective_decimal_error_over_estimate"]))
        ]
        candidate_decimal_error_ratios = [
            float(entry["candidate_objective_decimal_error_over_estimate"])
            for entry in history
            if entry.get("candidate_objective_decimal_error_over_estimate") is not None
            and np.isfinite(float(entry["candidate_objective_decimal_error_over_estimate"]))
        ]
        fsum_decimal_error_ratios = [
            float(entry["objective_fsum_decimal_error_over_estimate"])
            for entry in history
            if entry.get("objective_fsum_decimal_error_over_estimate") is not None
            and np.isfinite(float(entry["objective_fsum_decimal_error_over_estimate"]))
        ]
        candidate_fsum_decimal_error_ratios = [
            float(entry["candidate_objective_fsum_decimal_error_over_estimate"])
            for entry in history
            if entry.get("candidate_objective_fsum_decimal_error_over_estimate") is not None
            and np.isfinite(float(entry["candidate_objective_fsum_decimal_error_over_estimate"]))
        ]
        condition_numbers = [
            float(entry["gauss_newton_condition_number"])
            for entry in history
            if entry.get("gauss_newton_condition_number") is not None
            and np.isfinite(float(entry["gauss_newton_condition_number"]))
        ]
        history_tail = []
        for entry in history[-6:]:
            summary = {}
            for key in (
                "iteration", "status", "acceptance_mode", "step_length",
                "residual_norm", "relative_residual", "objective_before",
                "candidate_objective", "actual_reduction", "predicted_reduction",
                "objective_roundoff_estimate",
                "objective_component_abs_sum",
                "objective_inertial_component_abs_sum",
                "objective_rhs_component_abs_sum",
                "objective_elastic_component_abs_sum",
                "objective_operation_count",
                "objective_matvec_operation_count",
                "objective_dot_operation_count",
                "objective_energy_sum_operation_count",
                "objective_element_energy_operation_allowance",
                "candidate_objective_roundoff_estimate",
                "candidate_objective_component_abs_sum",
                "candidate_objective_operation_count",
                "objective_fsum_reference",
                "objective_accumulation_abs_error",
                "objective_accumulation_error_over_estimate",
                "objective_decimal_reference",
                "objective_decimal_abs_error",
                "objective_decimal_error_over_estimate",
                "objective_fsum_decimal_abs_error",
                "objective_fsum_decimal_error_over_estimate",
                "candidate_objective_decimal_reference",
                "candidate_objective_decimal_abs_error",
                "candidate_objective_decimal_error_over_estimate",
                "candidate_objective_fsum_decimal_abs_error",
                "candidate_objective_fsum_decimal_error_over_estimate",
                "predicted_reduction_over_objective_roundoff_estimate",
                "candidate_objective_error_bound", "residual_merit_bound",
                "candidate_residual_norm", "candidate_relative_residual",
                "roundoff_fallback_used", "full_step_residual_norm",
                "full_step_residual_reduction_ratio",
            ):
                value = entry.get(key)
                if isinstance(value, (float, np.floating)):
                    summary[key] = _finite_or_none(float(value))
                elif value is not None:
                    summary[key] = value
            history_tail.append(summary)
        rollback = (
            np.array_equal(result.state.positions, previous.positions)
            and np.array_equal(result.state.rotations, previous.rotations)
            and np.array_equal(
                result.state.linear_velocities, previous.linear_velocities
            )
            and np.array_equal(
                result.state.angular_velocities, previous.angular_velocities
            )
            and result.state.time == previous.time
        )
        return {
            "success": result.success,
            "status": result.diagnostics.status,
            "iterations": result.diagnostics.iterations,
            "initial_residual": _finite_or_none(
                result.diagnostics.initial_residual
            ),
            "final_residual": _finite_or_none(
                result.diagnostics.final_residual
            ),
            "final_relative_residual": _finite_or_none(
                result.diagnostics.final_relative_residual
            ),
            "roundoff_fallback_acceptances": len(fallback_entries),
            "roundoff_fallback_step_lengths": [
                _finite_or_none(float(entry["step_length"]))
                for entry in fallback_entries
                if entry.get("step_length") is not None
            ],
            "roundoff_residual_merit_rejections": mode_counts.get(
                "roundoff_residual_merit_rejected", 0
            ),
            "terminal_acceptance_mode": (
                history[-1].get("acceptance_mode") if history else None
            ),
            "iteration_history_tail": history_tail,
            "acceptance_mode_counts": mode_counts,
            "objective_roundoff_estimate_min": min(estimates) if estimates else None,
            "objective_roundoff_estimate_max": max(estimates) if estimates else None,
            "minimum_predicted_reduction_over_roundoff_estimate": (
                min(predicted_ratios) if predicted_ratios else None
            ),
            "maximum_objective_accumulation_error_over_estimate": (
                max(accumulation_error_ratios)
                if accumulation_error_ratios else None
            ),
            "decimal_current_reference_evaluations": len(decimal_error_ratios),
            "decimal_candidate_reference_evaluations": len(candidate_decimal_error_ratios),
            "maximum_current_decimal_error_over_estimate": (
                max(decimal_error_ratios) if decimal_error_ratios else None
            ),
            "maximum_candidate_decimal_error_over_estimate": (
                max(candidate_decimal_error_ratios)
                if candidate_decimal_error_ratios else None
            ),
            "maximum_fsum_decimal_error_over_estimate": (
                max(fsum_decimal_error_ratios)
                if fsum_decimal_error_ratios else None
            ),
            "maximum_candidate_fsum_decimal_error_over_estimate": (
                max(candidate_fsum_decimal_error_ratios)
                if candidate_fsum_decimal_error_ratios else None
            ),
            "maximum_gauss_newton_condition_number": (
                max(condition_numbers) if condition_numbers else None
            ),
            "rollback_preserved": rollback if not result.success else None,
        }

    records: list[dict[str, Any]] = []
    for (
        geometry, deformation_scale, velocity_scale, stiffness_scale,
        mass_scale, density_gradient, final_time,
    ) in specifications:
        base_rod, base_state = base_cases[geometry]
        rod = DiscreteCosseratRod(
            base_rod.rest_positions,
            base_rod.rest_rotations,
            shear_stiffness=stiffness_scale * shear_unit,
            curvature_stiffness=stiffness_scale * curvature_unit,
        )
        positions = rod.rest_positions + deformation_scale * (
            base_state.positions - rod.rest_positions
        )
        rotations = np.stack([
            so3_exp(
                deformation_scale
                * so3_log(
                    base_state.rotations[node] @ rod.rest_rotations[node].T
                )
            ) @ rod.rest_rotations[node]
            for node in range(len(rod.rest_positions))
        ])
        state = RodDynamicState(
            positions,
            rotations,
            velocity_scale * base_state.linear_velocities,
            velocity_scale * base_state.angular_velocities,
            base_state.time,
        )
        arc_coordinates = np.concatenate((
            np.array((0.0,)),
            np.cumsum(rod.rest_lengths),
        ))
        total_length = float(arc_coordinates[-1])
        density_profile = 1.0 + density_gradient * (
            2.0 * arc_coordinates / total_length - 1.0
        )
        nodal_density = 20.0 * mass_scale * density_profile
        mass = lumped_mass_properties_variable_density(
            rod,
            nodal_density=nodal_density,
            cross_section_area=cross_section_area,
            second_moments=second_moments,
        )
        step_count = int(round(final_time / dt))
        step_records = []
        fallback_total = 0
        failure_count = 0
        current = state
        for step_index in range(step_count):
            result = implicit_euler_step(
                rod, current, mass, dt, gravity=GRAVITY, options=options,
                include_decimal_objective_reference=True,
            )
            summary = summarize_step(result, current)
            step_records.append({
                "step": step_index + 1,
                "time_before": current.time,
                "time_after": result.state.time,
                **summary,
            })
            fallback_total += summary["roundoff_fallback_acceptances"]
            if not result.success:
                failure_count += 1
                break
            current = result.state

        records.append({
            "geometry": geometry,
            "nodes": len(rod.rest_positions),
            "deformation_scale": deformation_scale,
            "initial_velocity_scale": velocity_scale,
            "stiffness_scale": stiffness_scale,
            "mass_scale": mass_scale,
            "stiffness_to_mass_scale": stiffness_scale / mass_scale,
            "density_gradient": density_gradient,
            "dt": dt,
            "requested_final_time": final_time,
            "steps_requested": step_count,
            "steps_completed": len(step_records) - failure_count,
            "fallback_acceptances": fallback_total,
            "failed_steps": failure_count,
            "final_time": current.time,
            "final_elastic_energy": float(
                rod.elastic_energy(current.positions, current.rotations)["total"]
            ),
            "step_records": step_records,
        })

    backtracked_fallback_step_lengths = [
        step_length
        for record in records
        for step in record["step_records"]
        for step_length in step["roundoff_fallback_step_lengths"]
        if step_length < 1.0
    ]
    targeted_backtracked_case = next(
        record for record in records
        if (
            record["geometry"] == "helical_twisted"
            and record["stiffness_scale"] == 1e5
            and record["mass_scale"] == 2.0
            and record["density_gradient"] == 0.5
            and record["requested_final_time"] == 0.05
        )
    )
    targeted_backtracked_case_completed = (
        targeted_backtracked_case["steps_completed"]
        == targeted_backtracked_case["steps_requested"]
    )
    targeted_last_step = targeted_backtracked_case["step_records"][-1]
    targeted_backtracked_rejections = [
        float(entry["step_length"])
        for step in targeted_backtracked_case["step_records"]
        for entry in step["iteration_history_tail"]
        if (
            entry.get("acceptance_mode") == "roundoff_residual_merit_rejected"
            and entry.get("step_length") is not None
            and float(entry["step_length"]) < 1.0
        )
    ]
    targeted_backtracked_acceptances = [
        float(step_length)
        for step in targeted_backtracked_case["step_records"]
        for step_length in step["roundoff_fallback_step_lengths"]
        if step_length < 1.0
    ]
    targeted_residual_merit_acceptances = [
        step
        for step in targeted_backtracked_case["step_records"]
        if step["roundoff_fallback_acceptances"] > 0
    ]
    targeted_residual_merit_rejections = [
        step
        for step in targeted_backtracked_case["step_records"]
        if step["roundoff_residual_merit_rejections"] > 0
    ]
    targeted_candidate_reference_evaluations = sum(
        step["decimal_candidate_reference_evaluations"]
        for step in targeted_backtracked_case["step_records"]
    )
    if not targeted_backtracked_case_completed and (
        targeted_last_step["status"] not in (
            "line_search_failed", "nonlinear_iteration_limit"
        )
        or not targeted_last_step["rollback_preserved"]
    ):
        raise AssertionError(
            "targeted helical/twisted case did not complete or roll back "
            "through a recognized nonlinear failure"
        )
    if not (
        targeted_residual_merit_acceptances or targeted_residual_merit_rejections
    ):
        raise AssertionError(
            "targeted helical/twisted case did not exercise a "
            "roundoff-residual-merit decision"
        )
    if smoke and targeted_candidate_reference_evaluations == 0:
        raise AssertionError(
            "targeted roundoff-residual-merit case did not record a "
            "Decimal candidate reference"
        )
    targeted_decimal_ratios = [
        float(step[field])
        for step in targeted_backtracked_case["step_records"]
        for field in (
            "maximum_current_decimal_error_over_estimate",
            "maximum_candidate_decimal_error_over_estimate",
            "maximum_fsum_decimal_error_over_estimate",
            "maximum_candidate_fsum_decimal_error_over_estimate",
        )
        if step[field] is not None
    ]
    targeted_decimal_estimate_coverage = all(
        ratio <= 1.0 + 1e-12 for ratio in targeted_decimal_ratios
    )
    if smoke and not targeted_decimal_estimate_coverage:
        raise AssertionError(
            "targeted Decimal objective error exceeded the revised "
            "roundoff estimate"
        )

    return {
        "case_count": len(records),
        "scope": "single targeted residual-merit fallback case" if smoke else "six-case matrix",
        "executed": True,
        "dt": dt,
        "iteration_budget_per_step": options.max_iterations,
        "backtracked_fallback_event_count": len(backtracked_fallback_step_lengths),
        "backtracked_fallback_step_lengths": backtracked_fallback_step_lengths,
        "targeted_backtracked_case_completed": targeted_backtracked_case_completed,
        "targeted_backtracked_case_status": targeted_last_step["status"],
        "targeted_backtracked_acceptance_step_lengths": targeted_backtracked_acceptances,
        "targeted_backtracked_rejection_step_lengths": targeted_backtracked_rejections,
        "targeted_roundoff_residual_merit_decision_count": (
            len(targeted_residual_merit_acceptances)
            + len(targeted_residual_merit_rejections)
        ),
        "targeted_roundoff_residual_merit_acceptance_count": len(
            targeted_residual_merit_acceptances
        ),
        "targeted_roundoff_residual_merit_rejection_count": sum(
            step["roundoff_residual_merit_rejections"]
            for step in targeted_residual_merit_rejections
        ),
        "targeted_roundoff_residual_merit_acceptance_step_lengths": [
            float(step_length)
            for step in targeted_residual_merit_acceptances
            for step_length in step["roundoff_fallback_step_lengths"]
        ],
        "targeted_decimal_candidate_reference_evaluations": (
            targeted_candidate_reference_evaluations
        ),
        "targeted_decimal_estimate_coverage": targeted_decimal_estimate_coverage,
        "targeted_maximum_decimal_error_over_estimate": (
            max(targeted_decimal_ratios) if targeted_decimal_ratios else None
        ),
        "matrix_type": "targeted multi-step screening set; not a full factorial design",
        "fallback_definition": (
            "accepted residual-merit fallback is counted only when the objective "
            "difference is within the combined objective roundoff estimate and "
            "the candidate residual satisfies the residual-merit bound"
        ),
        "error_estimator_interpretation": (
            "operation-count estimate is empirical and is not a formal bound for "
            "all floating-point operations or library implementations"
        ),
        "cases": records,
    }

def _cases(dt: float, smoke: bool):
    cases = []
    rod, mass, state = _build_case(
        3,
        axial_scale=1.0,
        transverse_shear_scale=1.0,
        bending_scale=1.0,
        twist_scale=1.0,
        mass_gradient=0.0,
    )
    cases.append(("straight_uniform_3", rod, mass, state))

    if smoke:
        rod, mass, state = _coupled_case(5, dt, 1741)
        cases.append(("helix_twisted_coupled_density_5", rod, mass, state))
        return cases

    rod, mass, state = _build_case(
        5,
        axial_scale=1.5,
        transverse_shear_scale=0.65,
        bending_scale=1.8,
        twist_scale=0.75,
        mass_gradient=0.35,
    )
    cases.append(("straight_anisotropic_density_gradient_5", rod, mass, state))

    rod, mass, state = _coupled_case(5, dt, 1741)
    cases.append(("helix_twisted_off_diagonal_density_gradient_5", rod, mass, state))
    return cases


def run_study(
    dt: float = 1.0 / 240.0,
    smoke: bool = False,
    repeats: int = 5,
) -> dict[str, Any]:
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    options = ImplicitEulerOptions(
        max_iterations=35,
        relative_tolerance=2e-9,
        absolute_tolerance=1e-14,
        mass_damping=0.03,
        stiffness_damping=0.001,
        fixed_nodes=(0,),
    )
    records: list[dict[str, Any]] = []
    for name, rod, mass, state in _cases(dt, smoke):
        def run_gauss_newton() -> RodStepResult:
            return implicit_euler_step(
                rod, state, mass, dt, gravity=GRAVITY, options=options
            )

        def run_exact_newton() -> RodStepResult:
            return implicit_euler_exact_newton_reference_step(
                rod, state, mass, dt, gravity=GRAVITY, options=options
            )

        def run_trust_region() -> RodStepResult:
            return implicit_euler_exact_trust_region_reference_step(
                rod, state, mass, dt, gravity=GRAVITY, options=options
            )

        warmup_gauss_newton = run_gauss_newton()
        warmup_exact_newton = run_exact_newton()
        warmup_trust_region = run_trust_region()
        samples: dict[str, list[float]] = {
            "gauss_newton": [], "exact_newton": [], "exact_hessian_trust_region": []
        }
        results: dict[str, list[RodStepResult]] = {
            "gauss_newton": [], "exact_newton": [], "exact_hessian_trust_region": []
        }
        runners = (
            ("gauss_newton", run_gauss_newton),
            ("exact_newton", run_exact_newton),
            ("exact_hessian_trust_region", run_trust_region),
        )
        for repeat in range(repeats):
            ordered = runners if repeat % 2 == 0 else tuple(reversed(runners))
            for method, run in ordered:
                start = time.perf_counter()
                result = run()
                elapsed = time.perf_counter() - start
                samples[method].append(elapsed)
                results[method].append(result)

        gauss_newton = results["gauss_newton"][-1]
        exact_newton = results["exact_newton"][-1]
        trust_region = results["exact_hessian_trust_region"][-1]
        rest_length = float(np.sum(rod.rest_lengths))
        comparison = None
        if gauss_newton.success and exact_newton.success:
            comparison = _state_difference(
                gauss_newton.state, exact_newton.state, rest_length
            )
        trust_region_comparison = None
        if trust_region.success and gauss_newton.success:
            trust_region_comparison = _state_difference(
                gauss_newton.state, trust_region.state, rest_length
            )
        exact_vs_trust_region = None
        if trust_region.success and exact_newton.success:
            exact_vs_trust_region = _state_difference(
                exact_newton.state, trust_region.state, rest_length
            )
        records.append({
            "case": name,
            "nodes": len(rod.rest_positions),
            "dt": dt,
            "warmup": {
                "gauss_newton_success": warmup_gauss_newton.success,
                "exact_newton_success": warmup_exact_newton.success,
                "exact_hessian_trust_region_success": warmup_trust_region.success,
            },
            "gauss_newton": _diagnostics(
                gauss_newton, samples["gauss_newton"]
            ),
            "exact_newton": _diagnostics(
                exact_newton, samples["exact_newton"]
            ),
            "exact_hessian_trust_region": _trust_region_diagnostics(
                trust_region, samples["exact_hessian_trust_region"]
            ),
            "exact_vs_gauss_newton_final_state_difference": comparison,
            "trust_region_vs_gauss_newton_final_state_difference": trust_region_comparison,
            "trust_region_vs_exact_newton_final_state_difference": exact_vs_trust_region,
        })
    if smoke:
        skipped = {
            "executed": False,
            "reason": (
                "extended stress matrices are excluded from the bounded smoke run; "
                "the indefinite-curvature probe has focused unit-test coverage"
            ),
        }
        curvature_probe = dict(skipped)
        globalization_parameter_matrix = dict(skipped)
        residual_merit_fallback_parameter_matrix = (
            _residual_merit_fallback_parameter_matrix(smoke=True)
        )
    else:
        curvature_probe = _indefinite_curvature_probe()
        globalization_parameter_matrix = _globalization_parameter_matrix()
        residual_merit_fallback_parameter_matrix = (
            _residual_merit_fallback_parameter_matrix()
        )
    return {
        "study": "primary_force_form_implicit_euler_gauss_newton_exact_newton_and_exact_hessian_trust_region",
        "curvature_probe": curvature_probe,
        "globalization_parameter_matrix": globalization_parameter_matrix,
        "residual_merit_fallback_parameter_matrix": (
            residual_merit_fallback_parameter_matrix
        ),
        "methodology": {
            "same_discrete_rod": True,
            "same_initial_state": True,
            "same_external_load": True,
            "same_rayleigh_damping": True,
            "same_nonlinear_residual": True,
            "same_stopping_tolerances": True,
            "gauss_newton_globalization": "objective Armijo with roundoff-limited residual-merit fallback",
            "exact_newton_globalization": "squared nonlinear-residual merit Armijo backtracking",
            "exact_hessian_trust_region_globalization": "exact objective quadratic model with actual/predicted reduction",
            "exact_hessian_trust_region_subproblem": "dense symmetric eigendecomposition; indefinite hard case supported",
            "globalization_parameter_matrix": (
                "six targeted cases spanning curved/helical-twisted rest geometries, "
                "deformation amplitudes, stiffness-to-mass scales, and time steps"
            ),
            "residual_merit_fallback_parameter_matrix": (
                "six multi-step cases spanning rest geometry, initial velocity, "
                "density gradient, stiffness/mass scale, and final time"
            ),
            "gauss_newton_linear_solver": "block-tridiagonal SPD LDLT",
            "exact_newton_linear_solver": "dense general direct solve; no SPD assumption or regularization",
            "warmup_runs_per_method": 1,
            "timed_repeats_per_method": repeats,
            "extended_stress_studies_executed": not smoke,
            "targeted_fallback_smoke_executed": smoke,
            "timing_summary": "median of repeated single-step wall times; method order alternates between forward and reverse across repeats",
            "physical_error_interpretation":
                "final-state difference is solver discrepancy, not error against an exact physical solution",
        },
        "dt": dt,
        "case_count": len(records),
        "failure_count": sum(
            int(not item["gauss_newton"]["success"])
            + int(not item["exact_newton"]["success"])
            + int(not item["exact_hessian_trust_region"]["success"])
            + int(not item["warmup"]["gauss_newton_success"])
            + int(not item["warmup"]["exact_newton_success"])
            + int(not item["warmup"]["exact_hessian_trust_region_success"])
            for item in records
        ),
        "cases": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare primary implicit-Euler Gauss-Newton, exact-Newton, and exact-Hessian trust-region references."
    )
    parser.add_argument("--dt", type=float, default=1.0 / 240.0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build/cosserat-implicit-exact-hessian-study.json"),
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--require-success", action="store_true")
    args = parser.parse_args()

    result = run_study(args.dt, args.smoke, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "case_count": result["case_count"],
        "failure_count": result["failure_count"],
        "curvature_probe": result["curvature_probe"],
        "cases": [
            {
                "case": entry["case"],
                "gn_status": entry["gauss_newton"]["status"],
                "exact_status": entry["exact_newton"]["status"],
                "gn_iterations": entry["gauss_newton"]["iterations"],
                "exact_iterations": entry["exact_newton"]["iterations"],
                "gn_seconds_median": entry["gauss_newton"]["wall_seconds_median"],
                "exact_seconds_median": entry["exact_newton"]["wall_seconds_median"],
                "trust_region_status": entry["exact_hessian_trust_region"]["status"],
                "trust_region_iterations": entry["exact_hessian_trust_region"]["iterations"],
                "trust_region_seconds_median": entry["exact_hessian_trust_region"]["wall_seconds_median"],
                "trust_region_rejected_steps": entry["exact_hessian_trust_region"]["rejected_steps"],
                "trust_region_min_eigenvalue": entry["exact_hessian_trust_region"]["minimum_exact_hessian_eigenvalue"],
                "exact_min_eigenvalue": entry["exact_newton"]["minimum_exact_hessian_eigenvalue"],
                "state_difference": entry["exact_vs_gauss_newton_final_state_difference"],
                "trust_region_state_difference": entry["trust_region_vs_gauss_newton_final_state_difference"],
            }
            for entry in result["cases"]
        ],
    }, indent=2, allow_nan=False))
    if args.require_success and result["failure_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
