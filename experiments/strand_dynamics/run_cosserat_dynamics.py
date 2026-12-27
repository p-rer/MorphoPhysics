from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    RodMassProperties,
    circular_section_properties,
    implicit_euler_step,
    implicit_euler_batch,
    lumped_mass_properties_variable_density,
)
from experiments.strand_dynamics.cosserat_rod import (
    DiscreteCosseratRod,
    so3_exp,
    so3_log,
)


def _build_case(
    node_count: int,
    x_offset: float = 0.0,
    *,
    axial_scale: float = 1.0,
    transverse_shear_scale: float = 1.0,
    bending_scale: float = 1.0,
    twist_scale: float = 1.0,
    mass_gradient: float = 0.0,
    initial_velocity_scale: float = 1.0,
    rest_curvature: float = 0.0,
    rest_twist_rate: float = 0.0,
) -> tuple[DiscreteCosseratRod, RodMassProperties, RodDynamicState]:
    scales = (axial_scale, transverse_shear_scale, bending_scale, twist_scale)
    if any(not np.isfinite(value) or value <= 0.0 for value in scales):
        raise ValueError("all constitutive scale factors must be finite and positive")
    if not np.isfinite(mass_gradient) or abs(mass_gradient) >= 1.0:
        raise ValueError("mass_gradient must be finite with absolute value below one")
    if not np.isfinite(initial_velocity_scale) or initial_velocity_scale < 0.0:
        raise ValueError("initial_velocity_scale must be finite and non-negative")
    if not np.isfinite(rest_curvature) or not np.isfinite(rest_twist_rate):
        raise ValueError("rest curvature and twist rate must be finite")
    length = 0.8
    if abs(rest_curvature) * length >= np.pi:
        raise ValueError("absolute rest curvature times rod length must be below pi")
    radius = 0.004
    density = 1200.0
    young_modulus = 2.0e6
    poisson_ratio = 0.35
    shear_modulus = young_modulus / (2.0 * (1.0 + poisson_ratio))
    shear_correction = 6.0 / 7.0
    area, moments = circular_section_properties(radius)
    parameter = np.linspace(0.0, 1.0, node_count)
    arc_length = length * parameter
    positions = np.zeros((node_count, 3), dtype=np.float64)
    positions[:, 0] = x_offset
    if abs(rest_curvature) < 1e-12:
        positions[:, 2] = arc_length
    else:
        positions[:, 0] += (1.0 - np.cos(rest_curvature * arc_length)) / rest_curvature
        positions[:, 2] = np.sin(rest_curvature * arc_length) / rest_curvature
    edge_length = length / (node_count - 1)
    frame_parameter = arc_length + 0.5 * edge_length
    rotations = np.stack([
        so3_exp(np.array((0.0, rest_curvature * distance, 0.0)))
        @ so3_exp(np.array((0.0, 0.0, rest_twist_rate * distance)))
        for distance in frame_parameter
    ])
    shear = np.diag((
        transverse_shear_scale * shear_correction * shear_modulus * area,
        transverse_shear_scale * shear_correction * shear_modulus * area,
        axial_scale * young_modulus * area,
    ))
    curvature = np.diag((
        bending_scale * young_modulus * moments[0],
        bending_scale * young_modulus * moments[1],
        twist_scale * shear_modulus * sum(moments),
    ))
    rod = DiscreteCosseratRod(
        positions,
        rotations,
        shear_stiffness=shear,
        curvature_stiffness=curvature,
    )
    nodal_parameter = np.linspace(-1.0, 1.0, node_count)
    density_nodes = density * (1.0 + mass_gradient * nodal_parameter)
    mass = lumped_mass_properties_variable_density(
        rod,
        nodal_density=density_nodes,
        cross_section_area=area,
        second_moments=moments,
    )
    linear_velocity = np.zeros_like(positions)
    linear_velocity[:, 0] = 0.08 * initial_velocity_scale * np.sin(np.pi * parameter)
    state = RodDynamicState(
        positions.copy(),
        rotations.copy(),
        linear_velocity,
        np.zeros_like(positions),
        0.0,
    )
    return rod, mass, state


def run_case(
    node_count: int,
    dt: float,
    final_time: float,
    *,
    axial_scale: float = 1.0,
    transverse_shear_scale: float = 1.0,
    bending_scale: float = 1.0,
    twist_scale: float = 1.0,
    mass_gradient: float = 0.0,
    initial_velocity_scale: float = 1.0,
    rest_curvature: float = 0.0,
    rest_twist_rate: float = 0.0,
) -> tuple[dict[str, object], RodDynamicState]:
    if node_count < 3:
        raise ValueError("node_count must be at least three")
    if not np.isfinite(dt) or dt <= 0.0 or not np.isfinite(final_time) or final_time <= 0.0:
        raise ValueError("dt and final_time must be finite and positive")
    steps = int(round(final_time / dt))
    if steps < 1 or not np.isclose(steps * dt, final_time, rtol=1e-8, atol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")

    rod, mass, state = _build_case(
        node_count,
        axial_scale=axial_scale,
        transverse_shear_scale=transverse_shear_scale,
        bending_scale=bending_scale,
        twist_scale=twist_scale,
        mass_gradient=mass_gradient,
        initial_velocity_scale=initial_velocity_scale,
        rest_curvature=rest_curvature,
        rest_twist_rate=rest_twist_rate,
    )
    initial_state = state.copy()
    options = ImplicitEulerOptions(
        max_iterations=35,
        relative_tolerance=2e-9,
        absolute_tolerance=1e-14,
        mass_damping=0.03,
        stiffness_damping=0.001,
        fixed_nodes=(0,),
    )
    maximum_residual = 0.0
    maximum_absolute_residual = 0.0
    maximum_linear_residual = 0.0
    maximum_iterations = 0
    line_search_trials = 0
    roundoff_residual_fallback_count = 0
    roundoff_residual_fallback_events: list[dict[str, object]] = []
    damping_dissipation = 0.0
    external_work = 0.0
    mechanical_energy_change = 0.0
    failure_diagnostics: dict[str, object] | None = None
    steps_completed = 0
    start = time.perf_counter()
    for step_index in range(steps):
        result = implicit_euler_step(
            rod,
            state,
            mass,
            dt,
            gravity=np.array((0.0, -9.81, 0.0)),
            options=options,
        )
        diagnostics = result.diagnostics
        maximum_residual = max(maximum_residual, diagnostics.final_relative_residual)
        maximum_absolute_residual = max(maximum_absolute_residual, diagnostics.final_residual)
        maximum_linear_residual = max(
            maximum_linear_residual, diagnostics.maximum_linear_relative_residual
        )
        maximum_iterations = max(maximum_iterations, diagnostics.iterations)
        line_search_trials += diagnostics.line_search_trials
        for entry in diagnostics.iteration_history:
            if entry.get("roundoff_fallback_used", False):
                roundoff_residual_fallback_count += 1
                roundoff_residual_fallback_events.append({
                    "step": step_index + 1,
                    "iteration": entry["iteration"],
                    "acceptance_mode": entry["acceptance_mode"],
                    "step_length": entry["step_length"],
                    "residual_before": entry["residual_norm"],
                    "residual_after": entry["candidate_residual_norm"],
                    "residual_merit_bound": entry["residual_merit_bound"],
                    "residual_reduction_ratio": (
                        (entry["residual_norm"] - entry["candidate_residual_norm"])
                        / entry["residual_norm"]
                        if entry["residual_norm"] > 0.0 else None
                    ),
                    "full_step_residual_reduction_ratio": entry[
                        "full_step_residual_reduction_ratio"
                    ],
                    "objective_before": entry["objective_before"],
                    "objective_after": entry["candidate_objective"],
                    "actual_reduction": entry["actual_reduction"],
                    "objective_roundoff_estimate": entry["objective_roundoff_estimate"],
                    "objective_difference_error_bound": entry["candidate_objective_error_bound"],
                    "predicted_reduction_over_ulp": entry["predicted_reduction_over_ulp"],
                    "predicted_reduction_over_objective_roundoff_estimate":
                        entry["predicted_reduction_over_objective_roundoff_estimate"],
                    "gauss_newton_condition_number": entry["gauss_newton_condition_number"],
                })
        if not result.success:
            failure_diagnostics = {
                "step": step_index + 1,
                "status": diagnostics.status,
                "iterations": diagnostics.iterations,
                "initial_residual": diagnostics.initial_residual,
                "final_residual": diagnostics.final_residual,
                "final_relative_residual": diagnostics.final_relative_residual,
                "maximum_linear_relative_residual": diagnostics.maximum_linear_relative_residual,
                "line_search_trials": diagnostics.line_search_trials,
                "iteration_history": diagnostics.iteration_history,
            }
            break
        state = result.state
        steps_completed += 1
        damping_dissipation += diagnostics.damping_dissipation_estimate
        external_work += diagnostics.external_work_estimate
        mechanical_energy_change += diagnostics.mechanical_energy_change
    elapsed = time.perf_counter() - start
    failure_count = int(failure_diagnostics is not None)

    return {
        "nodes": node_count,
        "dt": dt,
        "rotation_coordinate_length_scale": float(np.sum(rod.rest_lengths)),
        "steps": steps,
        "steps_completed": steps_completed,
        "simulated_time": state.time - initial_state.time,
        "wall_seconds": elapsed,
        "milliseconds_per_step": 1000.0 * elapsed / max(steps_completed, 1),
        "failure_count": failure_count,
        "failure_diagnostics": failure_diagnostics,
        "maximum_absolute_nonlinear_residual": maximum_absolute_residual,
        "maximum_relative_nonlinear_residual": maximum_residual,
        "maximum_relative_linear_residual": maximum_linear_residual,
        "maximum_newton_iterations": maximum_iterations,
        "line_search_trials": line_search_trials,
        "roundoff_residual_fallback_count": roundoff_residual_fallback_count,
        "roundoff_residual_fallback_events": roundoff_residual_fallback_events,
        "damping_dissipation_estimate": damping_dissipation,
        "external_work_estimate": external_work,
        "mechanical_energy_change_sum": mechanical_energy_change,
        "initial_elastic_energy": rod.elastic_energy(
            initial_state.positions, initial_state.rotations
        )["total"],
        "final_elastic_energy": rod.elastic_energy(
            state.positions, state.rotations
        )["total"],
        "tip_x": float(state.positions[-1, 0]),
        "tip_y": float(state.positions[-1, 1]),
        "tip_z": float(state.positions[-1, 2]),
        "tip_speed": float(np.linalg.norm(state.linear_velocities[-1])),
    }, state


def run_batch_case(
    strand_count: int,
    node_count: int,
    dt: float,
    final_time: float,
) -> dict[str, object]:
    if strand_count < 1:
        raise ValueError("strand_count must be positive")
    steps = int(round(final_time / dt))
    if steps < 1 or not np.isclose(steps * dt, final_time, rtol=1e-8, atol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")

    cases = [
        _build_case(node_count, x_offset=0.025 * strand_index)
        for strand_index in range(strand_count)
    ]
    rods = [case[0] for case in cases]
    masses = [case[1] for case in cases]
    states = [case[2] for case in cases]
    options = ImplicitEulerOptions(
        max_iterations=35,
        relative_tolerance=2e-9,
        absolute_tolerance=1e-14,
        mass_damping=0.03,
        stiffness_damping=0.001,
        fixed_nodes=(0,),
    )

    maximum_nonlinear_residual = 0.0
    maximum_linear_residual = 0.0
    maximum_iterations = 0
    total_line_search_trials = 0
    total_damping_dissipation = 0.0
    completed_steps = [0] * strand_count
    failure_diagnostics: dict[int, dict[str, object]] = {}
    start = time.perf_counter()
    for step_index in range(steps):
        active = [index for index in range(strand_count) if index not in failure_diagnostics]
        if not active:
            break
        results = implicit_euler_batch(
            [rods[index] for index in active],
            [states[index] for index in active],
            [masses[index] for index in active],
            dt,
            gravity=np.array((0.0, -9.81, 0.0)),
            options=options,
        )
        if len(results) != len(active):
            raise RuntimeError("batch solver returned an inconsistent result count")
        for index, result in zip(active, results):
            diagnostics = result.diagnostics
            maximum_nonlinear_residual = max(
                maximum_nonlinear_residual, diagnostics.final_relative_residual
            )
            maximum_linear_residual = max(
                maximum_linear_residual,
                diagnostics.maximum_linear_relative_residual,
            )
            maximum_iterations = max(maximum_iterations, diagnostics.iterations)
            total_line_search_trials += diagnostics.line_search_trials
            if not result.success:
                failure_diagnostics[index] = {
                    "step": step_index + 1,
                    "status": diagnostics.status,
                    "iterations": diagnostics.iterations,
                    "initial_residual": diagnostics.initial_residual,
                    "final_residual": diagnostics.final_residual,
                    "final_relative_residual": diagnostics.final_relative_residual,
                    "maximum_linear_relative_residual": diagnostics.maximum_linear_relative_residual,
                    "line_search_trials": diagnostics.line_search_trials,
                    "iteration_history": diagnostics.iteration_history,
                }
                continue
            states[index] = result.state
            completed_steps[index] += 1
            total_damping_dissipation += diagnostics.damping_dissipation_estimate
    elapsed = time.perf_counter() - start
    total_completed_steps = sum(completed_steps)
    return {
        "execution": "sequential_independent_reference",
        "inter_strand_contact": False,
        "strand_count": strand_count,
        "nodes_per_strand": node_count,
        "total_nodes": strand_count * node_count,
        "dt": dt,
        "final_time": final_time,
        "steps": steps,
        "steps_completed_per_strand": completed_steps,
        "simulated_times": [float(state.time) for state in states],
        "wall_seconds": elapsed,
        "milliseconds_per_frame": 1000.0 * elapsed / steps,
        "milliseconds_per_strand_step": 1000.0 * elapsed / max(total_completed_steps, 1),
        "strand_steps_per_second": total_completed_steps / elapsed,
        "failure_count": len(failure_diagnostics),
        "failure_diagnostics": {
            str(index): value for index, value in failure_diagnostics.items()
        },
        "maximum_relative_nonlinear_residual": maximum_nonlinear_residual,
        "maximum_relative_linear_residual": maximum_linear_residual,
        "maximum_newton_iterations": maximum_iterations,
        "total_line_search_trials": total_line_search_trials,
        "total_damping_dissipation_estimate": total_damping_dissipation,
        "tip_positions": [
            [float(value) for value in state.positions[-1]]
            for state in states
        ],
    }


def _resample_state(state: RodDynamicState, target_count: int) -> RodDynamicState:
    source_count = len(state.positions)
    source_parameter = np.linspace(0.0, 1.0, source_count)
    target_parameter = np.linspace(0.0, 1.0, target_count)
    positions = np.column_stack([
        np.interp(target_parameter, source_parameter, state.positions[:, axis])
        for axis in range(3)
    ])
    rotations = np.empty((target_count, 3, 3), dtype=np.float64)
    for target_index, parameter in enumerate(target_parameter):
        scaled = parameter * (source_count - 1)
        left = min(int(np.floor(scaled)), source_count - 2)
        fraction = scaled - left
        if target_index == target_count - 1:
            rotations[target_index] = state.rotations[-1]
        else:
            relative = state.rotations[left].T @ state.rotations[left + 1]
            rotations[target_index] = (
                state.rotations[left] @ so3_exp(fraction * so3_log(relative))
            )
    velocities = np.column_stack([
        np.interp(target_parameter, source_parameter, state.linear_velocities[:, axis])
        for axis in range(3)
    ])
    angular_velocities = np.column_stack([
        np.interp(target_parameter, source_parameter, state.angular_velocities[:, axis])
        for axis in range(3)
    ])
    return RodDynamicState(
        positions, rotations, velocities, angular_velocities, state.time
    )


def _state_error(
    reference: RodDynamicState,
    candidate: RodDynamicState,
) -> dict[str, float]:
    sampled = (
        reference
        if len(reference.positions) == len(candidate.positions)
        else _resample_state(reference, len(candidate.positions))
    )
    position_difference = candidate.positions - sampled.positions
    rotation_angles = np.asarray([
        np.linalg.norm(so3_log(sampled.rotations[i].T @ candidate.rotations[i]))
        for i in range(len(candidate.positions))
    ])
    linear_velocity_difference = candidate.linear_velocities - sampled.linear_velocities
    angular_velocity_difference = candidate.angular_velocities - sampled.angular_velocities
    return {
        "rms_position_error": float(np.sqrt(np.mean(np.sum(position_difference**2, axis=1)))),
        "maximum_position_error": float(np.max(np.linalg.norm(position_difference, axis=1))),
        "rms_orientation_error_rad": float(np.sqrt(np.mean(rotation_angles**2))),
        "maximum_orientation_error_rad": float(np.max(rotation_angles)),
        "rms_linear_velocity_error": float(
            np.sqrt(np.mean(np.sum(linear_velocity_difference**2, axis=1)))
        ),
        "rms_angular_velocity_error": float(
            np.sqrt(np.mean(np.sum(angular_velocity_difference**2, axis=1)))
        ),
    }


def _completed_run(metrics: dict[str, object], final_time: float) -> bool:
    return (
        metrics.get("failure_count") == 0
        and math.isclose(
            float(metrics.get("simulated_time", 0.0)),
            final_time,
            rel_tol=1e-8,
            abs_tol=1e-12,
        )
    )


def run_study(
    node_counts: list[int],
    dts: list[float],
    final_time: float,
) -> dict[str, object]:
    nodes = sorted(set(node_counts))
    time_steps = sorted(set(dts), reverse=True)
    if len(nodes) < 2 or len(time_steps) < 2:
        raise ValueError("the convergence study requires at least two node counts and two time steps")
    runs: dict[tuple[int, float], tuple[dict[str, float | int], RodDynamicState]] = {}
    for node_count in nodes:
        for dt in time_steps:
            runs[(node_count, dt)] = run_case(node_count, dt, final_time)

    reference_dt = time_steps[-1]
    successful_reference_nodes = [
        node_count for node_count in nodes
        if _completed_run(runs[(node_count, reference_dt)][0], final_time)
    ]
    reference_nodes = max(successful_reference_nodes) if successful_reference_nodes else nodes[-1]
    reference_metrics, reference_state = runs[(reference_nodes, reference_dt)]
    reference_complete = _completed_run(reference_metrics, final_time)

    spatial = []
    for node_count in nodes:
        if node_count == reference_nodes:
            continue
        metrics, state = runs[(node_count, reference_dt)]
        candidate_complete = _completed_run(metrics, final_time)
        comparison = {
            "nodes": node_count,
            "reference_nodes": reference_nodes,
            "dt": reference_dt,
            "comparison_available": reference_complete and candidate_complete,
            "candidate_failure": metrics.get("failure_diagnostics"),
        }
        if comparison["comparison_available"]:
            comparison.update(_state_error(reference_state, state))
        spatial.append(comparison)

    temporal = []
    for node_count in nodes:
        fine_metrics, fine_state = runs[(node_count, reference_dt)]
        for dt in time_steps[:-1]:
            coarse_metrics, coarse_state = runs[(node_count, dt)]
            available = (
                _completed_run(fine_metrics, final_time)
                and _completed_run(coarse_metrics, final_time)
            )
            comparison = {
                "nodes": node_count,
                "dt": dt,
                "reference_dt": reference_dt,
                "comparison_available": available,
            }
            if available:
                comparison.update(_state_error(fine_state, coarse_state))
            temporal.append(comparison)

    coarsest_dt = time_steps[0]
    coarsest_nodes = nodes[0]
    coarse_metrics, coarse_state = runs[(coarsest_nodes, coarsest_dt)]
    combined_available = (
        reference_complete and _completed_run(coarse_metrics, final_time)
    )
    combined = {
        "nodes": coarsest_nodes,
        "dt": coarsest_dt,
        "reference_nodes": reference_nodes,
        "reference_dt": reference_dt,
        "comparison_available": combined_available,
    }
    if combined_available:
        combined.update(_state_error(reference_state, coarse_state))

    return {
        "model": "rooted_local_nodal_cosserat_rod",
        "integrator": "implicit_euler",
        "nonlinear_hessian": "gauss_newton",
        "linear_solver": "python_block_tridiagonal_ldlt_reference",
        "fixed_nodes": [0],
        "rotational_residual_scaling": "torque divided by characteristic rest length; scaled residual is P^T r with P=diag(1,1,1,1/L,1/L,1/L)",
        "coordinate_scale_default": "L = total rest length",
        "absolute_nonlinear_residual_tolerance": 1e-14,
        "relative_nonlinear_residual_tolerance": 2e-9,
        "final_time": final_time,
        "runs": [runs[(node_count, dt)][0] for node_count in nodes for dt in time_steps],
        "independent_strand_batch_runs": [
            run_batch_case(strand_count, reference_nodes, reference_dt, final_time)
            for strand_count in (1, 4)
        ],
        "spatial_refinement_errors": spatial,
        "time_refinement_errors": temporal,
        "combined_refinement_error": combined,
        "reference_nodes": reference_nodes,
        "reference_dt": reference_dt,
        "reference_run_completed": reference_complete,
        "reference_is_finest_successful_run_not_exact_solution": True,
    }


def run_parameter_study(
    node_count: int,
    dt: float,
    final_time: float,
) -> dict[str, object]:
    """Vary one physical constitutive group or the lumped mass profile at a time."""
    baseline_metrics, baseline_state = run_case(node_count, dt, final_time)
    cases = (
        ("axial", {"axial_scale": 0.5}),
        ("axial", {"axial_scale": 2.0}),
        ("transverse_shear", {"transverse_shear_scale": 0.5}),
        ("transverse_shear", {"transverse_shear_scale": 2.0}),
        ("bending", {"bending_scale": 0.5}),
        ("bending", {"bending_scale": 2.0}),
        ("twist", {"twist_scale": 0.5}),
        ("twist", {"twist_scale": 2.0}),
        ("mass_distribution", {"mass_gradient": -0.5}),
        ("mass_distribution", {"mass_gradient": 0.5}),
        ("initial_velocity", {"initial_velocity_scale": 0.5}),
        ("initial_velocity", {"initial_velocity_scale": 1.5}),
        ("rest_curvature", {"rest_curvature": 0.5}),
        ("rest_curvature", {"rest_curvature": -0.5}),
        ("rest_twist", {"rest_twist_rate": 0.75}),
        ("rest_twist", {"rest_twist_rate": -0.75}),
        ("curvature_twist", {"rest_curvature": 0.35, "rest_twist_rate": -0.75}),
        ("curvature_twist", {"rest_curvature": -0.35, "rest_twist_rate": 0.75}),
    )
    results = []
    for parameter, values in cases:
        metrics, state = run_case(node_count, dt, final_time, **values)
        comparison_available = (
            _completed_run(baseline_metrics, final_time)
            and _completed_run(metrics, final_time)
        )
        results.append({
            "parameter": parameter,
            "values": values,
            "metrics": metrics,
            "comparison_available": comparison_available,
            "difference_from_baseline": (
                _state_error(baseline_state, state) if comparison_available else None
            ),
        })
    return {
        "baseline": baseline_metrics,
        "mass_distribution": {
            "definition": "continuum line density rho(s)=rho0*(1+gradient*(2*s/L-1)), linearly interpolated per element and row-sum lumped; rotary inertia uses the same density quadrature",
            "total_mass_preserved": True,
        },
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run implicit-Euler local Cosserat rod timestep and resolution convergence study."
    )
    parser.add_argument("--nodes", type=int, nargs="+", default=[9, 17, 33])
    parser.add_argument("--dts", type=float, nargs="+", default=[1.0 / 120.0, 1.0 / 240.0])
    parser.add_argument("--final-time", type=float, default=1.0 / 30.0)
    parser.add_argument("--parameter-study", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("build/cosserat-dynamics.json"))
    args = parser.parse_args()
    if any(node_count < 3 for node_count in args.nodes):
        raise SystemExit("all node counts must be at least three")
    if any(not np.isfinite(dt) or dt <= 0.0 for dt in args.dts):
        raise SystemExit("all time steps must be finite and positive")
    if not np.isfinite(args.final_time) or args.final_time <= 0.0:
        raise SystemExit("final time must be finite and positive")

    payload = run_study(args.nodes, args.dts, args.final_time)
    if args.parameter_study:
        payload["parameter_sensitivity"] = run_parameter_study(
            int(payload["reference_nodes"]), float(payload["reference_dt"]), args.final_time
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
