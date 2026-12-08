from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    RodDynamicState,
)
from experiments.strand_dynamics.cosserat_exact_hessian import assemble_exact_hessian
from experiments.strand_dynamics.cosserat_analytic import assemble_gauss_newton_hessian
from experiments.strand_dynamics.cosserat_momentum import (
    momentum_snapshot,
    relative_momentum_drift,
)
from experiments.strand_dynamics.cosserat_rod import so3_log
from experiments.strand_dynamics.cosserat_rod_momentum import (
    implicit_euler_spatial_momentum_step,
    _kinetic_energy,
)
from experiments.strand_dynamics.run_cosserat_momentum import (
    GEOMETRIES,
    build_free_case,
)


ABLATIONS = {
    "configuration_dependent_exact": {
        "inertia_mode": "configuration_dependent",
        "elastic_hessian_mode": "exact",
        "mass_damping": 0.0,
        "stiffness_damping": 0.0,
    },
    "frozen_inertia_exact": {
        "inertia_mode": "frozen",
        "elastic_hessian_mode": "exact",
        "mass_damping": 0.0,
        "stiffness_damping": 0.0,
    },
    "configuration_dependent_gauss_newton": {
        "inertia_mode": "configuration_dependent",
        "elastic_hessian_mode": "gauss_newton",
        "mass_damping": 0.0,
        "stiffness_damping": 0.0,
    },
    "configuration_dependent_exact_rayleigh": {
        "inertia_mode": "configuration_dependent",
        "elastic_hessian_mode": "exact",
        "mass_damping": 0.5,
        "stiffness_damping": 0.0002,
    },
}


def _mechanical_energy(rod, state: RodDynamicState, mass) -> tuple[float, float, float]:
    elastic = float(rod.elastic_energy(state.positions, state.rotations)["total"])
    kinetic = _kinetic_energy(state, mass)
    return elastic + kinetic, elastic, kinetic


def _state_error(candidate: RodDynamicState, reference: RodDynamicState, length: float) -> dict[str, float]:
    position_delta = candidate.positions - reference.positions
    position_norms = np.linalg.norm(position_delta, axis=1)
    orientation = np.array([
        np.linalg.norm(so3_log(reference.rotations[i].T @ candidate.rotations[i]))
        for i in range(len(position_delta))
    ])
    linear_delta = candidate.linear_velocities - reference.linear_velocities
    angular_delta = candidate.angular_velocities - reference.angular_velocities
    linear_scale = max(
        float(np.sqrt(np.mean(np.sum(reference.linear_velocities**2, axis=1)))),
        np.finfo(np.float64).tiny,
    )
    angular_scale = max(
        float(np.sqrt(np.mean(np.sum(reference.angular_velocities**2, axis=1)))),
        np.finfo(np.float64).tiny,
    )
    return {
        "position_rms_relative_to_length": float(np.sqrt(np.mean(position_norms**2)) / length),
        "position_max_relative_to_length": float(np.max(position_norms) / length),
        "orientation_rms_radians": float(np.sqrt(np.mean(orientation**2))),
        "orientation_max_radians": float(np.max(orientation)),
        "linear_velocity_rms_relative": float(
            np.sqrt(np.mean(np.sum(linear_delta**2, axis=1))) / linear_scale
        ),
        "angular_velocity_rms_relative": float(
            np.sqrt(np.mean(np.sum(angular_delta**2, axis=1))) / angular_scale
        ),
    }


def run_case(
    node_count: int,
    geometry: str,
    dt: float,
    final_time: float,
    ablation: str,
) -> dict[str, object]:
    if ablation not in ABLATIONS:
        raise ValueError(f"unknown ablation: {ablation}")
    if not np.isfinite(dt) or dt <= 0.0 or not np.isfinite(final_time) or final_time <= 0.0:
        raise ValueError("dt and final_time must be finite and positive")
    steps = int(round(final_time / dt))
    if steps < 1 or not np.isclose(steps * dt, final_time, rtol=1e-10, atol=1e-13):
        raise ValueError("final_time must be an integer multiple of dt")

    rod, mass, initial_state = build_free_case(node_count, geometry)
    state = initial_state.copy()
    material_coordinate = np.linspace(0.0, 1.0, node_count)
    excitation_shape = np.sin(np.pi * material_coordinate)
    transverse_velocity_amplitude = 0.04
    angular_velocity_amplitude = 0.6
    state.linear_velocities[:] += (
        transverse_velocity_amplitude
        * excitation_shape[:, None]
        * np.array((1.0, 0.0, 0.0))[None, :]
    )
    state.angular_velocities[:] += (
        angular_velocity_amplitude
        * excitation_shape[:, None]
        * np.array((0.0, 1.0, 0.0))[None, :]
    )
    origin = np.einsum("n,ni->i", mass.masses, state.positions) / np.sum(mass.masses)
    initial_momentum = momentum_snapshot(state, mass, origin=origin)
    initial_energy, initial_elastic, initial_kinetic = _mechanical_energy(rod, state, mass)
    parameters = ABLATIONS[ablation]
    max_abs_residual = 0.0
    max_relative_residual = 0.0
    max_iterations = 0
    total_line_search_trials = 0
    failure_count = 0
    iteration_history = []
    residual_history = []
    energy_history = []
    predicted_angular_change = np.zeros(3, dtype=np.float64)
    maximum_angular_balance_error = 0.0

    for _ in range(steps):
        previous_state = state
        previous_momentum = (
            momentum_snapshot(previous_state, mass, origin=origin)
            if ablation == "configuration_dependent_exact" else None
        )
        result = implicit_euler_spatial_momentum_step(
            rod,
            state,
            mass,
            dt,
            max_iterations=30,
            relative_tolerance=2e-9,
            absolute_tolerance=1e-13,
            **parameters,
        )
        if not result.success:
            failure_count += 1
            break
        state = result.state
        if previous_momentum is not None:
            current_momentum = momentum_snapshot(state, mass, origin=origin)
            step_orbital_increment = np.cross(
                state.positions - previous_state.positions,
                mass.masses[:, None] * previous_state.linear_velocities,
            )
            predicted_step_change = np.sum(step_orbital_increment, axis=0)
            actual_step_change = current_momentum.angular - previous_momentum.angular
            predicted_angular_change += predicted_step_change
            maximum_angular_balance_error = max(
                maximum_angular_balance_error,
                float(np.linalg.norm(actual_step_change - predicted_step_change)),
            )
        diagnostics = result.diagnostics
        max_abs_residual = max(max_abs_residual, diagnostics.final_residual)
        max_relative_residual = max(max_relative_residual, diagnostics.final_relative_residual)
        max_iterations = max(max_iterations, diagnostics.iterations)
        total_line_search_trials += diagnostics.line_search_trials
        iteration_history.append(diagnostics.iterations)
        residual_history.append(diagnostics.final_residual)
        energy_history.append(
            diagnostics.kinetic_energy_after + diagnostics.elastic_energy_after
        )

    final_energy, final_elastic, final_kinetic = _mechanical_energy(rod, state, mass)
    final_momentum = momentum_snapshot(state, mass, origin=origin)
    linear_drift, angular_drift = relative_momentum_drift(initial_momentum, final_momentum)
    energy_scale = max(abs(initial_energy), np.finfo(np.float64).tiny)
    return {
        "nodes": node_count,
        "geometry": geometry,
        "rod_rest_length": float(np.sum(rod.rest_lengths)),
        "dt": dt,
        "steps_requested": steps,
        "steps_completed": len(iteration_history),
        "ablation": ablation,
        "parameters": parameters,
        "initial_velocity_excitation": {
            "shape": "sin(pi * material_coordinate)",
            "transverse_linear_velocity_amplitude_m_per_s": transverse_velocity_amplitude,
            "angular_velocity_amplitude_rad_per_s": angular_velocity_amplitude,
            "linear_direction_world": [1.0, 0.0, 0.0],
            "angular_direction_world": [0.0, 1.0, 0.0],
            "purpose": "excite non-rigid bending and rotational response in addition to the base rigid-body velocity field",
        },
        "failure_count": failure_count,
        "maximum_newton_iterations": max_iterations,
        "total_line_search_trials": total_line_search_trials,
        "maximum_absolute_residual": max_abs_residual,
        "maximum_relative_residual": max_relative_residual,
        "iteration_history": iteration_history,
        "residual_history": residual_history,
        "initial_mechanical_energy": initial_energy,
        "final_mechanical_energy": final_energy,
        "relative_mechanical_energy_change": (final_energy - initial_energy) / energy_scale,
        "initial_elastic_energy": initial_elastic,
        "final_elastic_energy": final_elastic,
        "initial_kinetic_energy": initial_kinetic,
        "final_kinetic_energy": final_kinetic,
        "relative_linear_momentum_drift": linear_drift,
        "relative_angular_momentum_drift": angular_drift,
        "predicted_angular_momentum_change_from_backward_euler_orbital_update": (
            predicted_angular_change.tolist()
            if ablation == "configuration_dependent_exact" else None
        ),
        "maximum_step_angular_momentum_balance_error": (
            maximum_angular_balance_error
            if ablation == "configuration_dependent_exact" else None
        ),
        "actual_angular_momentum_change": (
            (final_momentum.angular - initial_momentum.angular).tolist()
        ),
        "initial_linear_momentum": initial_momentum.linear.tolist(),
        "final_linear_momentum": final_momentum.linear.tolist(),
        "initial_angular_momentum": initial_momentum.angular.tolist(),
        "final_angular_momentum": final_momentum.angular.tolist(),
        "final_state": state,
    }


def run_study(
    node_counts: tuple[int, ...] = (3, 4, 5),
    geometries: tuple[str, ...] = ("curved", "twisted"),
    dts: tuple[float, ...] = (0.0005, 0.00025),
    final_time: float = 0.001,
) -> dict[str, object]:
    ordered_nodes = tuple(sorted(set(int(n) for n in node_counts)))
    if len(ordered_nodes) < 3 or ordered_nodes[0] < 3:
        raise ValueError("node_counts must contain at least three distinct values >= 3")
    ordered_dts = tuple(sorted(set(float(value) for value in dts), reverse=True))
    if len(ordered_dts) < 2:
        raise ValueError("at least two distinct time steps are required")
    if not set(geometries).issubset(GEOMETRIES) or not geometries:
        raise ValueError("geometries must be a non-empty subset of supported geometries")

    cases = []
    for node_count in ordered_nodes:
        for geometry in geometries:
            for dt in ordered_dts:
                for ablation in ABLATIONS:
                    cases.append(run_case(node_count, geometry, dt, final_time, ablation))

    by_key = {
        (row["nodes"], row["geometry"], row["dt"], row["ablation"]): row
        for row in cases
    }
    comparisons = []
    for node_count in ordered_nodes:
        for geometry in geometries:
            for dt in ordered_dts:
                reference = by_key[(node_count, geometry, dt, "configuration_dependent_exact")]
                for ablation in ABLATIONS:
                    if ablation == "configuration_dependent_exact":
                        continue
                    candidate = by_key[(node_count, geometry, dt, ablation)]
                    if candidate["failure_count"] or reference["failure_count"]:
                        errors = {"comparison_unavailable_due_to_failed_step": True}
                    else:
                        errors = _state_error(
                            candidate["final_state"],
                            reference["final_state"],
                            float(reference["rod_rest_length"]),
                        )
                    comparisons.append({
                        "nodes": node_count,
                        "geometry": geometry,
                        "dt": dt,
                        "candidate_ablation": ablation,
                        "reference_ablation": "configuration_dependent_exact",
                        "same_residual": ablation == "configuration_dependent_gauss_newton",
                        **errors,
                    })

    # Final-state objects are replaced by JSON-safe arrays at the report boundary.
    serializable_cases = []
    for row in cases:
        serializable = dict(row)
        state = serializable.pop("final_state")
        serializable["final_state"] = {
            "positions": state.positions.tolist(),
            "rotations": state.rotations.tolist(),
            "linear_velocities": state.linear_velocities.tolist(),
            "angular_velocities": state.angular_velocities.tolist(),
            "time": state.time,
        }
        serializable_cases.append(serializable)

    return {
        "model": "coupled_nodal_backward_euler_spatial_momentum",
        "reference": "configuration-dependent inertia + exact elastic Hessian",
        "scope": (
            "small-system ablation and balance diagnostic; free rods, no external loads, "
            "no fixed nodes, no contact, dense exact-Newton reference"
        ),
        "interpretation": {
            "frozen_inertia": "changes the residual and is a model approximation",
            "gauss_newton": (
                "changes the Jacobian only, not the residual; converged roots should agree "
                "within nonlinear tolerances, while iterations and failures may differ"
            ),
            "rayleigh": "uses the same frozen initial Gauss-Newton stiffness operator as the existing reference model",
            "energy": "backward Euler is dissipative; energy change is reported, not required to vanish",
            "momentum": "finite-step drift is measured; this method is not claimed to conserve angular momentum exactly",
        },
        "parameters": {
            "node_counts": list(ordered_nodes),
            "geometries": list(geometries),
            "dts": list(ordered_dts),
            "final_time": final_time,
            "ablation_names": list(ABLATIONS),
        },
        "cases": serializable_cases,
        "comparisons_to_configuration_dependent_exact": comparisons,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure full spatial-momentum rod ablation envelopes.")
    parser.add_argument("--nodes", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--geometries", nargs="+", default=["curved", "twisted"])
    parser.add_argument("--dts", type=float, nargs="+", default=[0.0005, 0.00025])
    parser.add_argument("--final-time", type=float, default=0.001)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = run_study(tuple(args.nodes), tuple(args.geometries), tuple(args.dts), args.final_time)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "case_count": len(payload["cases"]),
        "failure_count": sum(row["failure_count"] for row in payload["cases"]),
        "maximum_iterations": max(row["maximum_newton_iterations"] for row in payload["cases"]),
        "maximum_residual": max(row["maximum_absolute_residual"] for row in payload["cases"]),
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
