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
    implicit_euler_step,
)
from experiments.strand_dynamics.cosserat_implicit_exact_hessian import (
    implicit_euler_exact_newton_reference_step,
)
from experiments.strand_dynamics.cosserat_rod import (
    DiscreteCosseratRod,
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
        float(entry["exact_hessian_min_eigenvalue"])
        for entry in history
        if entry.get("exact_hessian_min_eigenvalue") is not None
    ]
    maximum_eigenvalues = [
        float(entry["exact_hessian_max_eigenvalue"])
        for entry in history
        if entry.get("exact_hessian_max_eigenvalue") is not None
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

        warmup_gauss_newton = run_gauss_newton()
        warmup_exact_newton = run_exact_newton()
        gauss_newton_samples: list[float] = []
        exact_newton_samples: list[float] = []
        gauss_newton_results: list[RodStepResult] = []
        exact_newton_results: list[RodStepResult] = []
        for repeat in range(repeats):
            ordered = (
                (("gauss_newton", run_gauss_newton), ("exact_newton", run_exact_newton))
                if repeat % 2 == 0
                else (("exact_newton", run_exact_newton), ("gauss_newton", run_gauss_newton))
            )
            for method, run in ordered:
                start = time.perf_counter()
                result = run()
                elapsed = time.perf_counter() - start
                if method == "gauss_newton":
                    gauss_newton_samples.append(elapsed)
                    gauss_newton_results.append(result)
                else:
                    exact_newton_samples.append(elapsed)
                    exact_newton_results.append(result)

        gauss_newton = gauss_newton_results[-1]
        exact_newton = exact_newton_results[-1]
        rest_length = float(np.sum(rod.rest_lengths))
        comparison = None
        if gauss_newton.success and exact_newton.success:
            comparison = _state_difference(
                gauss_newton.state, exact_newton.state, rest_length
            )
        records.append({
            "case": name,
            "nodes": len(rod.rest_positions),
            "dt": dt,
            "warmup": {
                "gauss_newton_success": warmup_gauss_newton.success,
                "exact_newton_success": warmup_exact_newton.success,
            },
            "gauss_newton": _diagnostics(
                gauss_newton, gauss_newton_samples
            ),
            "exact_newton": _diagnostics(
                exact_newton, exact_newton_samples
            ),
            "exact_vs_gauss_newton_final_state_difference": comparison,
        })
    return {
        "study": "primary_force_form_implicit_euler_exact_vs_gauss_newton",
        "methodology": {
            "same_discrete_rod": True,
            "same_initial_state": True,
            "same_external_load": True,
            "same_rayleigh_damping": True,
            "same_nonlinear_residual": True,
            "same_stopping_tolerances": True,
            "gauss_newton_globalization": "objective Armijo with roundoff-limited residual-merit fallback",
            "exact_newton_globalization": "squared nonlinear-residual merit Armijo backtracking",
            "gauss_newton_linear_solver": "block-tridiagonal SPD LDLT",
            "exact_newton_linear_solver": "dense general direct solve; no SPD assumption or regularization",
            "warmup_runs_per_method": 1,
            "timed_repeats_per_method": repeats,
            "timing_summary": "median of repeated single-step wall times; GN/Exact order alternates by repeat",
            "physical_error_interpretation":
                "final-state difference is solver discrepancy, not error against an exact physical solution",
        },
        "dt": dt,
        "case_count": len(records),
        "failure_count": sum(
            int(not item["gauss_newton"]["success"])
            + int(not item["exact_newton"]["success"])
            + int(not item["warmup"]["gauss_newton_success"])
            + int(not item["warmup"]["exact_newton_success"])
            for item in records
        ),
        "cases": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare primary implicit-Euler Gauss-Newton and exact-Newton references."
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
        "cases": [
            {
                "case": entry["case"],
                "gn_status": entry["gauss_newton"]["status"],
                "exact_status": entry["exact_newton"]["status"],
                "gn_iterations": entry["gauss_newton"]["iterations"],
                "exact_iterations": entry["exact_newton"]["iterations"],
                "gn_seconds_median": entry["gauss_newton"]["wall_seconds_median"],
                "exact_seconds_median": entry["exact_newton"]["wall_seconds_median"],
                "exact_min_eigenvalue": entry["exact_newton"]["minimum_exact_hessian_eigenvalue"],
                "state_difference": entry["exact_vs_gauss_newton_final_state_difference"],
            }
            for entry in result["cases"]
        ],
    }, indent=2, allow_nan=False))
    if args.require_success and result["failure_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
