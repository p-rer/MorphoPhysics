from __future__ import annotations

import argparse
import json
import math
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
from experiments.strand_dynamics.cosserat_implicit_trust_region import (
    implicit_euler_exact_trust_region_reference_step,
)
from experiments.strand_dynamics.cosserat_rod import (
    DiscreteCosseratRod,
    so3_exp,
    so3_log,
)
from experiments.strand_dynamics.run_cosserat_implicit_exact_hessian_study import (
    GRAVITY,
    _coupled_case,
)


def _target_case() -> tuple[DiscreteCosseratRod, RodMassProperties, RodDynamicState]:
    base_rod, base_mass, base_state = _coupled_case(5, 0.1, 1741)
    shear_unit = np.array(
        ((3.0, 0.2, 0.0), (0.2, 2.0, 0.1), (0.0, 0.1, 1.5)),
        dtype=np.float64,
    )
    curvature_unit = np.array(
        ((2.5, 0.1, 0.0), (0.1, 1.8, 0.15), (0.0, 0.15, 2.2)),
        dtype=np.float64,
    )
    rod = DiscreteCosseratRod(
        base_rod.rest_positions,
        base_rod.rest_rotations,
        shear_stiffness=1e7 * shear_unit,
        curvature_stiffness=1e7 * curvature_unit,
    )
    deformation_scale = 0.5
    positions = rod.rest_positions + deformation_scale * (
        base_state.positions - rod.rest_positions
    )
    rotations = np.stack(
        [
            so3_exp(
                deformation_scale
                * so3_log(
                    base_state.rotations[node] @ rod.rest_rotations[node].T
                )
            )
            @ rod.rest_rotations[node]
            for node in range(len(rod.rest_positions))
        ]
    )
    state = RodDynamicState(
        positions,
        rotations,
        deformation_scale * base_state.linear_velocities,
        deformation_scale * base_state.angular_velocities,
        base_state.time,
    )
    mass = RodMassProperties(
        0.5 * base_mass.masses,
        0.5 * base_mass.body_rotational_inertia,
    )
    return rod, mass, state


def _finite_or_none(value: float) -> float | None:
    result = float(value)
    return result if math.isfinite(result) else None


def _same_state(left: RodDynamicState, right: RodDynamicState) -> bool:
    return (
        np.array_equal(left.positions, right.positions)
        and np.array_equal(left.rotations, right.rotations)
        and np.array_equal(left.linear_velocities, right.linear_velocities)
        and np.array_equal(left.angular_velocities, right.angular_velocities)
        and left.time == right.time
    )


def _run_trajectory(
    rod: DiscreteCosseratRod,
    mass: RodMassProperties,
    initial: RodDynamicState,
    substeps: int,
    method: str,
    iteration_budget: int,
) -> dict[str, Any]:
    total_dt = 0.1
    dt = total_dt / substeps
    options = ImplicitEulerOptions(
        max_iterations=iteration_budget,
        relative_tolerance=1e-9,
        absolute_tolerance=1e-12,
        fixed_nodes=(),
    )
    current = initial
    records: list[dict[str, Any]] = []
    for index in range(substeps):
        if method == "gauss_newton":
            result = implicit_euler_step(
                rod, current, mass, dt, gravity=GRAVITY, options=options
            )
        elif method == "residual_trust_region":
            result = implicit_euler_exact_trust_region_reference_step(
                rod,
                current,
                mass,
                dt,
                gravity=GRAVITY,
                options=options,
                initial_radius=0.1,
                merit_mode="residual",
            )
        else:
            raise ValueError(f"unsupported method: {method}")
        records.append(
            {
                "substep": index + 1,
                "time_before": current.time,
                "time_after": result.state.time,
                "success": result.success,
                "status": result.diagnostics.status,
                "iterations": result.diagnostics.iterations,
                "initial_residual": _finite_or_none(result.diagnostics.initial_residual),
                "final_residual": _finite_or_none(result.diagnostics.final_residual),
                "final_relative_residual": _finite_or_none(
                    result.diagnostics.final_relative_residual
                ),
                "maximum_linear_relative_residual": _finite_or_none(
                    result.diagnostics.maximum_linear_relative_residual
                ),
                "mechanical_energy_change": _finite_or_none(
                    result.diagnostics.mechanical_energy_change
                ),
                "rollback_preserved": (
                    _same_state(result.state, current) if not result.success else None
                ),
                "iteration_history": [
                    {
                        key: _finite_or_none(value) if isinstance(value, float) else value
                        for key, value in item.items()
                    }
                    for item in result.diagnostics.iteration_history
                ],
            }
        )
        if not result.success:
            break
        current = result.state

    return {
        "method": method,
        "substeps_requested": substeps,
        "substep_dt": dt,
        "substeps_completed": len(records) if records and records[-1]["success"] else len(records) - 1,
        "success": len(records) == substeps and all(item["success"] for item in records),
        "final_status": records[-1]["status"] if records else "not_started",
        "final_time": current.time,
        "total_time_advanced": current.time - initial.time,
        "records": records,
    }


def run_study(
    substeps: tuple[int, ...] = (1, 2, 4, 8, 16),
    iteration_budget: int = 30,
) -> dict[str, Any]:
    if not substeps or any(not isinstance(value, int) or value < 1 for value in substeps):
        raise ValueError("substeps must contain positive integers")
    if iteration_budget < 1:
        raise ValueError("iteration_budget must be positive")
    rod, mass, state = _target_case()
    cases = [
        _run_trajectory(rod, mass, state, count, method, iteration_budget)
        for count in substeps
        for method in ("gauss_newton", "residual_trust_region")
    ]
    for case in cases:
        for record in case["records"]:
            if not record["success"] and not record["rollback_preserved"]:
                raise AssertionError(
                    "failed substep changed the accepted state; rollback invariant violated"
                )
    return {
        "study": "high_stiffness_backward_euler_timestep_continuation",
        "target": {
            "geometry": "helical_twisted",
            "nodes": len(rod.rest_positions),
            "deformation_scale": 0.5,
            "stiffness_scale": 1e7,
            "mass_scale": 0.5,
            "stiffness_to_mass_scale": 2e7,
            "total_time": 0.1,
            "gravity": GRAVITY.tolist(),
            "fixed_nodes": [],
        },
        "iteration_budget_per_substep": iteration_budget,
        "substep_counts": list(substeps),
        "methods": ["gauss_newton", "residual_trust_region"],
        "interpretation": (
            "Each substep is a separate backward-Euler solve. Results test whether "
            "time-step subdivision improves nonlinear solvability; trajectories at "
            "different substep counts are different time discretizations and are "
            "not treated as identical solutions."
        ),
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test high-stiffness Cosserat implicit-Euler timestep continuation."
    )
    parser.add_argument("--substeps", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--iteration-budget", type=int, default=30)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build/cosserat-stiff-timestep-continuation.json"),
    )
    args = parser.parse_args()
    result = run_study(tuple(args.substeps), args.iteration_budget)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "cases": [
                    {
                        "method": case["method"],
                        "substeps": case["substeps_requested"],
                        "substeps_completed": case["substeps_completed"],
                        "success": case["success"],
                        "final_status": case["final_status"],
                        "total_time_advanced": case["total_time_advanced"],
                        "final_residual": (
                            case["records"][-1]["final_residual"]
                            if case["records"] else None
                        ),
                    }
                    for case in result["cases"]
                ],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
