from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    circular_section_properties,
    implicit_euler_step,
    lumped_mass_properties,
)
from experiments.strand_dynamics.cosserat_momentum import (
    momentum_snapshot,
    relative_momentum_drift,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp


GEOMETRIES = ("straight", "curved", "twisted")


def build_free_case(
    node_count: int,
    geometry: str,
) -> tuple[DiscreteCosseratRod, object, RodDynamicState]:
    if node_count < 3:
        raise ValueError("node_count must be at least three")
    if geometry not in GEOMETRIES:
        raise ValueError(f"geometry must be one of {GEOMETRIES}")

    parameter = np.linspace(0.0, 1.0, node_count)
    length = 0.7
    if geometry == "curved":
        positions = np.column_stack((
            0.055 * (1.0 - np.cos(np.pi * parameter)),
            0.035 * np.sin(2.0 * np.pi * parameter),
            length * parameter,
        ))
    else:
        positions = np.column_stack((
            np.zeros(node_count),
            np.zeros(node_count),
            length * parameter,
        ))

    if geometry == "twisted":
        rotations = np.stack([
            so3_exp(np.array((0.0, 0.0, 0.85 * value)))
            for value in parameter
        ])
    else:
        rotations = np.broadcast_to(np.eye(3), (node_count, 3, 3)).copy()

    shear_stiffness = np.diag((12.0, 12.0, 24.0))
    curvature_stiffness = np.diag((0.45, 0.45, 0.25))
    rod = DiscreteCosseratRod(
        positions,
        rotations,
        shear_stiffness=shear_stiffness,
        curvature_stiffness=curvature_stiffness,
    )

    radius = 0.008
    density = 950.0
    area, moments = circular_section_properties(radius)
    mass = lumped_mass_properties(
        rod,
        density=density,
        cross_section_area=area,
        second_moments=moments,
    )

    center = np.einsum("n,ni->i", mass.masses, positions) / np.sum(mass.masses)
    translation_velocity = np.array((0.025, -0.012, 0.018))
    angular_velocity = np.array((0.37, -0.21, 0.29))
    linear_velocities = translation_velocity[None, :] + np.cross(
        np.broadcast_to(angular_velocity, positions.shape),
        positions - center[None, :],
    )
    angular_velocities = np.broadcast_to(
        angular_velocity, (node_count, 3)
    ).copy()
    state = RodDynamicState(
        positions.copy(),
        rotations.copy(),
        linear_velocities,
        angular_velocities,
        0.0,
    )
    return rod, mass, state


def run_case(
    node_count: int,
    geometry: str,
    dt: float,
    final_time: float,
) -> dict[str, object]:
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if not np.isfinite(final_time) or final_time <= 0.0:
        raise ValueError("final_time must be finite and positive")
    steps = int(round(final_time / dt))
    if steps < 1 or not np.isclose(steps * dt, final_time, rtol=1e-8, atol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")

    rod, mass, state = build_free_case(node_count, geometry)
    center = np.einsum("n,ni->i", mass.masses, state.positions) / np.sum(mass.masses)
    origin = center.copy()
    initial = momentum_snapshot(state, mass, origin=origin)
    maximum_linear_drift = 0.0
    maximum_angular_drift = 0.0
    maximum_nonlinear_residual = 0.0
    maximum_linear_residual = 0.0
    maximum_iterations = 0
    options = ImplicitEulerOptions(
        max_iterations=35,
        relative_tolerance=2e-9,
        absolute_tolerance=1e-13,
    )

    history = []
    for step_index in range(steps):
        result = implicit_euler_step(
            rod,
            state,
            mass,
            dt,
            options=options,
        )
        if not result.success:
            raise RuntimeError(
                f"{geometry} free-rod step {step_index} failed: "
                f"{result.diagnostics.status}"
            )
        state = result.state
        snapshot = momentum_snapshot(state, mass, origin=origin)
        linear_drift, angular_drift = relative_momentum_drift(initial, snapshot)
        maximum_linear_drift = max(maximum_linear_drift, linear_drift)
        maximum_angular_drift = max(maximum_angular_drift, angular_drift)
        maximum_nonlinear_residual = max(
            maximum_nonlinear_residual,
            result.diagnostics.final_relative_residual,
        )
        maximum_linear_residual = max(
            maximum_linear_residual,
            result.diagnostics.maximum_linear_relative_residual,
        )
        maximum_iterations = max(maximum_iterations, result.diagnostics.iterations)
        history.append({
            "step": step_index + 1,
            "time": state.time,
            "relative_linear_momentum_drift": linear_drift,
            "relative_angular_momentum_drift": angular_drift,
            "relative_nonlinear_residual": result.diagnostics.final_relative_residual,
            "relative_linear_residual": result.diagnostics.maximum_linear_relative_residual,
        })

    final = momentum_snapshot(state, mass, origin=origin)
    final_linear_drift, final_angular_drift = relative_momentum_drift(initial, final)
    return {
        "geometry": geometry,
        "nodes": node_count,
        "dt": dt,
        "steps": steps,
        "final_time": state.time,
        "fixed_nodes": [],
        "external_generalized_loads": False,
        "rayleigh_damping": {"mass": 0.0, "stiffness": 0.0},
        "initial_linear_momentum": initial.linear.tolist(),
        "final_linear_momentum": final.linear.tolist(),
        "initial_angular_momentum_about_initial_com": initial.angular.tolist(),
        "final_angular_momentum_about_initial_com": final.angular.tolist(),
        "final_relative_linear_momentum_drift": final_linear_drift,
        "final_relative_angular_momentum_drift": final_angular_drift,
        "maximum_relative_linear_momentum_drift": maximum_linear_drift,
        "maximum_relative_angular_momentum_drift": maximum_angular_drift,
        "maximum_relative_nonlinear_residual": maximum_nonlinear_residual,
        "maximum_relative_linear_residual": maximum_linear_residual,
        "maximum_newton_iterations": maximum_iterations,
        "history": history,
    }


def run_study(
    node_count: int = 9,
    dts: tuple[float, ...] = (0.0005, 0.00025),
    final_time: float = 0.001,
) -> dict[str, object]:
    ordered_dts = tuple(sorted(set(float(value) for value in dts), reverse=True))
    if len(ordered_dts) < 2:
        raise ValueError("at least two distinct time steps are required")
    if any(not np.isfinite(value) or value <= 0.0 for value in ordered_dts):
        raise ValueError("all time steps must be finite and positive")
    cases = [
        run_case(node_count, geometry, dt, final_time)
        for geometry in GEOMETRIES
        for dt in ordered_dts
    ]
    return {
        "model": "local_nodal_shearable_cosserat_rod",
        "integrator": "implicit_euler_with_frozen_step_inertia_and_no_gyroscopic_term",
        "purpose": "isolated_unforced_linear_and_angular_momentum_diagnostics",
        "angular_velocity_frame": "world",
        "angular_momentum": "orbital_about_fixed_initial_com_plus_spatial_sectional_spin",
        "momentum_is_expected_to_be_exactly_conserved_by_this_approximate_step": False,
        "reference_is_analytical_momentum_balance_not_a_trajectory_solution": True,
        "node_count": node_count,
        "dts": list(ordered_dts),
        "final_time": final_time,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure free-rod linear/angular momentum drift for straight, curved, and twisted rest states."
    )
    parser.add_argument("--nodes", type=int, default=9)
    parser.add_argument("--dts", type=float, nargs="+", default=[0.0005, 0.00025])
    parser.add_argument("--final-time", type=float, default=0.001)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build/cosserat-momentum.json"),
    )
    args = parser.parse_args()
    payload = run_study(args.nodes, tuple(args.dts), args.final_time)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
