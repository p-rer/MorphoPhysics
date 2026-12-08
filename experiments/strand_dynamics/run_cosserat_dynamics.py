from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    circular_section_properties,
    implicit_euler_step,
    lumped_mass_properties,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod


def run_case(node_count: int, dt: float, steps: int) -> dict[str, float | int]:
    length = 0.8
    radius = 0.004
    density = 1200.0
    young_modulus = 2.0e6
    poisson_ratio = 0.35
    shear_modulus = young_modulus / (2.0 * (1.0 + poisson_ratio))
    shear_correction = 6.0 / 7.0
    area, moments = circular_section_properties(radius)
    positions = np.zeros((node_count, 3), dtype=np.float64)
    positions[:, 2] = np.linspace(0.0, length, node_count)
    rotations = np.broadcast_to(np.eye(3), (node_count, 3, 3)).copy()
    shear = np.diag((
        shear_correction * shear_modulus * area,
        shear_correction * shear_modulus * area,
        young_modulus * area,
    ))
    curvature = np.diag((
        young_modulus * moments[0],
        young_modulus * moments[1],
        shear_modulus * sum(moments),
    ))
    rod = DiscreteCosseratRod(
        positions, rotations,
        shear_stiffness=shear,
        curvature_stiffness=curvature,
    )
    mass = lumped_mass_properties(
        rod, density=density, cross_section_area=area,
        second_moments=moments,
    )
    parameter = np.linspace(0.0, 1.0, node_count)
    linear_velocity = np.zeros_like(positions)
    linear_velocity[:, 0] = 0.08 * np.sin(np.pi * parameter)
    state = RodDynamicState(
        positions.copy(), rotations.copy(), linear_velocity,
        np.zeros_like(positions), 0.0,
    )
    options = ImplicitEulerOptions(
        max_iterations=35,
        relative_tolerance=2e-9,
        mass_damping=0.03,
        stiffness_damping=0.001,
    )
    maximum_residual = 0.0
    maximum_iterations = 0
    start = time.perf_counter()
    for _ in range(steps):
        result = implicit_euler_step(
            rod, state, mass, dt,
            gravity=np.array((0.0, -9.81, 0.0)),
            options=options,
        )
        if not result.success:
            raise RuntimeError(
                f"dynamic Cosserat step failed for nodes={node_count}, dt={dt}: "
                f"{result.diagnostics.status}"
            )
        state = result.state
        maximum_residual = max(
            maximum_residual, result.diagnostics.final_relative_residual
        )
        maximum_iterations = max(maximum_iterations, result.diagnostics.iterations)
    elapsed = time.perf_counter() - start
    return {
        "nodes": node_count,
        "dt": dt,
        "steps": steps,
        "simulated_time": steps * dt,
        "wall_seconds": elapsed,
        "milliseconds_per_step": 1000.0 * elapsed / steps,
        "maximum_relative_residual": maximum_residual,
        "maximum_newton_iterations": maximum_iterations,
        "tip_x": float(state.positions[-1, 0]),
        "tip_y": float(state.positions[-1, 1]),
        "tip_z": float(state.positions[-1, 2]),
        "tip_speed": float(np.linalg.norm(state.linear_velocities[-1])),
        "elastic_energy": float(rod.elastic_energy(state.positions, state.rotations)["total"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the implicit-Euler local Cosserat rod reference study."
    )
    parser.add_argument("--nodes", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--dts", type=float, nargs="+", default=[1.0 / 120.0, 1.0 / 60.0])
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("build/cosserat-dynamics.json"))
    args = parser.parse_args()
    if any(node_count < 2 for node_count in args.nodes):
        raise SystemExit("all node counts must be at least two")
    if any(not np.isfinite(dt) or dt <= 0.0 for dt in args.dts):
        raise SystemExit("all time steps must be finite and positive")
    if args.steps < 1:
        raise SystemExit("steps must be positive")

    results = [
        run_case(node_count, dt, args.steps)
        for node_count in args.nodes
        for dt in args.dts
    ]
    payload = {
        "model": "local_nodal_cosserat_rod",
        "integrator": "implicit_euler",
        "nonlinear_hessian": "gauss_newton",
        "solver": "block_tridiagonal_ldlt",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
