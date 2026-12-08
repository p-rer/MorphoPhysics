from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .linear_chain import ImplicitLinearChain, SolverConvergenceError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep solver scaling and preconditioner choices for implicit spring chains.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[16, 64, 256, 1024])
    parser.add_argument("--stiffnesses", type=float, nargs="+", default=[100.0, 1000.0, 10000.0])
    parser.add_argument("--mass-ratio", type=float, default=10.0)
    parser.add_argument("--stiffness-ratio", type=float, default=100.0)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--dt", type=float, default=1.0 / 60.0)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--output", type=str, default="")
    return parser.parse_args()


def run_case(
    points: int,
    stiffness: float,
    args: argparse.Namespace,
    solver: str,
    preconditioner: str,
) -> dict[str, float | int | str | bool]:
    masses = np.geomspace(1.0, args.mass_ratio, points)
    edge_stiffness = np.geomspace(stiffness, stiffness * args.stiffness_ratio, points - 1)
    chain = ImplicitLinearChain(
        masses,
        edge_stiffness,
        stiffness,
        np.linspace(0.1, 1.0, points),
        np.zeros(points),
        mass_damping=0.05,
        stiffness_damping=0.001,
        tolerance=args.tolerance,
        preconditioner=preconditioner,
    )

    max_iterations = 0
    max_residual = 0.0
    max_energy_change = -float("inf")
    failure = None
    start = time.perf_counter()
    completed_steps = 0
    for _ in range(args.steps):
        try:
            report = chain.step(args.dt, solver=solver)
        except SolverConvergenceError as error:
            max_iterations = max(max_iterations, error.result.iterations)
            max_residual = max(max_residual, error.result.relative_residual)
            failure = str(error)
            break
        max_iterations = max(max_iterations, int(report["iterations"]))
        max_residual = max(max_residual, float(report["relative_residual"]))
        max_energy_change = max(max_energy_change, float(report["energy_change"]))
        completed_steps += 1
    elapsed = time.perf_counter() - start

    return {
        "points": points,
        "stiffness_min": stiffness,
        "stiffness_max": stiffness * args.stiffness_ratio,
        "mass_ratio": args.mass_ratio,
        "stiffness_ratio": args.stiffness_ratio,
        "solver": solver,
        "preconditioner": preconditioner if solver == "cg" else "none",
        "completed_steps": completed_steps,
        "elapsed_seconds": elapsed,
        "microseconds_per_step": elapsed * 1e6 / completed_steps if completed_steps else None,
        "max_iterations": max_iterations,
        "max_true_relative_residual": max_residual,
        "max_energy_change": max_energy_change if completed_steps else None,
        "finite": bool(np.all(np.isfinite(chain.positions)) and np.all(np.isfinite(chain.velocities))),
        "failure": failure,
    }


def main() -> None:
    args = parse_args()
    if not args.sizes or any(size < 2 for size in args.sizes):
        raise SystemExit("all sizes must be at least two")
    if not args.stiffnesses or any(not np.isfinite(value) or value <= 0.0 for value in args.stiffnesses):
        raise SystemExit("stiffnesses must be finite and strictly positive")
    if not np.isfinite(args.mass_ratio) or args.mass_ratio <= 0.0:
        raise SystemExit("mass-ratio must be finite and strictly positive")
    if not np.isfinite(args.stiffness_ratio) or args.stiffness_ratio <= 0.0:
        raise SystemExit("stiffness-ratio must be finite and strictly positive")
    if args.steps < 1 or not np.isfinite(args.dt) or args.dt <= 0.0:
        raise SystemExit("steps and dt must be positive")
    if not np.isfinite(args.tolerance) or args.tolerance <= 0.0:
        raise SystemExit("tolerance must be finite and positive")

    configurations = []
    for points in args.sizes:
        for stiffness in args.stiffnesses:
            configurations.extend(
                (
                    run_case(points, stiffness, args, "cg", "none"),
                    run_case(points, stiffness, args, "cg", "jacobi"),
                    run_case(points, stiffness, args, "thomas", "none"),
                )
            )

    output = json.dumps(
        {
            "configuration": {
                "sizes": args.sizes,
                "stiffnesses": args.stiffnesses,
                "mass_ratio": args.mass_ratio,
                "stiffness_ratio": args.stiffness_ratio,
                "steps": args.steps,
                "dt": args.dt,
                "tolerance": args.tolerance,
            },
            "results": configurations,
            "note": "Thomas is specialized to tridiagonal systems; CG variants use the same matrix-free operator and stopping tolerance.",
        },
        indent=2,
    )
    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            file.write(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
