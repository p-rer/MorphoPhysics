from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .linear_chain import ImplicitLinearChain


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark implicit linear chains using preconditioned conjugate gradients.")
    parser.add_argument("--points", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--dt", type=float, default=1.0 / 60.0)
    parser.add_argument("--stiffness", type=float, default=1000.0)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--solver", choices=("cg", "thomas"), default="cg")
    parser.add_argument("--preconditioner", choices=("none", "jacobi"), default="jacobi")
    parser.add_argument("--output", type=str, default="")
    return parser.parse_args()


def make_chain(args: argparse.Namespace) -> ImplicitLinearChain:
    return ImplicitLinearChain(
        np.ones(args.points),
        np.full(args.points - 1, args.stiffness),
        args.stiffness,
        np.linspace(0.1, 1.0, args.points),
        np.zeros(args.points),
        mass_damping=0.05,
        stiffness_damping=0.001,
        tolerance=args.tolerance,
        preconditioner=args.preconditioner,
    )


def main() -> None:
    args = parse_args()
    if args.points < 2 or args.steps < 1 or not np.isfinite(args.dt) or args.dt <= 0.0:
        raise SystemExit("points and steps must be positive and dt must be finite and positive")
    if not np.isfinite(args.stiffness) or args.stiffness <= 0.0:
        raise SystemExit("stiffness must be finite and strictly positive")
    if not np.isfinite(args.tolerance) or args.tolerance <= 0.0:
        raise SystemExit("tolerance must be finite and positive")

    chain = make_chain(args)
    max_iterations: int | None = 0 if args.solver == "cg" else None
    max_residual = 0.0
    max_energy_change = -float("inf")
    start = time.perf_counter()
    for _ in range(args.steps):
        report = chain.step(args.dt, solver=args.solver)
        if report["iterations"] is not None:
            max_iterations = max(max_iterations or 0, int(report["iterations"]))
        max_residual = max(max_residual, float(report["relative_residual"]))
        max_energy_change = max(max_energy_change, float(report["energy_change"]))
    elapsed = time.perf_counter() - start

    result = {
        "configuration": {
            "points": args.points,
            "steps": args.steps,
            "dt": args.dt,
            "stiffness": args.stiffness,
            "tolerance": args.tolerance,
            "solver": args.solver,
            "preconditioner": args.preconditioner if args.solver == "cg" else "none",
        },
        "results": {
            "elapsed_seconds": elapsed,
            "milliseconds_per_step": elapsed * 1000.0 / args.steps,
            "solver": args.solver,
            "preconditioner": args.preconditioner if args.solver == "cg" else "none",
            "max_solver_iterations": max_iterations,
            "max_relative_residual": max_residual,
            "max_energy_change_in_step": max_energy_change,
            "finite": bool(np.all(np.isfinite(chain.positions)) and np.all(np.isfinite(chain.velocities))),
        },
        "note": "Matrix-free tridiagonal operator; compare conjugate gradients (Jacobi or no preconditioner) with the Thomas direct solver."
    }
    output = json.dumps(result, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            file.write(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
