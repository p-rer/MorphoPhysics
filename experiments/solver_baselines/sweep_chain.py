from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from .linear_chain import ImplicitLinearChain, SolverConvergenceError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep solver scaling and preconditioner choices for implicit spring chains.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[16, 64, 256, 1024])
    parser.add_argument("--stiffnesses", type=float, nargs="+", default=[100.0, 1000.0, 10000.0])
    parser.add_argument("--mass-ratio", type=float, default=10.0)
    parser.add_argument("--stiffness-ratio", type=float, default=100.0)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--dt", type=float, default=1.0 / 60.0)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--output", type=str, default="")
    return parser.parse_args()


def make_chain(points: int, stiffness: float, args: argparse.Namespace, preconditioner: str) -> ImplicitLinearChain:
    return ImplicitLinearChain(
        np.geomspace(1.0, args.mass_ratio, points),
        np.geomspace(stiffness, stiffness * args.stiffness_ratio, points - 1),
        stiffness,
        np.linspace(0.1, 1.0, points),
        np.zeros(points),
        mass_damping=0.05,
        stiffness_damping=0.001,
        tolerance=args.tolerance,
        preconditioner=preconditioner,
    )


def run_case(
    points: int,
    stiffness: float,
    args: argparse.Namespace,
    solver: str,
    preconditioner: str,
) -> dict[str, float | int | str | bool | list[float] | None]:
    samples: list[float] = []
    max_iterations = 0
    max_residual = 0.0
    max_energy_change = -float("inf")
    failure = None
    finite = True

    for _ in range(args.repeats):
        warmup = make_chain(points, stiffness, args, preconditioner)
        try:
            for _ in range(args.warmup_steps):
                warmup.step(args.dt, solver=solver)
        except SolverConvergenceError as error:
            failure = f"warm-up failed: {error}"
            break

        chain = make_chain(points, stiffness, args, preconditioner)
        completed_steps = 0
        start = time.perf_counter()
        for _ in range(args.steps):
            try:
                report = chain.step(args.dt, solver=solver)
            except SolverConvergenceError as error:
                if solver == "cg":
                    max_iterations = max(max_iterations, error.result.iterations)
                max_residual = max(max_residual, error.result.relative_residual)
                failure = str(error)
                break
            if solver == "cg":
                max_iterations = max(max_iterations, int(report["iterations"]))
            max_residual = max(max_residual, float(report["relative_residual"]))
            max_energy_change = max(max_energy_change, float(report["energy_change"]))
            completed_steps += 1
        elapsed = time.perf_counter() - start
        finite = finite and bool(
            np.all(np.isfinite(chain.positions)) and np.all(np.isfinite(chain.velocities))
        )
        if completed_steps:
            samples.append(elapsed * 1e6 / completed_steps)
        if failure is not None:
            break

    return {
        "points": points,
        "stiffness_min": stiffness,
        "stiffness_max": stiffness * args.stiffness_ratio,
        "mass_ratio": args.mass_ratio,
        "stiffness_ratio": args.stiffness_ratio,
        "solver": solver,
        "preconditioner": preconditioner if solver == "cg" else "none",
        "repeats_completed": len(samples),
        "steps_per_repeat": args.steps,
        "median_microseconds_per_step": statistics.median(samples) if samples else None,
        "min_microseconds_per_step": min(samples) if samples else None,
        "max_microseconds_per_step": max(samples) if samples else None,
        "sample_microseconds_per_step": samples,
        "max_iterations": max_iterations if solver == "cg" else None,
        "max_true_relative_residual": max_residual,
        "max_energy_change": max_energy_change if samples else None,
        "finite": finite,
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
    if args.steps < 1 or args.repeats < 1 or args.warmup_steps < 0:
        raise SystemExit("steps and repeats must be positive; warmup-steps must be non-negative")
    if not np.isfinite(args.dt) or args.dt <= 0.0:
        raise SystemExit("dt must be finite and positive")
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
                "repeats": args.repeats,
                "warmup_steps": args.warmup_steps,
                "dt": args.dt,
                "tolerance": args.tolerance,
            },
            "results": configurations,
            "note": "Thomas is specialized to tridiagonal systems; CG variants use the same matrix-free operator and stopping tolerance. Timings are medians across repeated runs after excluded warm-up steps.",
        },
        indent=2,
    )
    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            file.write(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
