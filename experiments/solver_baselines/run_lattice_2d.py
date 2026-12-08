from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from .lattice_2d import TriangularSpringLattice
from .linear_chain import SolverConvergenceError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark preconditioners on a 2D triangular spring lattice.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 8, 16, 24])
    parser.add_argument("--stiffness", type=float, default=1000.0)
    parser.add_argument("--mass-ratio", type=float, default=10.0)
    parser.add_argument("--stiffness-ratio", type=float, default=100.0)
    parser.add_argument("--directional-ratios", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    parser.add_argument("--heterogeneity-pattern", choices=("ordered", "permuted"), default="ordered")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--dt", type=float, default=1.0 / 60.0)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--output", type=str, default="")
    return parser.parse_args()


def make_lattice(size: int, args: argparse.Namespace) -> TriangularSpringLattice:
    count = size * size
    edge_count = (size - 1) * (3 * size - 1)
    if args.heterogeneity_pattern == "ordered":
        masses = np.geomspace(1.0, args.mass_ratio, count)
        stiffness = np.geomspace(
            args.stiffness,
            args.stiffness * args.stiffness_ratio,
            edge_count,
        )
    else:
        mass_rng = np.random.default_rng(args.seed)
        stiffness_rng = np.random.default_rng(args.seed + 1)
        masses = mass_rng.permutation(np.geomspace(1.0, args.mass_ratio, count))
        stiffness = stiffness_rng.permutation(np.geomspace(
            args.stiffness,
            args.stiffness * args.stiffness_ratio,
            edge_count,
        ))
    grid = np.arange(count, dtype=np.float64)
    positions = np.column_stack((
        0.01 * np.sin(0.15 * grid),
        0.01 * np.cos(0.13 * grid),
    ))
    velocities = np.zeros((count, 2), dtype=np.float64)
    return TriangularSpringLattice(
        size,
        size,
        masses,
        stiffness,
        positions,
        velocities,
        mass_damping=0.05,
        stiffness_damping=0.001,
        tolerance=args.tolerance,
        directional_stiffness=tuple(args.directional_ratios),
    )


def run_case(size: int, args: argparse.Namespace, preconditioner: str) -> dict[str, object]:
    samples: list[float] = []
    max_iterations = 0
    max_residual = 0.0
    max_energy_change = -float("inf")
    failure = None
    finite = True
    preconditioner_detail = preconditioner

    for _ in range(args.repeats):
        warmup = make_lattice(size, args)
        try:
            for _ in range(args.warmup_steps):
                warmup.step(args.dt, preconditioner=preconditioner)
        except SolverConvergenceError as error:
            failure = f"warm-up failed: {error}"
            preconditioner_detail = error.result.preconditioner
            break

        lattice = make_lattice(size, args)
        completed = 0
        start = time.perf_counter()
        for _ in range(args.steps):
            try:
                report = lattice.step(args.dt, preconditioner=preconditioner)
            except SolverConvergenceError as error:
                max_iterations = max(max_iterations, int(error.result.iterations or 0))
                max_residual = max(max_residual, error.result.relative_residual)
                preconditioner_detail = error.result.preconditioner
                failure = str(error)
                break
            max_iterations = max(max_iterations, int(report["iterations"]))
            max_residual = max(max_residual, float(report["relative_residual"]))
            max_energy_change = max(max_energy_change, float(report["energy_change"]))
            preconditioner_detail = str(report["preconditioner"])
            completed += 1
        elapsed = time.perf_counter() - start
        finite = finite and bool(
            np.all(np.isfinite(lattice.positions)) and np.all(np.isfinite(lattice.velocities))
        )
        if completed:
            samples.append(elapsed * 1e6 / completed)
        if failure is not None:
            break

    return {
        "grid": f"{size}x{size}",
        "nodes": size * size,
        "degrees_of_freedom": 2 * size * size,
        "edges": (size - 1) * (3 * size - 1),
        "preconditioner": preconditioner,
        "preconditioner_detail": preconditioner_detail,
        "repeats_completed": len(samples),
        "steps_per_repeat": args.steps,
        "median_microseconds_per_step": statistics.median(samples) if samples else None,
        "min_microseconds_per_step": min(samples) if samples else None,
        "max_microseconds_per_step": max(samples) if samples else None,
        "max_iterations": max_iterations,
        "max_true_relative_residual": max_residual,
        "max_energy_change": max_energy_change if samples else None,
        "finite": finite,
        "failure": failure,
    }


def main() -> None:
    args = parse_args()
    if not args.sizes or any(size < 2 for size in args.sizes):
        raise SystemExit("all grid sizes must be at least two")
    if not np.isfinite(args.stiffness) or args.stiffness <= 0.0:
        raise SystemExit("stiffness must be finite and strictly positive")
    if not np.isfinite(args.mass_ratio) or args.mass_ratio < 1.0:
        raise SystemExit("mass-ratio must be finite and at least one")
    if not np.isfinite(args.stiffness_ratio) or args.stiffness_ratio < 1.0:
        raise SystemExit("stiffness-ratio must be finite and at least one")
    if len(args.directional_ratios) != 3 or any(
        not np.isfinite(value) or value <= 0.0 for value in args.directional_ratios
    ):
        raise SystemExit("directional-ratios must contain three finite positive values")
    if args.steps < 1 or args.repeats < 1 or args.warmup_steps < 0:
        raise SystemExit("steps and repeats must be positive; warmup-steps must be non-negative")
    if not np.isfinite(args.dt) or args.dt <= 0.0:
        raise SystemExit("dt must be finite and positive")
    if not np.isfinite(args.tolerance) or args.tolerance <= 0.0:
        raise SystemExit("tolerance must be finite and positive")

    results = []
    for size in args.sizes:
        for preconditioner in ("none", "jacobi", "block_jacobi", "line_jacobi"):
            results.append(run_case(size, args, preconditioner))
    output = json.dumps(
        {
            "configuration": {
                "sizes": args.sizes,
                "stiffness": args.stiffness,
                "mass_ratio": args.mass_ratio,
                "stiffness_ratio": args.stiffness_ratio,
                "directional_ratios": args.directional_ratios,
                "heterogeneity_pattern": args.heterogeneity_pattern,
                "seed": args.seed,
                "steps": args.steps,
                "repeats": args.repeats,
                "warmup_steps": args.warmup_steps,
                "dt": args.dt,
                "tolerance": args.tolerance,
            },
            "results": results,
            "note": "Matrix-free triangular spring lattice; unpreconditioned CG, scalar Jacobi, 2x2 node block-Jacobi, and directional block-line Jacobi are compared. Line-Jacobi selects the edge family with the largest directional stiffness factor and solves the corresponding independent lines exactly as block-tridiagonal systems. The ordered pattern preserves the original baseline; the permuted pattern independently permutes log-spaced masses and edge stiffnesses. Repeated timing excludes warm-up steps.",
        },
        indent=2,
    )
    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            file.write(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
