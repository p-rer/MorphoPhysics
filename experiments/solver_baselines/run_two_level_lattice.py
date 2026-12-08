from __future__ import annotations

import argparse
from itertools import product
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from .lattice_2d import TriangularSpringLattice
from .linear_chain import SolverConvergenceError


def make_lattice(
    size: int,
    *,
    mass_ratio: float,
    stiffness_ratio: float,
    anisotropy_ratio: float,
    seed: int,
    tolerance: float,
) -> TriangularSpringLattice:
    count = size * size
    edge_count = (size - 1) * (3 * size - 1)
    mass_rng = np.random.default_rng(seed)
    stiffness_rng = np.random.default_rng(seed + 1)
    masses = mass_rng.permutation(np.geomspace(1.0, mass_ratio, count))
    stiffness = stiffness_rng.permutation(
        np.geomspace(100.0, 100.0 * stiffness_ratio, edge_count)
    )
    grid = np.arange(count, dtype=np.float64)
    positions = np.column_stack((
        0.01 * np.sin(0.15 * grid),
        0.01 * np.cos(0.13 * grid),
    ))
    velocities = np.column_stack((
        0.02 * np.cos(0.17 * grid),
        0.015 * np.sin(0.11 * grid),
    ))
    return TriangularSpringLattice(
        size,
        size,
        masses,
        stiffness,
        positions,
        velocities,
        mass_damping=0.05,
        stiffness_damping=0.001,
        tolerance=tolerance,
        directional_stiffness=(1.0, anisotropy_ratio, anisotropy_ratio),
    )


def run_case(
    size: int,
    *,
    mass_ratio: float,
    stiffness_ratio: float,
    anisotropy_ratio: float,
    dt: float,
    seed: int,
    tolerance: float,
    steps: int,
    repeats: int,
    warmup: int,
    aggregate_size: int,
    aggregate_sizes: tuple[int, ...],
    coarse_weight: float,
    method: str,
) -> dict[str, object]:
    lattice = make_lattice(
        size, mass_ratio=mass_ratio, stiffness_ratio=stiffness_ratio,
        anisotropy_ratio=anisotropy_ratio, seed=seed, tolerance=tolerance,
    )
    initial_positions = lattice.positions.copy()
    initial_velocities = lattice.velocities.copy()

    setup_start = time.perf_counter()
    prepared = lattice.prepare_preconditioner(
        dt,
        method,
        aggregate_size=aggregate_size,
        multilevel_aggregate_sizes=aggregate_sizes,
        multilevel_coarse_weight=coarse_weight,
    )
    setup_time = (time.perf_counter() - setup_start) * 1e6

    failure = None
    try:
        for _ in range(warmup):
            lattice.step(
                dt,
                preconditioner=method,
                prepared_preconditioner=prepared,
            )
    except (SolverConvergenceError, ArithmeticError, FloatingPointError, np.linalg.LinAlgError) as error:
        failure = f"warm-up failed: {error}"

    lattice.positions = initial_positions.copy()
    lattice.velocities = initial_velocities.copy()
    lattice.steps = 0

    samples: list[float] = []
    max_iterations = 0
    max_residual = 0.0
    max_energy_change = -float("inf")
    finite = True
    repeats_completed = 0
    if failure is None:
        for _ in range(repeats):
            completed = 0
            start = time.perf_counter()
            for _ in range(steps):
                try:
                    report = lattice.step(
                        dt,
                        preconditioner=method,
                        prepared_preconditioner=prepared,
                    )
                except (SolverConvergenceError, ArithmeticError, FloatingPointError, np.linalg.LinAlgError) as error:
                    if isinstance(error, SolverConvergenceError):
                        max_iterations = max(
                            max_iterations, int(error.result.iterations or 0)
                        )
                        max_residual = max(
                            max_residual, float(error.result.relative_residual)
                        )
                    failure = str(error)
                    break
                max_iterations = max(
                    max_iterations, int(report["iterations"])
                )
                max_residual = max(
                    max_residual, float(report["relative_residual"])
                )
                max_energy_change = max(
                    max_energy_change, float(report["energy_change"])
                )
                completed += 1
            elapsed = time.perf_counter() - start
            finite = finite and bool(
                np.all(np.isfinite(lattice.positions))
                and np.all(np.isfinite(lattice.velocities))
            )
            if completed:
                samples.append(elapsed * 1e6 / completed)
                repeats_completed += 1
            lattice.positions = initial_positions.copy()
            lattice.velocities = initial_velocities.copy()
            lattice.steps = 0
            if failure is not None:
                break

    median_step = statistics.median(samples) if samples else None
    amortized_step = (
        median_step + setup_time / (steps * repeats_completed)
        if median_step is not None and repeats_completed > 0
        else None
    )
    return {
        "grid": f"{size}x{size}",
        "degrees_of_freedom": 2 * size * size,
        "mass_ratio": mass_ratio,
        "stiffness_ratio": stiffness_ratio,
        "anisotropy_ratio": anisotropy_ratio,
        "dt": dt,
        "seed": seed,
        "method": method,
        "aggregate_size": aggregate_size if method == "two_level_block_jacobi" else None,
        "aggregate_sizes": aggregate_sizes if method in {
            "multilevel_block_jacobi", "q1_multilevel_block_jacobi"
        } else None,
        "coarse_weight": coarse_weight if method in {
            "multilevel_block_jacobi", "q1_multilevel_block_jacobi"
        } else None,
        "setup_microseconds": setup_time,
        "repeats_completed": repeats_completed,
        "steps_per_repeat": steps,
        "median_solve_microseconds_per_step": median_step,
        "amortized_microseconds_per_step_including_setup": amortized_step,
        "min_microseconds_per_step": min(samples) if samples else None,
        "max_microseconds_per_step": max(samples) if samples else None,
        "max_iterations": max_iterations,
        "max_true_relative_residual": max_residual,
        "max_energy_change": max_energy_change if samples else None,
        "finite": finite,
        "failure": failure,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare prepared Block-Jacobi and Galerkin two-level PCG on triangular lattices."
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--mass-ratios", type=float, nargs="+", default=[1.0, 5.0])
    parser.add_argument("--stiffness-ratios", type=float, nargs="+", default=[10.0])
    parser.add_argument("--anisotropy-ratios", type=float, nargs="+", default=[10.0, 100.0])
    parser.add_argument("--dts", type=float, nargs="+", default=[1.0 / 60.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729, 1730])
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--aggregate-size", type=int, default=2)
    parser.add_argument("--aggregate-sizes", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument(
        "--coarse-weights", type=float, nargs="+",
        default=[0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
    )
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--output", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.sizes or any(size < 2 for size in args.sizes):
        raise SystemExit("all grid sizes must be at least two")
    for name, values, lower in (
        ("mass ratios", args.mass_ratios, 1.0),
        ("stiffness ratios", args.stiffness_ratios, 1.0),
        ("anisotropy ratios", args.anisotropy_ratios, 1.0),
    ):
        if not values or any(not math.isfinite(value) or value < lower for value in values):
            raise SystemExit(f"{name} contain invalid values")
    if not args.dts or any(not math.isfinite(value) or value <= 0.0 for value in args.dts):
        raise SystemExit("timesteps must be finite and positive")
    if not args.seeds or args.steps < 1 or args.repeats < 1 or args.warmup < 0:
        raise SystemExit("seed or step/repeat/warmup configuration is invalid")
    if args.aggregate_size < 1:
        raise SystemExit("aggregate-size must be positive")
    if (
        not args.aggregate_sizes
        or any(size <= 1 for size in args.aggregate_sizes)
        or tuple(sorted(set(args.aggregate_sizes))) != tuple(args.aggregate_sizes)
    ):
        raise SystemExit("aggregate-sizes must be strictly increasing integers greater than one")
    if not args.coarse_weights or any(
        not math.isfinite(weight) or weight < 0.0
        for weight in args.coarse_weights
    ):
        raise SystemExit("coarse-weights must be finite and non-negative")
    if not math.isfinite(args.tolerance) or args.tolerance <= 0.0:
        raise SystemExit("tolerance must be finite and positive")

    results = []
    for config in product(
        args.sizes, args.mass_ratios, args.stiffness_ratios,
        args.anisotropy_ratios, args.dts, args.seeds,
    ):
        size, mass_ratio, stiffness_ratio, anisotropy, dt, seed = config
        for method in ("block_jacobi", "two_level_block_jacobi"):
            results.append(run_case(
                size,
                mass_ratio=mass_ratio,
                stiffness_ratio=stiffness_ratio,
                anisotropy_ratio=anisotropy,
                dt=dt,
                seed=seed,
                tolerance=args.tolerance,
                steps=args.steps,
                repeats=args.repeats,
                warmup=args.warmup,
                aggregate_size=args.aggregate_size,
                aggregate_sizes=tuple(args.aggregate_sizes),
                coarse_weight=1.0,
                method=method,
            ))
        for coarse_weight in args.coarse_weights:
            results.append(run_case(
                size,
                mass_ratio=mass_ratio,
                stiffness_ratio=stiffness_ratio,
                anisotropy_ratio=anisotropy,
                dt=dt,
                seed=seed,
                tolerance=args.tolerance,
                steps=args.steps,
                repeats=args.repeats,
                warmup=args.warmup,
                aggregate_size=args.aggregate_size,
                aggregate_sizes=tuple(args.aggregate_sizes),
                coarse_weight=coarse_weight,
                method="multilevel_block_jacobi",
            ))
        for coarse_weight in args.coarse_weights:
            results.append(run_case(
                size,
                mass_ratio=mass_ratio,
                stiffness_ratio=stiffness_ratio,
                anisotropy_ratio=anisotropy,
                dt=dt,
                seed=seed,
                tolerance=args.tolerance,
                steps=args.steps,
                repeats=args.repeats,
                warmup=args.warmup,
                aggregate_size=args.aggregate_size,
                aggregate_sizes=tuple(args.aggregate_sizes),
                coarse_weight=coarse_weight,
                method="q1_multilevel_block_jacobi",
            ))

    output = json.dumps({
        "experiment": "prepared_piecewise_constant_and_q1_multilevel_coarse_corrections_vs_block_jacobi",
        "configuration": vars(args),
        "results": results,
        "interpretation": (
            "Piecewise-constant aggregate interpolation and bilinear Q1 interpolation "
            "are compared. The exact two-level option adds Z (Z^T A Z)^-1 Z^T to fine "
            "Block-Jacobi. The piecewise-constant and Q1 multilevel options add the "
            "block-diagonal inverse of each coarse Galerkin operator, prolonged back to "
            "the fine grid, at all requested aggregate sizes. Each term is SPD or positive "
            "semidefinite in exact arithmetic. "
            "Preconditioners are built once per fixed operator/timestep and reused across "
            "warm-up and measured steps. Setup cost is reported separately and also "
            "amortized over measured steps. The dense coarse inverse remains a small-system "
            "Python reference, not a scalable production coarse solver."
        ),
    }, indent=2)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
