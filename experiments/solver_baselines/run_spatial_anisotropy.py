from __future__ import annotations

import argparse
from itertools import product
import json
import math
from pathlib import Path
from statistics import median
import time

import numpy as np

from .lattice_2d import TriangularSpringLattice
from .linear_chain import SolverConvergenceError


ORIENTATION_NAMES = ("horizontal", "positive_slope", "negative_slope")


def make_spatial_lattice(
    size: int,
    *,
    anisotropy_ratio: float,
    transition_width: float,
    mass_ratio: float,
    stiffness_ratio: float,
    seed: int,
    tolerance: float = 1e-9,
) -> tuple[TriangularSpringLattice, int]:
    if size < 2:
        raise ValueError("size must be at least two")
    if not math.isfinite(anisotropy_ratio) or anisotropy_ratio < 1.0:
        raise ValueError("anisotropy_ratio must be finite and at least one")
    if not math.isfinite(transition_width) or not 0.0 <= transition_width <= 1.0:
        raise ValueError("transition_width must be finite and between zero and one")
    if not math.isfinite(mass_ratio) or mass_ratio < 1.0:
        raise ValueError("mass_ratio must be finite and at least one")
    if not math.isfinite(stiffness_ratio) or stiffness_ratio < 1.0:
        raise ValueError("stiffness_ratio must be finite and at least one")

    count = size * size
    mass_rng = np.random.default_rng(seed)
    stiffness_rng = np.random.default_rng(seed + 1)
    masses = mass_rng.permutation(np.geomspace(1.0, mass_ratio, count))
    positions = np.zeros((count, 2), dtype=np.float64)
    grid = np.arange(count, dtype=np.float64)
    positions[:, 0] = 0.01 * np.sin(0.15 * grid)
    positions[:, 1] = 0.01 * np.cos(0.13 * grid)
    velocities = np.zeros_like(positions)

    probe = TriangularSpringLattice(
        size, size, masses, 1.0, positions, velocities,
        mass_damping=0.05, stiffness_damping=0.001,
        tolerance=tolerance, directional_stiffness=(1.0, 1.0, 1.0),
    )
    midpoint_x = 0.5 * (
        probe.edge_i % size + probe.edge_j % size
    ) / (size - 1)
    if transition_width == 0.0:
        positive_weight = (midpoint_x < 0.5).astype(np.float64)
    else:
        positive_weight = 0.5 * (
            1.0 - np.tanh((midpoint_x - 0.5) / transition_width)
        )

    local_scale = np.ones(probe.edge_i.size, dtype=np.float64)
    positive_edges = probe.edge_orientation == 1
    negative_edges = probe.edge_orientation == 2
    local_scale[positive_edges] = (
        1.0 + (anisotropy_ratio - 1.0) * positive_weight[positive_edges]
    )
    local_scale[negative_edges] = (
        1.0 + (anisotropy_ratio - 1.0) * (1.0 - positive_weight[negative_edges])
    )
    base_stiffness = stiffness_rng.permutation(
        np.geomspace(100.0, 100.0 * stiffness_ratio, probe.edge_i.size)
    )
    edge_stiffness = base_stiffness * local_scale

    lattice = TriangularSpringLattice(
        size, size, masses, edge_stiffness, positions, velocities,
        mass_damping=0.05, stiffness_damping=0.001,
        tolerance=tolerance, directional_stiffness=(1.0, 1.0, 1.0),
    )
    family_means = np.array([
        np.mean(lattice.edge_stiffness[lattice.edge_orientation == direction])
        for direction in range(3)
    ])
    selected_orientation = int(np.argmax(family_means))
    return lattice, selected_orientation


def run_case(
    size: int,
    *,
    anisotropy_ratio: float,
    transition_width: float,
    mass_ratio: float,
    stiffness_ratio: float,
    dt: float,
    seed: int,
    steps: int,
    repeats: int,
    warmup_steps: int,
    tolerance: float,
    method: str,
) -> dict[str, object]:
    if method.startswith("line_jacobi_"):
        orientation = ORIENTATION_NAMES.index(method.removeprefix("line_jacobi_"))
        preconditioner = "line_jacobi"
    else:
        orientation = None
        preconditioner = method

    timings: list[float] = []
    max_iterations = 0
    max_residual = 0.0
    max_energy_change = -float("inf")
    failure = None
    finite = True
    for _ in range(repeats):
        warmup, _ = make_spatial_lattice(
            size, anisotropy_ratio=anisotropy_ratio,
            transition_width=transition_width, mass_ratio=mass_ratio,
            stiffness_ratio=stiffness_ratio, seed=seed, tolerance=tolerance,
        )
        try:
            for _ in range(warmup_steps):
                warmup.step(dt, preconditioner=preconditioner, line_orientation=orientation)
        except (SolverConvergenceError, ArithmeticError, FloatingPointError, np.linalg.LinAlgError) as error:
            failure = f"warm-up failed: {error}"
            break

        lattice, selected = make_spatial_lattice(
            size, anisotropy_ratio=anisotropy_ratio,
            transition_width=transition_width, mass_ratio=mass_ratio,
            stiffness_ratio=stiffness_ratio, seed=seed, tolerance=tolerance,
        )
        selected_name = ORIENTATION_NAMES[selected]
        completed = 0
        start = time.perf_counter()
        for _ in range(steps):
            try:
                report = lattice.step(
                    dt, preconditioner=preconditioner, line_orientation=orientation
                )
            except (SolverConvergenceError, ArithmeticError, FloatingPointError, np.linalg.LinAlgError) as error:
                if isinstance(error, SolverConvergenceError):
                    max_iterations = max(max_iterations, int(error.result.iterations or 0))
                    max_residual = max(max_residual, float(error.result.relative_residual))
                failure = str(error)
                break
            max_iterations = max(max_iterations, int(report["iterations"]))
            max_residual = max(max_residual, float(report["relative_residual"]))
            max_energy_change = max(max_energy_change, float(report["energy_change"]))
            completed += 1
        elapsed = time.perf_counter() - start
        finite = finite and bool(
            np.all(np.isfinite(lattice.positions))
            and np.all(np.isfinite(lattice.velocities))
        )
        if completed:
            timings.append(elapsed * 1e6 / completed)
        if failure is not None:
            break

    return {
        "grid": f"{size}x{size}",
        "nodes": size * size,
        "degrees_of_freedom": 2 * size * size,
        "anisotropy_ratio": anisotropy_ratio,
        "transition_width": transition_width,
        "mass_ratio": mass_ratio,
        "stiffness_ratio": stiffness_ratio,
        "dt": dt,
        "seed": seed,
        "method": method,
        "globally_selected_line": selected_name if "selected_name" in locals() else None,
        "repeats_completed": len(timings),
        "steps_per_repeat": steps,
        "median_microseconds_per_step": median(timings) if timings else None,
        "max_iterations": max_iterations,
        "max_true_relative_residual": max_residual,
        "max_energy_change": max_energy_change if timings else None,
        "finite": finite,
        "failure": failure,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate global line preconditioners under spatially varying directional stiffness."
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--anisotropy-ratios", type=float, nargs="+", default=[10.0, 100.0])
    parser.add_argument("--transition-widths", type=float, nargs="+", default=[0.0, 0.1, 0.3])
    parser.add_argument("--mass-ratios", type=float, nargs="+", default=[1.0, 5.0])
    parser.add_argument("--stiffness-ratios", type=float, nargs="+", default=[10.0, 100.0])
    parser.add_argument("--dts", type=float, nargs="+", default=[1.0 / 60.0, 1.0 / 30.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729, 1730, 1731])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--output", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.sizes or any(size < 2 for size in args.sizes):
        raise SystemExit("sizes must be at least two")
    if not args.anisotropy_ratios or any(
        not math.isfinite(value) or value < 1.0 for value in args.anisotropy_ratios
    ):
        raise SystemExit("anisotropy ratios must be finite and at least one")
    if not args.transition_widths or any(
        not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in args.transition_widths
    ):
        raise SystemExit("transition widths must be finite and in [0, 1]")
    if not args.mass_ratios or any(
        not math.isfinite(value) or value < 1.0 for value in args.mass_ratios
    ):
        raise SystemExit("mass ratios must be finite and at least one")
    if not args.stiffness_ratios or any(
        not math.isfinite(value) or value < 1.0 for value in args.stiffness_ratios
    ):
        raise SystemExit("stiffness ratios must be finite and at least one")
    if not args.dts or any(not math.isfinite(value) or value <= 0.0 for value in args.dts):
        raise SystemExit("timesteps must be finite and positive")
    if not args.seeds or args.steps < 1 or args.repeats < 1 or args.warmup_steps < 0:
        raise SystemExit("seeds, steps, repeats, or warmup configuration is invalid")
    if not math.isfinite(args.tolerance) or args.tolerance <= 0.0:
        raise SystemExit("tolerance must be finite and positive")

    methods = (
        "none", "jacobi", "block_jacobi",
        "line_jacobi_horizontal",
        "line_jacobi_positive_slope",
        "line_jacobi_negative_slope",
        "multi_line_jacobi",
    )
    results = []
    for configuration in product(
        args.sizes, args.anisotropy_ratios, args.transition_widths,
        args.mass_ratios, args.stiffness_ratios, args.dts, args.seeds,
    ):
        size, anisotropy, width, mass_ratio, stiffness_ratio, dt, seed = configuration
        for method in methods:
            results.append(run_case(
                size, anisotropy_ratio=anisotropy, transition_width=width,
                mass_ratio=mass_ratio, stiffness_ratio=stiffness_ratio,
                dt=dt, seed=seed, steps=args.steps,
                repeats=args.repeats, warmup_steps=args.warmup_steps,
                tolerance=args.tolerance, method=method,
            ))

    output = json.dumps({
        "experiment": "spatially_varying_anisotropy",
        "configuration": vars(args),
        "results": results,
        "interpretation": (
            "The spatial stiffness field is fixed independently of the preconditioner. "
            "Each domain has a different preferred diagonal spring family, with a tanh "
            "transition controlled by transition_width. Global line variants select one "
            "orientation over the entire grid; they are not local or additive multi-line "
            "methods. Compare methods only within identical physical configurations. "
            "True residual, convergence, and failure status take precedence over timing. "
            "The linear lattice does not establish nonlinear shell performance."
        ),
    }, indent=2)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
