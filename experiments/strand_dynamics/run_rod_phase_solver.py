from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from experiments.solver_baselines.block_banded_ldlt import (
    block_banded_matvec,
    block_banded_to_dense,
    factor_block_banded_ldlt,
)
from .discrete_rod import DiscreteRod
from .rod_phase_solver import minimize_fixed_geometry_material_phases


def make_rod(vertex_count: int) -> DiscreteRod:
    parameter = np.linspace(0.0, 6.0 * np.pi, vertex_count)
    positions = np.column_stack((
        0.18 * np.cos(parameter),
        0.18 * np.sin(parameter),
        0.025 * parameter,
    ))
    rest_twists = 0.02 * np.sin(np.linspace(0.0, 2.0 * np.pi, vertex_count - 2))
    return DiscreteRod(
        positions,
        initial_twist_angles=rest_twists,
        axial_rigidity=120.0,
        bending_rigidity=(0.8, 1.3),
        torsional_rigidity=0.7,
    )


def run_case(
    vertex_count: int,
    *,
    seed: int,
    repeats: int,
    warmup: int,
    tolerance: float,
) -> dict[str, object]:
    rod = make_rod(vertex_count)
    rng = np.random.default_rng(seed)
    phases = rod.rest_material_phases + rng.normal(
        scale=0.012, size=rod.rest_material_phases.shape
    )
    gradient = rod.elastic_material_phase_gradient(
        material_phases=phases
    )
    diagonal, upper = rod.elastic_material_phase_hessian_bands(
        material_phases=phases
    )
    phase_count = phases.size
    bandwidth = 1 if phase_count > 1 else 0
    bands = np.zeros(
        (bandwidth + 1, phase_count, 1, 1), dtype=np.float64
    )
    bands[0, :, 0, 0] = diagonal
    if bandwidth:
        bands[1, :-1, 0, 0] = upper

    def direct_solve():
        factor = factor_block_banded_ldlt(bands)
        step = factor.solve(-gradient)
        residual = block_banded_matvec(bands, step) + gradient
        return step, float(
            np.linalg.norm(residual)
            / max(np.linalg.norm(gradient), np.finfo(np.float64).tiny)
        )

    def dense_solve():
        dense = block_banded_to_dense(bands)
        step = np.linalg.solve(dense, -gradient)
        residual = dense @ step + gradient
        return step, float(
            np.linalg.norm(residual)
            / max(np.linalg.norm(gradient), np.finfo(np.float64).tiny)
        )

    for _ in range(warmup):
        direct_solve()
        dense_solve()

    direct_times = []
    dense_times = []
    direct_residuals = []
    dense_residuals = []
    relative_step_errors = []
    for _ in range(repeats):
        start = time.perf_counter()
        direct_step, direct_residual = direct_solve()
        direct_times.append((time.perf_counter() - start) * 1e6)

        start = time.perf_counter()
        dense_step, dense_residual = dense_solve()
        dense_times.append((time.perf_counter() - start) * 1e6)

        direct_residuals.append(direct_residual)
        dense_residuals.append(dense_residual)
        relative_step_errors.append(
            float(
                np.linalg.norm(direct_step - dense_step)
                / max(np.linalg.norm(dense_step), np.finfo(np.float64).tiny)
            )
        )

    initial_energy = rod.elastic_energy_from_material_phases(
        material_phases=phases
    )["total"]
    relaxation = minimize_fixed_geometry_material_phases(
        rod,
        rod.rest_positions,
        initial_phases=phases,
        max_iterations=30,
        tolerance=tolerance,
    )

    direct_median = statistics.median(direct_times)
    dense_median = statistics.median(dense_times)
    band_storage = bands.nbytes
    dense_storage = phase_count * phase_count * np.dtype(np.float64).itemsize
    return {
        "vertices": vertex_count,
        "phase_dofs": phase_count,
        "matrix_bandwidth": bandwidth,
        "seed": seed,
        "repeats": repeats,
        "warmup": warmup,
        "direct_ldlt_median_microseconds": direct_median,
        "dense_solve_median_microseconds": dense_median,
        "dense_to_banded_time_ratio": dense_median / direct_median,
        "band_storage_bytes": band_storage,
        "dense_storage_bytes": dense_storage,
        "storage_ratio_dense_to_banded": dense_storage / band_storage,
        "max_banded_true_relative_residual": max(direct_residuals),
        "max_dense_true_relative_residual": max(dense_residuals),
        "max_relative_step_difference": max(relative_step_errors),
        "initial_phase_energy": initial_energy,
        "final_phase_energy": relaxation.final_energy,
        "phase_relaxation_converged": relaxation.converged,
        "phase_relaxation_iterations": relaxation.iterations,
        "final_phase_gradient_norm": relaxation.final_gradient_norm,
        "phase_energy_decreased": relaxation.final_energy <= initial_energy,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare rod material-phase tridiagonal LDLT with dense Newton solves."
    )
    parser.add_argument("--vertices", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729, 1730])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--output", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.vertices or any(count < 3 for count in args.vertices):
        raise SystemExit("vertices must all be at least three")
    if not args.seeds or args.repeats < 1 or args.warmup < 0:
        raise SystemExit("invalid seed or repeat/warm-up configuration")
    if not math.isfinite(args.tolerance) or args.tolerance <= 0.0:
        raise SystemExit("tolerance must be finite and positive")

    results = [
        run_case(
            vertex_count,
            seed=seed,
            repeats=args.repeats,
            warmup=args.warmup,
            tolerance=args.tolerance,
        )
        for vertex_count in args.vertices
        for seed in args.seeds
    ]
    output = json.dumps({
        "experiment": "rod_material_phase_banded_ldlt_vs_dense",
        "configuration": vars(args),
        "results": results,
        "interpretation": (
            "The compared matrix is the exact fixed-geometry material-phase Hessian "
            "of the discrete rod. It is tridiagonal and uses one scalar block per phase. "
            "The banded timing includes LDLT factorization and solve; the dense timing "
            "includes dense matrix construction and solve from the same bands. The "
            "Newton equilibrium subproblem uses Armijo backtracking and rejects "
            "non-SPD Hessians. This does not benchmark the fully coupled position-phase "
            "Hessian or dynamic rod integration."
        ),
    }, indent=2)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
