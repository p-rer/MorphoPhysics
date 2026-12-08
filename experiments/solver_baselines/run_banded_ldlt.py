from __future__ import annotations

import argparse
from itertools import product
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from .block_banded_ldlt import block_banded_matvec, factor_block_banded_ldlt
from .linear_chain import conjugate_gradient


def make_spd_banded_system(
    block_count: int,
    block_size: int,
    bandwidth: int,
    *,
    condition: float,
    coupling_scale: float,
    seed: int,
) -> np.ndarray:
    """Generate A=L D Lᵀ directly in fixed-band storage, without a dense matrix."""
    if block_count < 2 or block_size < 1:
        raise ValueError("block_count must be at least two and block_size must be positive")
    if bandwidth < 1 or bandwidth >= block_count:
        raise ValueError("bandwidth must be between one and block_count-1")
    if not math.isfinite(condition) or condition < 1.0:
        raise ValueError("condition must be finite and at least one")
    if not math.isfinite(coupling_scale) or coupling_scale < 0.0:
        raise ValueError("coupling_scale must be finite and non-negative")

    rng = np.random.default_rng(seed)
    lower = np.zeros(
        (bandwidth + 1, block_count, block_size, block_size),
        dtype=np.float64,
    )
    diagonal = np.zeros((block_count, block_size, block_size))
    identity = np.eye(block_size)
    lower[0] = identity
    eigenvalues = np.geomspace(1.0, condition, block_size)
    for block in range(block_count):
        orthogonal, _ = np.linalg.qr(rng.normal(size=(block_size, block_size)))
        diagonal[block] = (
            orthogonal @ np.diag(eigenvalues) @ orthogonal.T
        )
        for offset in range(1, min(bandwidth, block_count - 1 - block) + 1):
            lower[offset, block] = rng.normal(
                scale=coupling_scale, size=(block_size, block_size)
            )

    bands = np.zeros_like(lower)
    for row in range(block_count):
        for offset in range(min(bandwidth, block_count - 1 - row) + 1):
            column = row + offset
            start = max(0, row - bandwidth, column - bandwidth)
            block_value = np.zeros((block_size, block_size))
            for previous in range(start, row + 1):
                row_factor = (
                    identity if previous == row
                    else lower[row - previous, previous]
                )
                column_factor = (
                    identity if previous == column
                    else lower[column - previous, previous]
                )
                block_value += (
                    row_factor
                    @ diagonal[previous]
                    @ column_factor.T
                )
            bands[offset, row] = block_value
    return bands


def run_case(
    block_count: int,
    *,
    block_size: int,
    bandwidth: int,
    condition: float,
    coupling_scale: float,
    seed: int,
    rhs_count: int,
    repeats: int,
    warmup: int,
    tolerance: float,
) -> dict[str, object]:
    bands = make_spd_banded_system(
        block_count,
        block_size,
        bandwidth,
        condition=condition,
        coupling_scale=coupling_scale,
        seed=seed,
    )
    matrix_vector = lambda vector: block_banded_matvec(bands, vector)
    rng = np.random.default_rng(seed + 1000)
    right_hand_sides = [
        rng.normal(size=block_count * block_size)
        for _ in range(rhs_count)
    ]

    start = time.perf_counter()
    factor = factor_block_banded_ldlt(bands)
    factorization_microseconds = (time.perf_counter() - start) * 1e6

    pcg_setup_start = time.perf_counter()
    diagonal_inverse = np.linalg.inv(bands[0])
    pcg_preconditioner_setup_microseconds = (
        time.perf_counter() - pcg_setup_start
    ) * 1e6

    def block_jacobi(residual: np.ndarray) -> np.ndarray:
        return np.einsum(
            "nij,nj->ni",
            diagonal_inverse,
            residual.reshape(block_count, block_size),
        ).reshape(-1)

    direct_solve_times: list[float] = []
    pcg_solve_times: list[float] = []
    direct_residuals: list[float] = []
    pcg_residuals: list[float] = []
    pcg_iterations: list[int] = []
    direct_finite = True
    pcg_finite = True

    for _ in range(warmup):
        for rhs in right_hand_sides:
            factor.solve(rhs)
            conjugate_gradient(
                matrix_vector,
                rhs,
                preconditioner_solve=block_jacobi,
                preconditioner_name="block_jacobi",
                tolerance=tolerance,
            )

    for _ in range(repeats):
        for rhs in right_hand_sides:
            start = time.perf_counter()
            direct_solution = factor.solve(rhs)
            direct_solve_times.append((time.perf_counter() - start) * 1e6)
            direct_residual = matrix_vector(direct_solution) - rhs
            direct_relative = float(
                np.linalg.norm(direct_residual) / np.linalg.norm(rhs)
            )
            direct_residuals.append(direct_relative)
            direct_finite = direct_finite and bool(
                np.all(np.isfinite(direct_solution))
                and math.isfinite(direct_relative)
            )

            start = time.perf_counter()
            pcg = conjugate_gradient(
                matrix_vector,
                rhs,
                preconditioner_solve=block_jacobi,
                preconditioner_name="block_jacobi",
                tolerance=tolerance,
            )
            pcg_solve_times.append((time.perf_counter() - start) * 1e6)
            pcg_residuals.append(float(pcg.relative_residual))
            if pcg.iterations is not None:
                pcg_iterations.append(int(pcg.iterations))
            pcg_finite = pcg_finite and bool(
                np.all(np.isfinite(pcg.solution))
                and math.isfinite(pcg.relative_residual)
                and pcg.converged
            )

    direct_median = statistics.median(direct_solve_times)
    pcg_median = statistics.median(pcg_solve_times)
    rhs_total = rhs_count * repeats
    direct_amortized = direct_median + factorization_microseconds / rhs_total
    pcg_amortized = pcg_median + pcg_preconditioner_setup_microseconds / rhs_total
    return {
        "blocks": block_count,
        "block_size": block_size,
        "degrees_of_freedom": block_count * block_size,
        "bandwidth": bandwidth,
        "diagonal_condition_parameter": condition,
        "coupling_scale": coupling_scale,
        "seed": seed,
        "rhs_count_per_repeat": rhs_count,
        "repeats": repeats,
        "warmup": warmup,
        "factorization_microseconds": factorization_microseconds,
        "direct_median_microseconds_per_rhs": direct_median,
        "direct_amortized_microseconds_per_rhs": direct_amortized,
        "pcg_preconditioner_setup_microseconds": pcg_preconditioner_setup_microseconds,
        "pcg_median_microseconds_per_rhs": pcg_median,
        "pcg_amortized_microseconds_per_rhs": pcg_amortized,
        "direct_to_pcg_amortized_time_ratio": direct_amortized / pcg_amortized,
        "pcg_median_iterations": statistics.median(pcg_iterations),
        "direct_max_true_relative_residual": max(direct_residuals),
        "pcg_max_true_relative_residual": max(pcg_residuals),
        "direct_finite": direct_finite,
        "pcg_finite_and_converged": pcg_finite,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare block-banded LDLᵀ with block-Jacobi PCG on rod-like SPD systems."
    )
    parser.add_argument("--blocks", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument("--bandwidths", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--conditions", type=float, nargs="+", default=[10.0, 100.0, 1000.0])
    parser.add_argument("--coupling-scale", type=float, default=0.08)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729, 1730])
    parser.add_argument("--rhs-count", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--output", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.blocks or any(count < 2 for count in args.blocks):
        raise SystemExit("blocks must all be at least two")
    if args.block_size < 1:
        raise SystemExit("block-size must be positive")
    if not args.bandwidths or any(
        width < 1 or width >= max(args.blocks) for width in args.bandwidths
    ):
        raise SystemExit("bandwidths must be positive and smaller than the largest block count")
    if not args.conditions or any(
        not math.isfinite(value) or value < 1.0 for value in args.conditions
    ):
        raise SystemExit("conditions must be finite and at least one")
    if not math.isfinite(args.coupling_scale) or args.coupling_scale < 0.0:
        raise SystemExit("coupling-scale must be finite and non-negative")
    if not args.seeds or args.rhs_count < 1 or args.repeats < 1 or args.warmup < 0:
        raise SystemExit("seed or repeated-RHS configuration is invalid")
    if not math.isfinite(args.tolerance) or args.tolerance <= 0.0:
        raise SystemExit("tolerance must be finite and positive")

    results = []
    for configuration in product(
        args.blocks, args.bandwidths, args.conditions, args.seeds
    ):
        blocks, bandwidth, condition, seed = configuration
        results.append(run_case(
            blocks,
            block_size=args.block_size,
            bandwidth=bandwidth,
            condition=condition,
            coupling_scale=args.coupling_scale,
            seed=seed,
            rhs_count=args.rhs_count,
            repeats=args.repeats,
            warmup=args.warmup,
            tolerance=args.tolerance,
        ))
    output = json.dumps({
        "experiment": "block_banded_ldlt_vs_block_jacobi_pcg",
        "configuration": vars(args),
        "results": results,
        "interpretation": (
            "The test matrices are synthetic SPD banded systems generated from "
            "A=L D L^T with fixed block bandwidth. This is a structural proxy for "
            "a future rod Hessian, not yet an assembled discrete-rod Hessian. "
            "Factorization setup is done once and amortized over repeated RHS solves. "
            "PCG uses the same banded matrix-vector product and block-diagonal "
            "preconditioner. Python timings do not establish C++ performance."
        ),
    }, indent=2)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
