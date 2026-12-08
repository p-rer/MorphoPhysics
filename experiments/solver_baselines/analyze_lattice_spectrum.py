from __future__ import annotations

import argparse
from itertools import product
import json
import math

import numpy as np

from .run_lattice_2d import make_lattice


def preconditioned_spectrum(
    matrix: np.ndarray,
    node_count: int,
    preconditioner: str,
) -> dict[str, float]:
    size = matrix.shape[0]
    if matrix.shape != (size, size) or size != 2 * node_count:
        raise ValueError("matrix must be square with two degrees of freedom per node")
    if preconditioner == "none":
        factor = np.eye(size, dtype=np.float64)
    elif preconditioner == "jacobi":
        diagonal = np.diag(matrix)
        if np.any(diagonal <= 0.0):
            raise ArithmeticError("Jacobi diagonal must be positive")
        factor = np.diag(np.sqrt(diagonal))
    elif preconditioner == "block_jacobi":
        factor = np.zeros_like(matrix)
        for node in range(node_count):
            block = matrix[2 * node:2 * node + 2, 2 * node:2 * node + 2]
            factor[2 * node:2 * node + 2, 2 * node:2 * node + 2] = np.linalg.cholesky(block)
    else:
        raise ValueError("preconditioner must be none, jacobi, or block_jacobi")

    inverse_factor = np.linalg.solve(factor, np.eye(size, dtype=np.float64))
    transformed = inverse_factor @ matrix @ inverse_factor.T
    symmetry_error = float(
        np.linalg.norm(transformed - transformed.T)
        / max(float(np.linalg.norm(transformed)), np.finfo(np.float64).tiny)
    )
    transformed = 0.5 * (transformed + transformed.T)
    eigenvalues = np.linalg.eigvalsh(transformed)
    minimum = float(eigenvalues[0])
    maximum = float(eigenvalues[-1])
    if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum <= 0.0:
        raise ArithmeticError("preconditioned system is not numerically positive definite")
    return {
        "minimum_eigenvalue": minimum,
        "maximum_eigenvalue": maximum,
        "condition_number": maximum / minimum,
        "relative_symmetry_error": symmetry_error,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure exact dense spectral condition numbers for 2D lattice preconditioners."
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--mass-ratios", type=float, nargs="+", default=[1.0, 5.0])
    parser.add_argument("--stiffness-ratios", type=float, nargs="+", default=[1.0, 10.0])
    parser.add_argument(
        "--directional-cases",
        type=float,
        nargs=3,
        action="append",
        default=None,
        metavar=("HORIZONTAL", "POSITIVE", "NEGATIVE"),
    )
    parser.add_argument("--dts", type=float, nargs="+", default=[1.0 / 120.0, 1.0 / 60.0, 1.0 / 30.0])
    parser.add_argument("--stiffness", type=float, default=1000.0)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729])
    parser.add_argument("--output", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    directional_cases = args.directional_cases or [
        (1.0, 1.0, 1.0),
        (1.0, 10.0, 100.0),
    ]
    if not args.sizes or any(size < 2 for size in args.sizes):
        raise SystemExit("all grid sizes must be at least two")
    if not args.mass_ratios or any(not math.isfinite(x) or x < 1.0 for x in args.mass_ratios):
        raise SystemExit("mass ratios must be finite and at least one")
    if not args.stiffness_ratios or any(
        not math.isfinite(x) or x < 1.0 for x in args.stiffness_ratios
    ):
        raise SystemExit("stiffness ratios must be finite and at least one")
    if not args.dts or any(not math.isfinite(x) or x <= 0.0 for x in args.dts):
        raise SystemExit("timesteps must be finite and positive")
    if any(not math.isfinite(x) or x <= 0.0 for case in directional_cases for x in case):
        raise SystemExit("directional factors must be finite and positive")
    if not math.isfinite(args.stiffness) or args.stiffness <= 0.0:
        raise SystemExit("stiffness must be finite and positive")
    if not math.isfinite(args.tolerance) or args.tolerance <= 0.0:
        raise SystemExit("tolerance must be finite and positive")
    if not args.seeds:
        raise SystemExit("at least one seed is required")

    results = []
    for size, mass_ratio, stiffness_ratio, directional, dt, seed in product(
        args.sizes,
        args.mass_ratios,
        args.stiffness_ratios,
        directional_cases,
        args.dts,
        args.seeds,
    ):
        configuration = argparse.Namespace(
            stiffness=args.stiffness,
            mass_ratio=mass_ratio,
            stiffness_ratio=stiffness_ratio,
            directional_ratios=tuple(directional),
            heterogeneity_pattern="permuted",
            seed=seed,
            tolerance=args.tolerance,
        )
        lattice = make_lattice(size, configuration)
        matrix = lattice.dense_system_matrix(dt)
        raw_eigenvalues = np.linalg.eigvalsh(matrix)
        raw_minimum = float(raw_eigenvalues[0])
        raw_maximum = float(raw_eigenvalues[-1])
        if raw_minimum <= 0.0 or not np.all(np.isfinite(raw_eigenvalues)):
            raise ArithmeticError("implicit system matrix is not numerically positive definite")
        for preconditioner in ("none", "jacobi", "block_jacobi"):
            spectrum = preconditioned_spectrum(
                matrix,
                lattice.node_count,
                preconditioner,
            )
            results.append({
                "grid": f"{size}x{size}",
                "mass_ratio": mass_ratio,
                "stiffness_ratio": stiffness_ratio,
                "directional_ratios": list(directional),
                "dt": dt,
                "seed": seed,
                "preconditioner": preconditioner,
                "raw_condition_number": raw_maximum / raw_minimum,
                **spectrum,
            })

    output = json.dumps(
        {
            "configuration": {
                "sizes": args.sizes,
                "mass_ratios": args.mass_ratios,
                "stiffness_ratios": args.stiffness_ratios,
                "directional_cases": directional_cases,
                "dts": args.dts,
                "stiffness": args.stiffness,
                "tolerance": args.tolerance,
                "seeds": args.seeds,
            },
            "results": results,
            "interpretation": (
                "These are exact dense eigenvalue diagnostics for the finite-dimensional "
                "linearized lattice matrix and its symmetric preconditioned forms. They "
                "describe spectral conditioning, not a direct bound on finite-precision "
                "CG iterations or runtime. The production benchmark remains matrix-free."
            ),
        },
        indent=2,
    )
    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            file.write(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
