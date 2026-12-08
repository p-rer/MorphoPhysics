from __future__ import annotations

import argparse
from itertools import product
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from .chebyshev import chebyshev_semi_iteration
from .lattice_2d import TriangularSpringLattice
from .linear_chain import conjugate_gradient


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
    return TriangularSpringLattice(
        size,
        size,
        masses,
        stiffness,
        positions,
        np.zeros_like(positions),
        mass_damping=0.05,
        stiffness_damping=0.001,
        tolerance=tolerance,
    )


def block_jacobi_spectral_bounds(
    lattice: TriangularSpringLattice,
    dt: float,
    *,
    margin: float,
) -> tuple[float, float, float, float]:
    """Return padded exact small-grid bounds of M^{-1/2} A M^{-1/2}."""
    system = lattice.dense_system_matrix(dt)
    blocks = lattice._system_diagonal_blocks(dt)
    inverse_sqrt = np.zeros_like(system)
    for index, block in enumerate(blocks):
        eigenvalues, eigenvectors = np.linalg.eigh(block)
        if not np.all(np.isfinite(eigenvalues)) or np.any(eigenvalues <= 0.0):
            raise ArithmeticError("block-Jacobi diagonal block is not positive definite")
        root = (
            eigenvectors * (1.0 / np.sqrt(eigenvalues))[None, :]
        ) @ eigenvectors.T
        inverse_sqrt[2 * index:2 * index + 2, 2 * index:2 * index + 2] = root

    symmetric_preconditioned = inverse_sqrt @ system @ inverse_sqrt
    spectrum = np.linalg.eigvalsh(symmetric_preconditioned)
    lower_exact = float(spectrum[0])
    upper_exact = float(spectrum[-1])
    if (
        not math.isfinite(lower_exact)
        or not math.isfinite(upper_exact)
        or lower_exact <= 0.0
        or upper_exact < lower_exact
    ):
        raise ArithmeticError("preconditioned reference spectrum is invalid")
    lower = lower_exact * (1.0 - margin)
    upper = upper_exact * (1.0 + margin)
    return lower, upper, lower_exact, upper_exact


def solve_case(
    size: int,
    *,
    mass_ratio: float,
    stiffness_ratio: float,
    anisotropy_ratio: float,
    dt: float,
    seed: int,
    tolerance: float,
    chebyshev_iterations: int,
    repeats: int,
    warmup: int,
    spectral_margin: float,
) -> dict[str, object]:
    lattice = make_lattice(
        size,
        mass_ratio=mass_ratio,
        stiffness_ratio=stiffness_ratio,
        anisotropy_ratio=anisotropy_ratio,
        seed=seed,
        tolerance=tolerance,
    )
    lattice.directional_stiffness = np.array(
        [1.0, anisotropy_ratio, anisotropy_ratio], dtype=np.float64
    )
    lattice.edge_stiffness = lattice.edge_stiffness * lattice.directional_stiffness[
        lattice.edge_orientation
    ]
    # Rebuild cached diagonal blocks after applying the directional stiffness field.
    lattice.stiffness_diagonal_blocks.fill(0.0)
    edge_blocks = lattice.edge_stiffness[:, None, None] * (
        lattice.directions[:, :, None] * lattice.directions[:, None, :]
    )
    np.add.at(lattice.stiffness_diagonal_blocks, lattice.edge_i, edge_blocks)
    np.add.at(lattice.stiffness_diagonal_blocks, lattice.edge_j, edge_blocks)

    bounds = block_jacobi_spectral_bounds(
        lattice, dt, margin=spectral_margin
    )
    lower, upper, lower_exact, upper_exact = bounds
    matvec = lambda vector: lattice._system_matvec(vector, dt)
    preconditioner = lattice._block_jacobi(dt)
    rhs = (
        lattice.masses[:, None] * lattice.velocities
        - dt * lattice.stiffness_matvec(lattice.positions)
    ).reshape(-1)
    system = lattice.dense_system_matrix(dt)
    reference = np.linalg.solve(system, rhs)
    energy_before = lattice.energy()

    def run_pcg():
        return conjugate_gradient(
            matvec,
            rhs,
            preconditioner_solve=preconditioner,
            preconditioner_name="block_jacobi",
            tolerance=tolerance,
        )

    def run_chebyshev():
        return chebyshev_semi_iteration(
            matvec,
            rhs,
            (lower, upper),
            preconditioner_solve=preconditioner,
            preconditioner_name="block_jacobi",
            iterations=chebyshev_iterations,
            tolerance=tolerance,
        )

    solver_results = {}
    for name, solve in (("pcg", run_pcg), ("chebyshev", run_chebyshev)):
        for _ in range(warmup):
            solve()
        samples = []
        result = None
        for _ in range(repeats):
            start = time.perf_counter()
            result = solve()
            samples.append((time.perf_counter() - start) * 1e6)
        assert result is not None
        next_velocity = result.solution.reshape(lattice.node_count, 2)
        next_position = lattice.positions + dt * next_velocity
        next_energy = (
            0.5 * float(np.sum(lattice.masses[:, None] * next_velocity * next_velocity))
            + lattice.stiffness_energy(next_position)
        )
        relative_solution_error = float(
            np.linalg.norm(result.solution - reference)
            / max(float(np.linalg.norm(reference)), np.finfo(np.float64).tiny)
        )
        solver_results[name] = {
            "converged": result.converged,
            "iterations": result.iterations,
            "true_relative_residual": result.relative_residual,
            "relative_solution_error_vs_dense": relative_solution_error,
            "median_microseconds": statistics.median(samples),
            "min_microseconds": min(samples),
            "max_microseconds": max(samples),
            "energy_change": next_energy - energy_before,
            "finite": bool(
                np.all(np.isfinite(result.solution))
                and np.all(np.isfinite(next_position))
                and np.all(np.isfinite(next_velocity))
            ),
        }

    return {
        "grid": f"{size}x{size}",
        "degrees_of_freedom": lattice.degree_of_freedom_count,
        "mass_ratio": mass_ratio,
        "stiffness_ratio": stiffness_ratio,
        "anisotropy_ratio": anisotropy_ratio,
        "dt": dt,
        "seed": seed,
        "spectral_interval": [lower, upper],
        "reference_spectrum": [lower_exact, upper_exact],
        "spectral_interval_margin": spectral_margin,
        "solvers": solver_results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare PCG and block-Jacobi Chebyshev on small implicit triangular lattices."
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--mass-ratios", type=float, nargs="+", default=[1.0, 5.0])
    parser.add_argument("--stiffness-ratios", type=float, nargs="+", default=[10.0])
    parser.add_argument("--anisotropy-ratios", type=float, nargs="+", default=[10.0, 100.0])
    parser.add_argument("--dts", type=float, nargs="+", default=[1.0 / 60.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729, 1730, 1731])
    parser.add_argument("--chebyshev-iterations", type=int, default=80)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--spectral-margin", type=float, default=0.1)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--output", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.sizes or any(size < 2 for size in args.sizes):
        raise SystemExit("sizes must all be at least two")
    for name, values, lower, strict in (
        ("mass ratios", args.mass_ratios, 1.0, False),
        ("stiffness ratios", args.stiffness_ratios, 1.0, False),
        ("anisotropy ratios", args.anisotropy_ratios, 1.0, False),
        ("timesteps", args.dts, 0.0, True),
    ):
        if not values or any(
            not math.isfinite(value) or (value <= lower if strict else value < lower)
            for value in values
        ):
            raise SystemExit(f"{name} contain invalid values")
    if not args.seeds or args.chebyshev_iterations < 1 or args.repeats < 1 or args.warmup < 0:
        raise SystemExit("seed or iteration/repeat/warmup configuration is invalid")
    if not 0.0 <= args.spectral_margin < 1.0:
        raise SystemExit("spectral-margin must be in [0, 1)")
    if not math.isfinite(args.tolerance) or args.tolerance <= 0.0:
        raise SystemExit("tolerance must be finite and positive")

    results = []
    for configuration in product(
        args.sizes,
        args.mass_ratios,
        args.stiffness_ratios,
        args.anisotropy_ratios,
        args.dts,
        args.seeds,
    ):
        size, mass_ratio, stiffness_ratio, anisotropy, dt, seed = configuration
        results.append(solve_case(
            size,
            mass_ratio=mass_ratio,
            stiffness_ratio=stiffness_ratio,
            anisotropy_ratio=anisotropy,
            dt=dt,
            seed=seed,
            tolerance=args.tolerance,
            chebyshev_iterations=args.chebyshev_iterations,
            repeats=args.repeats,
            warmup=args.warmup,
            spectral_margin=args.spectral_margin,
        ))

    output = json.dumps({
        "experiment": "block_jacobi_chebyshev_vs_pcg",
        "configuration": vars(args),
        "results": results,
        "interpretation": (
            "Spectral bounds are computed from a dense symmetric similarity transform "
            "only for small reference systems, then padded by spectral_margin. This is "
            "not a scalable bound estimator. PCG stops by recomputed residual; Chebyshev "
            "uses a fixed iteration budget and checks the true residual only after the "
            "budget. Timings are Python measurements and do not model GPU synchronization "
            "or establish C++ performance."
        ),
    }, indent=2)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
