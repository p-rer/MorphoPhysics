from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.strand_dynamics.cosserat_analytic import (
    analytic_energy_gradient,
    assemble_gauss_newton_hessian,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp


BLOCK_SIZE = 6


def build_cosserat_block_system(node_count: int, seed: int) -> dict[str, np.ndarray | int | float]:
    """Build a pinned-root SPD Gauss-Newton system from the local Cosserat model."""
    if node_count < 2:
        raise ValueError("node_count must be at least 2")
    rng = np.random.default_rng(seed)
    parameter = np.linspace(0.0, 1.0, node_count)
    rest_positions = np.column_stack((
        0.12 * np.cos(1.7 * np.pi * parameter),
        0.09 * np.sin(1.7 * np.pi * parameter),
        0.8 * parameter,
    ))
    rest_rotations = np.broadcast_to(np.eye(3), (node_count, 3, 3)).copy()
    shear_stiffness = np.array((
        (3.0, 0.15, 0.0),
        (0.15, 2.0, 0.08),
        (0.0, 0.08, 1.4),
    ))
    curvature_stiffness = np.array((
        (0.9, 0.04, 0.0),
        (0.04, 0.7, 0.03),
        (0.0, 0.03, 0.6),
    ))
    rod = DiscreteCosseratRod(
        rest_positions,
        rest_rotations,
        shear_stiffness=shear_stiffness,
        curvature_stiffness=curvature_stiffness,
    )
    positions = rest_positions + rng.normal(scale=0.002, size=rest_positions.shape)
    rotations = np.stack([
        so3_exp(rng.normal(scale=0.025, size=3)) @ rest_rotations[index]
        for index in range(node_count)
    ])

    full_hessian = assemble_gauss_newton_hessian(rod, positions, rotations)
    full_gradient = analytic_energy_gradient(rod, positions, rotations)
    free_hessian = full_hessian[BLOCK_SIZE:, BLOCK_SIZE:]
    rhs = -full_gradient[1:].reshape(-1)
    if not np.all(np.isfinite(free_hessian)) or not np.all(np.isfinite(rhs)):
        raise FloatingPointError("non-finite Cosserat Gauss-Newton system")
    if not np.allclose(free_hessian, free_hessian.T, atol=2e-12, rtol=2e-12):
        raise AssertionError("assembled free Hessian is not symmetric")

    free_nodes = node_count - 1
    for row in range(free_nodes):
        for col in range(free_nodes):
            if abs(row - col) > 1:
                block = free_hessian[
                    BLOCK_SIZE * row:BLOCK_SIZE * (row + 1),
                    BLOCK_SIZE * col:BLOCK_SIZE * (col + 1),
                ]
                if not np.allclose(block, 0.0, atol=1e-13, rtol=0.0):
                    raise AssertionError("Cosserat Gauss-Newton matrix is not block tridiagonal")

    np.linalg.cholesky(free_hessian)
    reference_solution = np.linalg.solve(free_hessian, rhs)
    residual = free_hessian @ reference_solution - rhs
    rhs_norm = float(np.linalg.norm(rhs))
    relative_residual = float(np.linalg.norm(residual) / max(rhs_norm, 1e-30))
    if relative_residual > 2e-12:
        raise AssertionError("dense reference solve residual exceeded tolerance")

    diagonal_blocks = np.stack([
        free_hessian[
            BLOCK_SIZE * i:BLOCK_SIZE * (i + 1),
            BLOCK_SIZE * i:BLOCK_SIZE * (i + 1),
        ]
        for i in range(free_nodes)
    ])
    lower_blocks = np.stack([
        free_hessian[
            BLOCK_SIZE * (i + 1):BLOCK_SIZE * (i + 2),
            BLOCK_SIZE * i:BLOCK_SIZE * (i + 1),
        ]
        for i in range(free_nodes - 1)
    ]) if free_nodes > 1 else np.empty((0, BLOCK_SIZE, BLOCK_SIZE))

    return {
        "block_size": BLOCK_SIZE,
        "block_count": free_nodes,
        "diagonal_blocks": diagonal_blocks,
        "lower_blocks": lower_blocks,
        "rhs": rhs,
        "reference_solution": reference_solution,
        "relative_residual": relative_residual,
    }


def write_system(path: Path, system: dict[str, np.ndarray | int | float]) -> None:
    diagonal = np.asarray(system["diagonal_blocks"], dtype=np.float64)
    lower = np.asarray(system["lower_blocks"], dtype=np.float64)
    rhs = np.asarray(system["rhs"], dtype=np.float64)
    reference = np.asarray(system["reference_solution"], dtype=np.float64)
    block_size = int(system["block_size"])
    block_count = int(system["block_count"])
    with path.open("w", encoding="utf-8") as stream:
        stream.write("MORPHO_COSSERAT_BLOCK_SYSTEM 1\n")
        stream.write(f"{block_size} {block_count}\n")
        for block in diagonal:
            stream.write(" ".join(f"{value:.17e}" for value in block.reshape(-1)) + "\n")
        for block in lower:
            stream.write(" ".join(f"{value:.17e}" for value in block.reshape(-1)) + "\n")
        stream.write(" ".join(f"{value:.17e}" for value in rhs) + "\n")
        stream.write(" ".join(f"{value:.17e}" for value in reference) + "\n")


def export_systems(node_counts: list[int], seeds: list[int], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for node_count in node_counts:
        for seed in seeds:
            system = build_cosserat_block_system(node_count, seed)
            path = output_dir / f"cosserat_n{node_count}_seed{seed}.txt"
            write_system(path, system)
            paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Export local Cosserat Gauss-Newton block systems")
    parser.add_argument("--nodes", type=int, nargs="+", default=[5, 8, 12])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729, 1730])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = export_systems(args.nodes, args.seeds, args.output_dir)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
