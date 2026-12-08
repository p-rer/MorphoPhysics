from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.solver_baselines.block_banded_ldlt import (
    block_banded_to_dense,
)
from .run_rod_phase_solver import make_rod


def write_vector(path: Path, values: np.ndarray) -> None:
    path.write_text(
        " ".join(format(float(value), ".17g") for value in values) + "\n",
        encoding="utf-8",
    )


def export_case(output_dir: Path, vertex_count: int, seed: int) -> Path:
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
    bands = np.zeros((2, phases.size, 1, 1), dtype=np.float64)
    bands[0, :, 0, 0] = diagonal
    bands[1, :-1, 0, 0] = upper
    rhs = -gradient
    dense_reference = np.linalg.solve(
        block_banded_to_dense(bands), rhs
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"rod_phase_n{vertex_count}_seed{seed}.txt"
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"{phases.size}\n")
        for values in (diagonal, upper, rhs, dense_reference):
            stream.write(
                " ".join(format(float(value), ".17g") for value in values)
                + "\n"
            )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export actual rod phase Hessian systems for native C++ validation."
    )
    parser.add_argument("--vertices", type=int, nargs="+", default=[32, 64, 128, 256, 512, 1024])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729, 1730])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.vertices or any(value < 3 for value in args.vertices):
        raise SystemExit("all vertex counts must be at least three")
    if not args.seeds:
        raise SystemExit("at least one seed is required")

    for vertex_count in args.vertices:
        for seed in args.seeds:
            print(export_case(args.output, vertex_count, seed))


if __name__ == "__main__":
    main()
