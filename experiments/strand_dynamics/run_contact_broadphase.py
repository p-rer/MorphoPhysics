from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from experiments.strand_dynamics.contact_broadphase import (
    brute_force_aabb_candidates,
    segment_aabbs,
    spatial_hash_aabb_candidates,
    sweep_and_prune_aabb_candidates,
)

DISTRIBUTIONS = ("uniform", "clustered", "x_projection_dense", "nonuniform")


def _scene(
    segment_count: int,
    seed: int,
    distribution: str = "uniform",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[tuple[int, int], ...]]:
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"unsupported distribution: {distribution}")

    rng = np.random.default_rng(seed)
    if distribution == "uniform":
        centers = rng.uniform(-2.5, 2.5, size=(segment_count, 3))
        movement_scale = 0.12
    elif distribution == "clustered":
        cluster_centers = rng.uniform(-2.2, 2.2, size=(4, 3))
        assignments = rng.integers(0, len(cluster_centers), size=segment_count)
        centers = cluster_centers[assignments] + rng.normal(
            scale=0.18, size=(segment_count, 3)
        )
        movement_scale = 0.08
    elif distribution == "x_projection_dense":
        centers = np.column_stack((
            rng.uniform(-0.12, 0.12, size=segment_count),
            rng.uniform(-4.0, 4.0, size=segment_count),
            rng.uniform(-4.0, 4.0, size=segment_count),
        ))
        movement_scale = 0.08
    else:
        centers = rng.uniform(-3.0, 3.0, size=(segment_count, 3))
        movement_scale = 0.25

    directions = rng.normal(size=(segment_count, 3))
    if distribution == "x_projection_dense":
        directions[:, 0] = rng.normal(scale=0.02, size=segment_count)
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths <= 1e-12):
        raise RuntimeError("random segment direction became degenerate")
    directions /= lengths[:, None]

    if distribution == "nonuniform":
        half_lengths = np.exp(
            rng.uniform(np.log(0.025), np.log(2.0), size=segment_count)
        )
        radii = np.exp(
            rng.uniform(np.log(0.004), np.log(0.4), size=segment_count)
        )
    else:
        half_lengths = rng.uniform(0.025, 0.25, size=segment_count)
        radii = rng.uniform(0.015, 0.06, size=segment_count)

    positions = np.empty((2 * segment_count, 3), dtype=np.float64)
    positions[0::2] = centers - half_lengths[:, None] * directions
    positions[1::2] = centers + half_lengths[:, None] * directions
    previous = positions + rng.normal(scale=movement_scale, size=positions.shape)
    segments = tuple((2 * index, 2 * index + 1) for index in range(segment_count))
    return positions, previous, radii, segments


def _measure(function, repeats: int) -> tuple[float, tuple[tuple[int, int], ...]]:
    function()
    samples = []
    result = ()
    for _ in range(repeats):
        start = perf_counter()
        result = function()
        samples.append(perf_counter() - start)
    return median(samples), result


def run_case(
    segment_count: int,
    *,
    seed: int,
    distribution: str,
    cell_sizes: tuple[float, ...],
    repeats: int,
    max_cells_per_primitive: int,
) -> dict[str, object]:
    positions, previous, radii, segments = _scene(
        segment_count, seed, distribution
    )
    lower, upper = segment_aabbs(
        positions, segments, radii, previous_positions=previous, skin=0.02
    )
    brute_time, oracle = _measure(
        lambda: brute_force_aabb_candidates(lower, upper), repeats
    )
    sweep_time, sweep_candidates = _measure(
        lambda: sweep_and_prune_aabb_candidates(lower, upper), repeats
    )
    if sweep_candidates != oracle:
        raise RuntimeError(
            "sweep-and-prune candidates differ from the brute-force AABB oracle"
        )

    cell_size_results = []
    possible_pairs = segment_count * (segment_count - 1) // 2
    for cell_size in cell_sizes:
        hash_time, candidates = _measure(
            lambda: spatial_hash_aabb_candidates(
                lower,
                upper,
                cell_size,
                max_cells_per_primitive=max_cells_per_primitive,
            ),
            repeats,
        )
        if candidates != oracle:
            raise RuntimeError(
                "spatial-hash candidates differ from the brute-force AABB oracle"
            )
        cell_size_results.append({
            "cell_size": cell_size,
            "aabb_candidates": len(candidates),
            "candidate_fraction": (
                len(candidates) / possible_pairs if possible_pairs else 0.0
            ),
            "spatial_hash_median_s": hash_time,
            "speed_ratio_brute_over_hash": (
                brute_time / hash_time if hash_time > 0.0 else 0.0
            ),
        })

    return {
        "distribution": distribution,
        "segments": segment_count,
        "possible_pairs": possible_pairs,
        "aabb_candidates": len(oracle),
        "candidate_fraction": (
            len(oracle) / possible_pairs if possible_pairs else 0.0
        ),
        "brute_force_median_s": brute_time,
        "sweep_and_prune_median_s": sweep_time,
        "sweep_and_prune_speed_ratio_brute_over_sweep": (
            brute_time / sweep_time if sweep_time > 0.0 else 0.0
        ),
        "cell_size_sweep": cell_size_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare AABB broad-phase methods under uniform, clustered, "
            "x-projection-dense, and nonuniform segment distributions"
        )
    )
    parser.add_argument("--counts", nargs="+", type=int, default=[64, 256, 512])
    parser.add_argument(
        "--distributions", nargs="+", choices=DISTRIBUTIONS,
        default=list(DISTRIBUTIONS)
    )
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--cell-sizes", nargs="+", type=float, default=[0.25, 0.5, 1.0, 2.0]
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-cells-per-primitive", type=int, default=4096)
    parser.add_argument(
        "--output", type=Path, default=Path("build/contact-broadphase.json")
    )
    args = parser.parse_args()

    if not args.counts or any(count < 0 for count in args.counts):
        parser.error("--counts must contain non-negative integers")
    if not args.distributions:
        parser.error("--distributions must contain at least one distribution")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if any(not np.isfinite(value) or value <= 0.0 for value in args.cell_sizes):
        parser.error("--cell-sizes must contain finite positive values")
    if args.max_cells_per_primitive < 1:
        parser.error("--max-cells-per-primitive must be positive")

    results = [
        run_case(
            count,
            seed=args.seed,
            distribution=distribution,
            cell_sizes=tuple(args.cell_sizes),
            repeats=args.repeats,
            max_cells_per_primitive=args.max_cells_per_primitive,
        )
        for distribution in args.distributions
        for count in args.counts
    ]
    payload = {
        "seed": args.seed,
        "distributions": args.distributions,
        "cell_sizes": args.cell_sizes,
        "repeats": args.repeats,
        "oracle": "closed swept-AABB overlap by exhaustive pair enumeration",
        "timing": "median after one warm-up call; same bounds for all methods",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
