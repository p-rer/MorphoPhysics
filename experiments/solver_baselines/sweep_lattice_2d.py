from __future__ import annotations

import argparse
from itertools import product
import json
import math
from statistics import median

from .run_lattice_2d import run_case


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep mass contrast, stiffness contrast, anisotropy, timestep, grid size, and random realizations."
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[8, 16, 24])
    parser.add_argument("--mass-ratios", type=float, nargs="+", default=[1.0, 10.0, 100.0])
    parser.add_argument("--stiffness-ratios", type=float, nargs="+", default=[1.0, 10.0, 100.0])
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
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729, 1730, 1731])
    parser.add_argument("--output", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    directional_cases = args.directional_cases or [
        (1.0, 1.0, 1.0),
        (1.0, 10.0, 10.0),
        (1.0, 10.0, 100.0),
    ]
    if not args.sizes or any(size < 2 for size in args.sizes):
        raise SystemExit("all grid sizes must be at least two")
    if not args.mass_ratios or any(not math.isfinite(value) or value < 1.0 for value in args.mass_ratios):
        raise SystemExit("mass ratios must be finite and at least one")
    if not args.stiffness_ratios or any(
        not math.isfinite(value) or value < 1.0 for value in args.stiffness_ratios
    ):
        raise SystemExit("stiffness ratios must be finite and at least one")
    if not args.dts or any(not math.isfinite(value) or value <= 0.0 for value in args.dts):
        raise SystemExit("all timesteps must be finite and positive")
    if any(
        not math.isfinite(value) or value <= 0.0
        for case in directional_cases for value in case
    ):
        raise SystemExit("directional stiffness factors must be finite and positive")
    if not math.isfinite(args.stiffness) or args.stiffness <= 0.0:
        raise SystemExit("stiffness must be finite and positive")
    if args.steps < 1 or args.repeats < 1 or args.warmup_steps < 0:
        raise SystemExit("steps and repeats must be positive; warmup steps cannot be negative")
    if not math.isfinite(args.tolerance) or args.tolerance <= 0.0:
        raise SystemExit("tolerance must be finite and positive")
    if not args.seeds:
        raise SystemExit("at least one random seed is required")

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
            steps=args.steps,
            repeats=args.repeats,
            warmup_steps=args.warmup_steps,
            dt=dt,
            tolerance=args.tolerance,
        )
        for preconditioner in ("none", "jacobi", "block_jacobi", "line_jacobi"):
            result = run_case(size, configuration, preconditioner)
            result.update({
                "mass_ratio": mass_ratio,
                "stiffness_ratio": stiffness_ratio,
                "directional_ratios": list(directional),
                "dt": dt,
                "heterogeneity_pattern": "permuted",
                "seed": seed,
            })
            results.append(result)

    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for result in results:
        key = (
            result["grid"],
            result["mass_ratio"],
            result["stiffness_ratio"],
            tuple(result["directional_ratios"]),
            result["dt"],
            result["preconditioner"],
        )
        groups.setdefault(key, []).append(result)
    aggregates = []
    for key, samples in groups.items():
        iterations = [int(item["max_iterations"]) for item in samples]
        timings = [
            float(item["median_microseconds_per_step"])
            for item in samples
            if item["median_microseconds_per_step"] is not None
        ]
        aggregates.append({
            "grid": key[0],
            "mass_ratio": key[1],
            "stiffness_ratio": key[2],
            "directional_ratios": list(key[3]),
            "dt": key[4],
            "preconditioner": key[5],
            "preconditioner_details": sorted({str(item["preconditioner_detail"]) for item in samples}),
            "seed_count": len(samples),
            "min_max_iterations": min(iterations),
            "median_max_iterations": median(iterations),
            "max_max_iterations": max(iterations),
            "median_microseconds_per_step": median(timings) if timings else None,
            "failure_count": sum(item["failure"] is not None for item in samples),
            "all_finite": all(bool(item["finite"]) for item in samples),
        })

    output = json.dumps(
        {
            "sweep": {
                "sizes": args.sizes,
                "mass_ratios": args.mass_ratios,
                "stiffness_ratios": args.stiffness_ratios,
                "directional_cases": directional_cases,
                "dts": args.dts,
                "stiffness": args.stiffness,
                "steps": args.steps,
                "repeats": args.repeats,
                "warmup_steps": args.warmup_steps,
                "tolerance": args.tolerance,
                "seeds": args.seeds,
            },
            "results": results,
            "aggregates": aggregates,
            "interpretation": (
                "Compare preconditioners only within identical physical configurations. "
                "Timing is environment-dependent; iteration counts and true residuals are "
                "the primary solver diagnostics. Line-Jacobi selects the directional spring "
                "family with the largest stiffness multiplier. Each seed defines one "
                "independently permuted mass/stiffness realization. Aggregates summarize "
                "the sampled realizations and are not population-level statistical guarantees."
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
