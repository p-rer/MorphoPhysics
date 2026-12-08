from __future__ import annotations

import argparse
from itertools import product
import json

from .run_lattice_2d import run_case


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep mass contrast, stiffness contrast, anisotropy, timestep, and grid size."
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
    parser.add_argument("--seed", type=int, default=1729)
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
    if any(value < 1.0 for value in args.mass_ratios + args.stiffness_ratios):
        raise SystemExit("mass and stiffness ratios must be at least one")
    if not args.dts or any(value <= 0.0 for value in args.dts):
        raise SystemExit("all timesteps must be positive")
    if any(value <= 0.0 for case in directional_cases for value in case):
        raise SystemExit("directional stiffness factors must be positive")
    if args.stiffness <= 0.0 or args.steps < 1 or args.repeats < 1 or args.warmup_steps < 0:
        raise SystemExit("stiffness, steps, and repeats must be positive; warmup steps cannot be negative")
    if args.tolerance <= 0.0:
        raise SystemExit("tolerance must be positive")

    results = []
    for size, mass_ratio, stiffness_ratio, directional, dt in product(
        args.sizes,
        args.mass_ratios,
        args.stiffness_ratios,
        directional_cases,
        args.dts,
    ):
        configuration = argparse.Namespace(
            stiffness=args.stiffness,
            mass_ratio=mass_ratio,
            stiffness_ratio=stiffness_ratio,
            directional_ratios=tuple(directional),
            heterogeneity_pattern="permuted",
            seed=args.seed,
            steps=args.steps,
            repeats=args.repeats,
            warmup_steps=args.warmup_steps,
            dt=dt,
            tolerance=args.tolerance,
        )
        for preconditioner in ("none", "jacobi", "block_jacobi"):
            result = run_case(size, configuration, preconditioner)
            result.update({
                "mass_ratio": mass_ratio,
                "stiffness_ratio": stiffness_ratio,
                "directional_ratios": list(directional),
                "dt": dt,
                "heterogeneity_pattern": "permuted",
                "seed": args.seed,
            })
            results.append(result)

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
                "seed": args.seed,
            },
            "results": results,
            "interpretation": (
                "Compare preconditioners only within identical physical configurations. "
                "Timing is environment-dependent; iteration counts and true residuals are "
                "the primary solver diagnostics. Permuted heterogeneity avoids systematic "
                "correlation with node and edge enumeration, but each seed is one realization "
                "rather than an ensemble estimate."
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
