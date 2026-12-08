from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.strand_dynamics.kirchhoff_beam_reference import (
    run_kirchhoff_cantilever_refinement,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare nodal Cosserat cantilever frequencies with the Kirchhoff limit."
    )
    parser.add_argument("--nodes", type=int, nargs="+", default=(5, 9, 17, 33))
    parser.add_argument("--length", type=float, default=1.0)
    parser.add_argument("--radius", type=float, default=0.02)
    parser.add_argument("--density", type=float, default=1000.0)
    parser.add_argument("--young-modulus", type=float, default=1.0e6)
    parser.add_argument("--poisson-ratio", type=float, default=0.3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    study = run_kirchhoff_cantilever_refinement(
        node_counts=tuple(args.nodes),
        length=args.length,
        radius=args.radius,
        density=args.density,
        young_modulus=args.young_modulus,
        poisson_ratio=args.poisson_ratio,
    )
    payload = json.dumps(study, indent=2, sort_keys=True, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
