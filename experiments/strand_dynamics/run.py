from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .strand import XPBDStrand


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the XPBD strand baseline and export particle positions.")
    parser.add_argument("--points", type=int, default=24)
    parser.add_argument("--length", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=1.0 / 60.0)
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--stretch-compliance", type=float, default=1e-8)
    parser.add_argument("--bend-compliance", type=float, default=1e-3)
    parser.add_argument("--damping", type=float, default=0.2)
    parser.add_argument("--initial-lateral-velocity", type=float, default=0.6)
    parser.add_argument("--output", type=Path, default=Path("build/strand.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.points < 3 or not np.isfinite(args.length) or args.length <= 0.0 or args.frames < 1:
        raise SystemExit("points must be >= 3; length must be finite and positive; frames must be >= 1")
    if not np.isfinite(args.dt) or args.dt <= 0.0 or args.substeps < 1 or args.iterations < 1:
        raise SystemExit("dt, substeps, and iterations must be positive")

    positions = np.zeros((args.points, 3), dtype=np.float64)
    positions[:, 1] = -np.linspace(0.0, args.length, args.points)
    inverse_masses = np.ones(args.points, dtype=np.float64)
    inverse_masses[0] = 0.0
    initial_velocities = np.zeros_like(positions)
    initial_velocities[:, 0] = np.linspace(0.0, args.initial_lateral_velocity, args.points)

    strand = XPBDStrand(
        positions,
        inverse_masses,
        initial_velocities=initial_velocities,
        initial_dt=args.dt / args.substeps,
        stretch_compliance=args.stretch_compliance,
        bend_compliance=args.bend_compliance,
        damping=args.damping,
    )

    snapshots = [strand.positions.copy()]
    start = time.perf_counter()
    for _ in range(args.frames):
        strand.step(args.dt, substeps=args.substeps, iterations=args.iterations)
        snapshots.append(strand.positions.copy())
    elapsed = time.perf_counter() - start

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "time_s", "particle", "x", "y", "z"))
        for frame, snapshot in enumerate(snapshots):
            for particle, point in enumerate(snapshot):
                writer.writerow((frame, frame * args.dt, particle, *point))

    result = {
        "frames": args.frames,
        "particles": args.points,
        "simulation_seconds": elapsed,
        "simulated_steps_per_second": args.frames / elapsed if elapsed > 0.0 else None,
        "milliseconds_per_step": elapsed * 1000.0 / args.frames,
        **strand.constraint_errors(),
        "output": str(args.output),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
