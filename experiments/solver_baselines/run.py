from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .oscillator import OscillatorBatch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark vectorized independent oscillator batches.")
    parser.add_argument("--count", type=int, default=100_000)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--dt", type=float, default=1.0 / 60.0)
    parser.add_argument("--stiffness", type=float, default=10_000.0)
    parser.add_argument("--output", type=str, default="")
    return parser.parse_args()


def run_method(args: argparse.Namespace, method: str) -> dict[str, float | int | str | bool | None]:
    mass = np.ones(args.count, dtype=np.float64)
    stiffness = np.full(args.count, args.stiffness, dtype=np.float64)
    damping_value = 0.05 * 2.0 * np.sqrt(args.stiffness)
    damping = np.full(args.count, damping_value, dtype=np.float64)
    initial_positions = np.ones(args.count, dtype=np.float64)
    initial_velocities = np.zeros(args.count, dtype=np.float64)
    batch = OscillatorBatch(mass, stiffness, damping, initial_positions, initial_velocities)

    max_residual = None
    max_normalized_residual = None
    max_energy_change = -float("inf")
    start = time.perf_counter()
    for _ in range(args.steps):
        report = batch.step(args.dt, method)
        max_energy_change = max(max_energy_change, float(report["max_energy_change"]))
        if report["max_equation_residual"] is not None:
            max_residual = max(max_residual or 0.0, float(report["max_equation_residual"]))
            max_normalized_residual = max(
                max_normalized_residual or 0.0,
                float(report["max_normalized_equation_residual"]),
            )
    elapsed = time.perf_counter() - start

    accuracy_batch = OscillatorBatch(
        mass,
        stiffness,
        damping,
        initial_positions,
        initial_velocities,
    )
    max_position_error = 0.0
    max_velocity_error = 0.0
    reference_mass = np.ones(1, dtype=np.float64)
    reference_stiffness = np.full(1, args.stiffness, dtype=np.float64)
    reference_damping = np.full(1, damping_value, dtype=np.float64)
    reference = OscillatorBatch(
        reference_mass,
        reference_stiffness,
        reference_damping,
        np.ones(1, dtype=np.float64),
        np.zeros(1, dtype=np.float64),
    )
    for step in range(1, args.steps + 1):
        accuracy_batch.step(args.dt, method)
        reference_x, reference_v = reference.exact_state(
            step * args.dt,
            np.ones(1, dtype=np.float64),
            np.zeros(1, dtype=np.float64),
        )
        max_position_error = max(
            max_position_error,
            float(np.max(np.abs(accuracy_batch.positions - reference_x[0]))),
        )
        max_velocity_error = max(
            max_velocity_error,
            float(np.max(np.abs(accuracy_batch.velocities - reference_v[0]))),
        )

    return {
        "method": method,
        "systems": args.count,
        "steps": args.steps,
        "elapsed_seconds": elapsed,
        "microseconds_per_batch_step": elapsed * 1e6 / args.steps,
        "system_steps_per_second": args.count * args.steps / elapsed if elapsed > 0.0 else None,
        "max_abs_position": float(np.max(np.abs(batch.positions))),
        "max_abs_velocity": float(np.max(np.abs(batch.velocities))),
        "max_trajectory_position_error": max_position_error,
        "max_trajectory_velocity_error": max_velocity_error,
        "max_energy_change_in_step": max_energy_change,
        "max_implicit_equation_residual": max_residual,
        "max_normalized_implicit_equation_residual": max_normalized_residual,
        "finite": bool(np.all(np.isfinite(batch.positions)) and np.all(np.isfinite(batch.velocities))),
    }


def main() -> None:
    args = parse_args()
    if args.count < 1 or args.steps < 1 or not np.isfinite(args.dt) or args.dt <= 0.0:
        raise SystemExit("count and steps must be positive and dt must be finite and positive")
    if not np.isfinite(args.stiffness) or args.stiffness < 0.0:
        raise SystemExit("stiffness must be finite and non-negative")

    result = {
        "configuration": {
            "count": args.count,
            "steps": args.steps,
            "dt": args.dt,
            "stiffness": args.stiffness,
            "damping_ratio": 0.05,
        },
        "results": [
            run_method(args, method)
            for method in ("explicit_euler", "symplectic_euler", "implicit_euler")
        ],
        "note": "NumPy vectorized batching of independent systems; this is not a multithreaded coupled-system solver. Timing excludes the separate analytic-reference replay.",
    }
    output = json.dumps(result, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            file.write(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
