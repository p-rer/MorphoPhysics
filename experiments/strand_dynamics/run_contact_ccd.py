from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from experiments.strand_dynamics.cosserat_contact import closest_points_on_segments
from experiments.strand_dynamics.cosserat_contact_ccd import (
    conservative_advancement_segment_contact,
)


def _scenarios() -> tuple[dict[str, object], ...]:
    crossing_previous = np.array([
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, -0.1, -1.0],
        [0.0, 0.1, -1.0],
    ])
    crossing_current = crossing_previous.copy()
    crossing_current[2:, 2] = 1.0

    near_miss = np.array([
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-0.5, 0.08, 0.08],
        [0.5, 0.08, 0.08],
    ])
    initial_overlap = np.array([
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-0.5, 0.08, 0.0],
        [0.5, 0.08, 0.0],
    ])
    return (
        {
            "name": "fast_midstep_crossing",
            "previous": crossing_previous,
            "current": crossing_current,
            "effective_radius": 0.02,
        },
        {
            "name": "stationary_aabb_false_positive",
            "previous": near_miss,
            "current": near_miss.copy(),
            "effective_radius": 0.1,
        },
        {
            "name": "initial_overlap",
            "previous": initial_overlap,
            "current": initial_overlap.copy(),
            "effective_radius": 0.1,
        },
    )


def _measure(scenario: dict[str, object], repeats: int) -> dict[str, object]:
    previous = np.asarray(scenario["previous"], dtype=np.float64)
    current = np.asarray(scenario["current"], dtype=np.float64)
    radius = float(scenario["effective_radius"])
    segments = ((0, 1), (2, 3))

    point_a, point_b, _, _ = closest_points_on_segments(
        current[0], current[1], current[2], current[3]
    )
    endpoint_distance = float(np.linalg.norm(point_a - point_b))
    discrete_endpoint_hit = endpoint_distance <= radius

    def run():
        return conservative_advancement_segment_contact(
            previous, current, segments, radius, time_tolerance=1e-6
        )

    run()
    samples = []
    result = None
    for _ in range(repeats):
        start = perf_counter()
        result = run()
        samples.append(perf_counter() - start)
    if result is None:
        raise RuntimeError("CCD benchmark produced no result")

    return {
        "name": scenario["name"],
        "effective_radius": radius,
        "endpoint_distance": endpoint_distance,
        "endpoint_discrete_hit": discrete_endpoint_hit,
        "ccd_status": result.status,
        "evaluation_time": result.evaluation_time,
        "minimum_remaining_time_to_contact": result.minimum_remaining_time_to_contact,
        "earliest_possible_contact_time": (
            result.evaluation_time + result.minimum_remaining_time_to_contact
        ),
        "distance_at_evaluation": result.distance_at_evaluation,
        "iterations": result.iterations,
        "relative_speed_bound": result.speed_bound,
        "median_runtime_s": median(samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run deterministic conservative-advancement contact scenarios"
    )
    parser.add_argument("--repeats", type=int, default=101)
    parser.add_argument(
        "--output", type=Path, default=Path("build/contact-ccd.json")
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    results = [_measure(scenario, args.repeats) for scenario in _scenarios()]
    payload = {
        "time_parameter": "normalized linear endpoint motion in [0, 1]",
        "method": "conservative advancement with endpoint-speed Lipschitz bound",
        "time_tolerance": 1e-6,
        "repeats": args.repeats,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
