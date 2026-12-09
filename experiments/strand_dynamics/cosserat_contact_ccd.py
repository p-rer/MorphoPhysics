from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Iterable

import numpy as np

from experiments.strand_dynamics.cosserat_contact import closest_points_on_segments


@dataclass(frozen=True)
class SegmentCcdResult:
    """Conservative time-of-contact classification for a moving segment pair."""

    status: str
    time_lower: float
    time_upper: float
    distance_at_evaluation: float | None
    evaluation_time: float | None
    iterations: int
    speed_bound: float


def _validate_motion(
    previous_positions: np.ndarray,
    current_positions: np.ndarray,
    segments: Iterable[tuple[int, int]],
    effective_radius: float,
    time_tolerance: float,
    max_iterations: int,
) -> tuple[np.ndarray, np.ndarray, tuple[tuple[int, int], tuple[int, int]]]:
    previous = np.asarray(previous_positions, dtype=np.float64)
    current = np.asarray(current_positions, dtype=np.float64)
    if (
        previous.ndim != 2
        or previous.shape[1:] != (3,)
        or current.shape != previous.shape
        or not np.all(np.isfinite(previous))
        or not np.all(np.isfinite(current))
    ):
        raise ValueError(
            "previous_positions and current_positions must be finite arrays "
            "with matching shape (node_count, 3)"
        )

    try:
        items = tuple(tuple(segment) for segment in segments)
    except TypeError as error:
        raise ValueError("segments must contain exactly two node-index pairs") from error
    if len(items) != 2 or any(len(segment) != 2 for segment in items):
        raise ValueError("segments must contain exactly two node-index pairs")

    normalized: list[tuple[int, int]] = []
    indices: list[int] = []
    for segment in items:
        pair = []
        for value in segment:
            if (
                not isinstance(value, Integral)
                or isinstance(value, (bool, np.bool_))
            ):
                raise ValueError("segment node indices must be integers")
            index = int(value)
            if index < 0 or index >= len(previous):
                raise ValueError("segment node index is out of range")
            pair.append(index)
            indices.append(index)
        if pair[0] == pair[1]:
            raise ValueError("each segment must reference two distinct nodes")
        normalized.append((pair[0], pair[1]))
    if len(set(indices)) != 4:
        raise ValueError("the two contact segments must have four distinct endpoint nodes")

    if not np.isfinite(effective_radius) or effective_radius < 0.0:
        raise ValueError("effective_radius must be finite and non-negative")
    if (
        not np.isfinite(time_tolerance)
        or time_tolerance <= 0.0
        or time_tolerance > 1.0
    ):
        raise ValueError("time_tolerance must be finite and in (0, 1]")
    if (
        not isinstance(max_iterations, Integral)
        or isinstance(max_iterations, (bool, np.bool_))
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer")

    endpoint_indices = np.asarray(indices, dtype=np.int64).reshape(2, 2)
    for state in (previous, current):
        with np.errstate(over="ignore", invalid="ignore"):
            lengths = state[endpoint_indices[:, 1]] - state[endpoint_indices[:, 0]]
            squared_lengths = np.einsum("ij,ij->i", lengths, lengths)
        if not np.all(np.isfinite(squared_lengths)):
            raise FloatingPointError("segment endpoint separation became non-finite")
        if np.any(squared_lengths <= 1e-24):
            raise ValueError("contact segments must be non-degenerate at both step endpoints")

    return previous, current, (normalized[0], normalized[1])


def _segment_pair_distance(
    positions: np.ndarray,
    first_nodes: tuple[int, int],
    second_nodes: tuple[int, int],
) -> float:
    first, second, _, _ = closest_points_on_segments(
        positions[first_nodes[0]],
        positions[first_nodes[1]],
        positions[second_nodes[0]],
        positions[second_nodes[1]],
    )
    distance = float(np.linalg.norm(first - second))
    if not np.isfinite(distance):
        raise FloatingPointError("segment distance became non-finite")
    return distance


def conservative_advancement_segment_contact(
    previous_positions: np.ndarray,
    current_positions: np.ndarray,
    segments: Iterable[tuple[int, int]],
    effective_radius: float,
    *,
    time_tolerance: float = 1e-6,
    max_iterations: int = 64,
) -> SegmentCcdResult:
    """Conservatively bracket capsule contact under linear endpoint motion.

    Time is normalized to [0, 1]. Each endpoint follows a linear trajectory
    between its previous and current positions. The relative-distance Lipschitz
    bound is the sum of the maximum endpoint speeds on the two segments.

    A returned possible-contact interval is a conservative interval for the
    first time the centerline distance reaches effective_radius. It is not an
    exact time-of-impact root or a contact response. Numerical evaluation that
    encounters a degenerate intermediate segment returns "unresolved" rather
    than declaring the pair separated.
    """
    previous, current, (first_nodes, second_nodes) = _validate_motion(
        previous_positions,
        current_positions,
        segments,
        effective_radius,
        time_tolerance,
        max_iterations,
    )
    with np.errstate(over="ignore", invalid="ignore"):
        displacement = current - previous
    if not np.all(np.isfinite(displacement)):
        raise FloatingPointError("endpoint displacement became non-finite")

    first_speed = float(
        np.max(np.linalg.norm(displacement[np.asarray(first_nodes)], axis=1))
    )
    second_speed = float(
        np.max(np.linalg.norm(displacement[np.asarray(second_nodes)], axis=1))
    )
    speed_bound = first_speed + second_speed
    if not np.isfinite(speed_bound):
        raise FloatingPointError("relative segment speed bound became non-finite")

    def distance_at(time: float) -> float:
        with np.errstate(over="ignore", invalid="ignore"):
            positions = previous + time * displacement
        if not np.all(np.isfinite(positions)):
            raise FloatingPointError("interpolated endpoint positions became non-finite")
        return _segment_pair_distance(positions, first_nodes, second_nodes)

    try:
        distance = distance_at(0.0)
    except (ValueError, FloatingPointError):
        return SegmentCcdResult(
            "unresolved", 0.0, 1.0, None, None, 0, speed_bound
        )

    gap = distance - effective_radius
    time = 0.0
    if gap <= 0.0:
        return SegmentCcdResult(
            "initial_contact", 0.0, 0.0, distance, 0.0, 0, speed_bound
        )

    def no_hit_result(iteration_count: int) -> SegmentCcdResult:
        try:
            final_distance = distance_at(1.0)
        except (ValueError, FloatingPointError):
            return SegmentCcdResult(
                "unresolved", time, 1.0, distance, time, iteration_count, speed_bound
            )
        return SegmentCcdResult(
            "no_hit", 1.0, 1.0, final_distance, 1.0, iteration_count, speed_bound
        )

    if speed_bound == 0.0:
        return no_hit_result(0)

    last_safe_time = 0.0
    iterations = 0
    safety_factor = 0.9

    while True:
        remaining = 1.0 - time
        if remaining <= 0.0:
            return no_hit_result(iterations)

        time_bound = gap / speed_bound
        if not np.isfinite(time_bound):
            return no_hit_result(iterations)
        if time_bound > remaining:
            return no_hit_result(iterations)
        if time_bound <= time_tolerance:
            upper = min(1.0, time + max(time_bound, 0.0))
            return SegmentCcdResult(
                "possible_contact",
                time,
                upper,
                distance,
                time,
                iterations,
                speed_bound,
            )
        if iterations >= max_iterations:
            upper = min(1.0, time + max(time_bound, 0.0))
            return SegmentCcdResult(
                "unresolved",
                time,
                upper,
                distance,
                time,
                iterations,
                speed_bound,
            )

        step = safety_factor * time_bound
        if step <= 0.0 or not np.isfinite(step):
            return SegmentCcdResult(
                "unresolved", time, min(1.0, time + remaining), distance,
                time, iterations, speed_bound
            )

        last_safe_time = time
        time = min(1.0, time + step)
        iterations += 1
        try:
            distance = distance_at(time)
        except (ValueError, FloatingPointError):
            return SegmentCcdResult(
                "unresolved",
                last_safe_time,
                1.0,
                distance,
                last_safe_time,
                iterations,
                speed_bound,
            )

        gap = distance - effective_radius
        if gap <= 0.0:
            status = (
                "possible_contact"
                if time - last_safe_time <= time_tolerance
                else "unresolved"
            )
            return SegmentCcdResult(
                status,
                last_safe_time,
                time,
                distance,
                time,
                iterations,
                speed_bound,
            )
