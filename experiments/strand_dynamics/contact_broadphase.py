from __future__ import annotations

from itertools import combinations, product
from math import floor
from numbers import Integral
from typing import Iterable

import numpy as np


def _finite_positions(value: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite array with shape (node_count, 3)")
    return result


def _segment_indices(
    segments: Iterable[tuple[int, int]], node_count: int
) -> np.ndarray:
    try:
        items = tuple(tuple(segment) for segment in segments)
    except TypeError as error:
        raise ValueError("segments must be an iterable of two-node index pairs") from error

    result = np.empty((len(items), 2), dtype=np.int64)
    for index, segment in enumerate(items):
        if len(segment) != 2:
            raise ValueError("each segment must contain exactly two node indices")
        first, second = segment
        if (
            not isinstance(first, Integral)
            or isinstance(first, (bool, np.bool_))
            or not isinstance(second, Integral)
            or isinstance(second, (bool, np.bool_))
        ):
            raise ValueError("segment node indices must be integers")
        if first < 0 or second < 0 or first >= node_count or second >= node_count:
            raise ValueError("segment node index is out of range")
        if first == second:
            raise ValueError("a segment must reference two distinct nodes")
        result[index] = (int(first), int(second))
    return result


def segment_aabbs(
    positions: np.ndarray,
    segments: Iterable[tuple[int, int]],
    radii: float | np.ndarray,
    *,
    previous_positions: np.ndarray | None = None,
    skin: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build conservative (optionally swept) AABBs for capsule-like segments.

    When previous_positions is supplied, each bound encloses both endpoint
    configurations. Under linear endpoint interpolation, this also encloses the
    complete swept segment for the time interval. Radii may be one radius
    shared by every segment or one non-negative radius per segment.
    """
    points = _finite_positions(positions, "positions")
    indices = _segment_indices(segments, len(points))
    if previous_positions is None:
        previous = points
    else:
        previous = _finite_positions(previous_positions, "previous_positions")
        if previous.shape != points.shape:
            raise ValueError("previous_positions must have the same shape as positions")

    radius_values = np.asarray(radii, dtype=np.float64)
    if radius_values.ndim == 0:
        radius_values = np.full(len(indices), float(radius_values), dtype=np.float64)
    elif radius_values.shape != (len(indices),):
        raise ValueError("radii must be a scalar or have one value per segment")
    if not np.all(np.isfinite(radius_values)) or np.any(radius_values < 0.0):
        raise ValueError("radii must contain finite non-negative values")
    if not np.isfinite(skin) or skin < 0.0:
        raise ValueError("skin must be finite and non-negative")

    if len(indices) == 0:
        empty = np.empty((0, 3), dtype=np.float64)
        return empty.copy(), empty

    current_endpoints = points[indices]
    previous_endpoints = previous[indices]
    lower = np.minimum(
        np.minimum(current_endpoints[:, 0], current_endpoints[:, 1]),
        np.minimum(previous_endpoints[:, 0], previous_endpoints[:, 1]),
    )
    upper = np.maximum(
        np.maximum(current_endpoints[:, 0], current_endpoints[:, 1]),
        np.maximum(previous_endpoints[:, 0], previous_endpoints[:, 1]),
    )
    padding = (radius_values + float(skin))[:, None]
    lower = lower - padding
    upper = upper + padding
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise FloatingPointError("segment AABB construction produced non-finite bounds")
    return lower, upper


def _validated_bounds(
    bounds_min: np.ndarray, bounds_max: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    lower = np.asarray(bounds_min, dtype=np.float64)
    upper = np.asarray(bounds_max, dtype=np.float64)
    if (
        lower.ndim != 2
        or lower.shape[1:] != (3,)
        or upper.shape != lower.shape
        or not np.all(np.isfinite(lower))
        or not np.all(np.isfinite(upper))
    ):
        raise ValueError("AABB bounds must be finite arrays with matching shape (count, 3)")
    if np.any(lower > upper):
        raise ValueError("every AABB minimum must be less than or equal to its maximum")
    return lower, upper


def _excluded_pair_set(
    excluded_pairs: Iterable[tuple[int, int]] | None, count: int
) -> set[tuple[int, int]]:
    if excluded_pairs is None:
        return set()
    result: set[tuple[int, int]] = set()
    try:
        items = tuple(tuple(pair) for pair in excluded_pairs)
    except TypeError as error:
        raise ValueError("excluded_pairs must contain index pairs") from error
    for pair in items:
        if len(pair) != 2:
            raise ValueError("each excluded pair must contain exactly two indices")
        first, second = pair
        if (
            not isinstance(first, Integral)
            or isinstance(first, (bool, np.bool_))
            or not isinstance(second, Integral)
            or isinstance(second, (bool, np.bool_))
        ):
            raise ValueError("excluded pair indices must be integers")
        first, second = int(first), int(second)
        if first < 0 or second < 0 or first >= count or second >= count:
            raise ValueError("excluded pair index is out of range")
        if first == second:
            raise ValueError("an excluded pair must reference two distinct AABBs")
        result.add((min(first, second), max(first, second)))
    return result


def _collision_filter_values(
    collision_groups: Iterable[int] | None,
    collision_masks: Iterable[int] | None,
    count: int,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    if collision_groups is None and collision_masks is None:
        return None
    if collision_groups is None or collision_masks is None:
        raise ValueError("collision_groups and collision_masks must be supplied together")

    def convert(values: Iterable[int], name: str) -> tuple[int, ...]:
        try:
            items = tuple(values)
        except TypeError as error:
            raise ValueError(f"{name} must contain one integer bitmask per AABB") from error
        if len(items) != count:
            raise ValueError(f"{name} must contain one integer bitmask per AABB")
        result = []
        for value in items:
            if (
                not isinstance(value, Integral)
                or isinstance(value, (bool, np.bool_))
                or value < 0
            ):
                raise ValueError(f"{name} must contain non-negative integer bitmasks")
            result.append(int(value))
        return tuple(result)

    return (
        convert(collision_groups, "collision_groups"),
        convert(collision_masks, "collision_masks"),
    )


def _pair_permitted(
    first: int,
    second: int,
    excluded: set[tuple[int, int]],
    collision_filters: tuple[tuple[int, ...], tuple[int, ...]] | None,
) -> bool:
    pair = (min(first, second), max(first, second))
    if pair in excluded:
        return False
    if collision_filters is None:
        return True
    groups, masks = collision_filters
    return bool(
        (groups[first] & masks[second])
        and (groups[second] & masks[first])
    )


def _overlap(
    lower: np.ndarray,
    upper: np.ndarray,
    first: int,
    second: int,
) -> bool:
    return bool(
        np.all(upper[first] >= lower[second])
        and np.all(upper[second] >= lower[first])
    )


def brute_force_aabb_candidates(
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    *,
    excluded_pairs: Iterable[tuple[int, int]] | None = None,
    collision_groups: Iterable[int] | None = None,
    collision_masks: Iterable[int] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Return all overlapping closed AABB pairs; intended as a reference oracle.

    Optional collision group/mask bitfields apply a bilateral category filter.
    Explicit excluded_pairs remain a separate topology-specific filter.
    """
    lower, upper = _validated_bounds(bounds_min, bounds_max)
    excluded = _excluded_pair_set(excluded_pairs, len(lower))
    collision_filters = _collision_filter_values(
        collision_groups, collision_masks, len(lower)
    )
    candidates = []
    for first in range(len(lower)):
        for second in range(first + 1, len(lower)):
            if _pair_permitted(first, second, excluded, collision_filters) and _overlap(
                lower, upper, first, second
            ):
                candidates.append((first, second))
    return tuple(candidates)


def sweep_and_prune_aabb_candidates(
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    *,
    excluded_pairs: Iterable[tuple[int, int]] | None = None,
    collision_groups: Iterable[int] | None = None,
    collision_masks: Iterable[int] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Return all overlapping AABB pairs using a deterministic x-axis sweep.

    The active set retains previously visited bounds whose maximum x coordinate
    still reaches the current bound's minimum x coordinate. Remaining axes are
    tested with the same closed-AABB predicate as the exhaustive reference.
    The method is output-sensitive in the number of overlapping x projections
    and can degrade to quadratic work when those projections are dense.
    Optional collision group/mask bitfields apply the same bilateral category
    filter as the reference oracle.
    """
    lower, upper = _validated_bounds(bounds_min, bounds_max)
    excluded = _excluded_pair_set(excluded_pairs, len(lower))
    collision_filters = _collision_filter_values(
        collision_groups, collision_masks, len(lower)
    )
    order = sorted(range(len(lower)), key=lambda index: (lower[index, 0], index))
    active: list[int] = []
    candidates: set[tuple[int, int]] = set()

    for current in order:
        current_min_x = lower[current, 0]
        active = [index for index in active if upper[index, 0] >= current_min_x]
        for previous in active:
            pair = (min(previous, current), max(previous, current))
            if _pair_permitted(previous, current, excluded, collision_filters) and _overlap(
                lower, upper, *pair
            ):
                candidates.add(pair)
        active.append(current)

    return tuple(sorted(candidates))


def spatial_hash_aabb_candidates(
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    cell_size: float,
    *,
    excluded_pairs: Iterable[tuple[int, int]] | None = None,
    collision_groups: Iterable[int] | None = None,
    collision_masks: Iterable[int] | None = None,
    max_cells_per_primitive: int = 4096,
) -> tuple[tuple[int, int], ...]:
    """Return all overlapping AABB pairs using a conservative uniform spatial hash.

    AABB ranges are mapped to closed integer-cell ranges. Primitives whose cell
    coverage exceeds max_cells_per_primitive (or whose coordinate-to-cell
    conversion is not representable as a finite float) are tested against all
    other bounds instead of being inserted into an unbounded number of cells.
    The fallback preserves candidate completeness at the cost of local quadratic
    work for oversized primitives. Optional collision group/mask bitfields are
    applied before accepted pairs are returned.
    """
    lower, upper = _validated_bounds(bounds_min, bounds_max)
    if not np.isfinite(cell_size) or cell_size <= 0.0:
        raise ValueError("cell_size must be finite and positive")
    if (
        not isinstance(max_cells_per_primitive, Integral)
        or isinstance(max_cells_per_primitive, (bool, np.bool_))
        or max_cells_per_primitive <= 0
    ):
        raise ValueError("max_cells_per_primitive must be a positive integer")

    count = len(lower)
    excluded = _excluded_pair_set(excluded_pairs, count)
    collision_filters = _collision_filter_values(
        collision_groups, collision_masks, count
    )
    if count < 2:
        return ()

    buckets: dict[tuple[int, int, int], list[int]] = {}
    oversized: list[int] = []
    cell_limit = int(max_cells_per_primitive)

    for primitive in range(count):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            scaled_min = lower[primitive] / cell_size
            scaled_max = upper[primitive] / cell_size
        if not np.all(np.isfinite(scaled_min)) or not np.all(np.isfinite(scaled_max)):
            oversized.append(primitive)
            continue
        cell_min = tuple(floor(float(value)) for value in scaled_min)
        cell_max = tuple(floor(float(value)) for value in scaled_max)
        cell_counts = tuple(cell_max[axis] - cell_min[axis] + 1 for axis in range(3))
        cell_count = cell_counts[0] * cell_counts[1] * cell_counts[2]
        if cell_count > cell_limit:
            oversized.append(primitive)
            continue
        ranges = (
            range(cell_min[0], cell_max[0] + 1),
            range(cell_min[1], cell_max[1] + 1),
            range(cell_min[2], cell_max[2] + 1),
        )
        for cell in product(*ranges):
            buckets.setdefault(cell, []).append(primitive)

    pairs: set[tuple[int, int]] = set()
    for occupants in buckets.values():
        if len(occupants) > 1:
            for first, second in combinations(occupants, 2):
                if (
                    _pair_permitted(first, second, excluded, collision_filters)
                    and _overlap(lower, upper, first, second)
                ):
                    pairs.add((min(first, second), max(first, second)))

    if oversized:
        for first in oversized:
            for second in range(count):
                if first != second:
                    pair = (min(first, second), max(first, second))
                    if (
                        _pair_permitted(first, second, excluded, collision_filters)
                        and _overlap(lower, upper, *pair)
                    ):
                        pairs.add(pair)

    return tuple(sorted(pairs))
