from __future__ import annotations

from itertools import combinations

import numpy as np


def _finite_vector(value: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite 3D vector")
    return result


def closest_points_on_segments(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return closest points and clamped segment parameters for two non-degenerate segments."""
    p0 = _finite_vector(first_start, "first_start")
    p1 = _finite_vector(first_end, "first_end")
    q0 = _finite_vector(second_start, "second_start")
    q1 = _finite_vector(second_end, "second_end")
    u = p1 - p0
    v = q1 - q0
    w = p0 - q0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    if not np.all(np.isfinite((a, b, c, d, e))):
        raise FloatingPointError("segment closest-point coefficients became non-finite")
    if a <= 1e-24 or c <= 1e-24:
        raise ValueError("contact segments must have nonzero finite length")

    denominator = a * c - b * b
    if not np.isfinite(denominator) or not np.isfinite(a * c):
        raise FloatingPointError("segment closest-point denominator became non-finite")
    if denominator <= 1e-14 * a * c:
        s_numerator, s_denominator = 0.0, 1.0
        t_numerator, t_denominator = e, c
    else:
        s_numerator = b * e - c * d
        t_numerator = a * e - b * d
        s_denominator = denominator
        t_denominator = denominator
        if s_numerator < 0.0:
            s_numerator = 0.0
            t_numerator, t_denominator = e, c
        elif s_numerator > s_denominator:
            s_numerator = s_denominator
            t_numerator, t_denominator = e + b, c

    if t_numerator < 0.0:
        t_numerator = 0.0
        if -d <= 0.0:
            s_numerator, s_denominator = 0.0, 1.0
        elif -d >= a:
            s_numerator, s_denominator = 1.0, 1.0
        else:
            s_numerator, s_denominator = -d, a
    elif t_numerator > t_denominator:
        t_numerator = t_denominator
        candidate = -d + b
        if candidate <= 0.0:
            s_numerator, s_denominator = 0.0, 1.0
        elif candidate >= a:
            s_numerator, s_denominator = 1.0, 1.0
        else:
            s_numerator, s_denominator = candidate, a

    s = float(np.clip(s_numerator / s_denominator, 0.0, 1.0))
    t = float(np.clip(t_numerator / t_denominator, 0.0, 1.0))
    first_point = p0 + s * u
    second_point = q0 + t * v
    if not np.all(np.isfinite(first_point)) or not np.all(np.isfinite(second_point)):
        raise FloatingPointError("segment closest points became non-finite")
    return first_point, second_point, s, t


def _require_unique_closest_feature(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
) -> None:
    first_direction = np.asarray(first_end) - np.asarray(first_start)
    second_direction = np.asarray(second_end) - np.asarray(second_start)
    first_squared = float(np.dot(first_direction, first_direction))
    second_squared = float(np.dot(second_direction, second_direction))
    cross = float(np.dot(first_direction, second_direction))
    denominator = first_squared * second_squared - cross * cross
    product = first_squared * second_squared
    if not np.isfinite(denominator) or not np.isfinite(product):
        raise FloatingPointError("closest-feature uniqueness test became non-finite")
    if denominator <= 1e-14 * product:
        raise ValueError("closest-point derivatives are undefined for parallel or near-parallel segments")


def segment_contact_energy(
    positions: np.ndarray,
    first_nodes: tuple[int, int],
    second_nodes: tuple[int, int],
    *,
    effective_radius: float,
    penalty_stiffness: float,
) -> float:
    """Frictionless centerline-capsule penalty energy for one disjoint segment pair."""
    points = np.asarray(positions, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("positions must be a finite (node_count, 3) array")
    if len(first_nodes) != 2 or len(second_nodes) != 2:
        raise ValueError("each segment must contain exactly two node indices")
    indices = tuple(first_nodes + second_nodes)
    if any(not isinstance(index, int) or isinstance(index, bool) for index in indices):
        raise ValueError("segment node indices must be integers")
    if len(set(indices)) != 4:
        raise ValueError("contact segments must have four distinct endpoint nodes")
    if any(index < 0 or index >= len(points) for index in indices):
        raise ValueError("segment node index is out of range")
    if not np.isfinite(effective_radius) or effective_radius <= 0.0:
        raise ValueError("effective_radius must be finite and positive")
    if not np.isfinite(penalty_stiffness) or penalty_stiffness <= 0.0:
        raise ValueError("penalty_stiffness must be finite and positive")

    first, second, _, _ = closest_points_on_segments(
        points[first_nodes[0]], points[first_nodes[1]],
        points[second_nodes[0]], points[second_nodes[1]],
    )
    distance = float(np.linalg.norm(first - second))
    if not np.isfinite(distance):
        raise FloatingPointError("segment contact distance became non-finite")
    penetration = max(effective_radius - distance, 0.0)
    energy = 0.5 * penalty_stiffness * penetration * penetration
    if not np.isfinite(energy):
        raise FloatingPointError("segment contact energy became non-finite")
    return energy


def segment_contact_support_edges(
    first_nodes: tuple[int, int],
    second_nodes: tuple[int, int],
) -> tuple[tuple[int, int], ...]:
    """Conservative undirected Hessian coupling clique for a disjoint segment pair."""
    indices = first_nodes + second_nodes
    if len(indices) != 4 or len(set(indices)) != 4:
        raise ValueError("segment contact support requires four distinct endpoint nodes")
    if any(not isinstance(index, int) or isinstance(index, bool) or index < 0 for index in indices):
        raise ValueError("support node indices must be non-negative integers")
    return tuple(combinations(sorted(indices), 2))


def finite_difference_segment_contact_hessian(
    positions: np.ndarray,
    first_nodes: tuple[int, int],
    second_nodes: tuple[int, int],
    *,
    effective_radius: float,
    penalty_stiffness: float,
    step: float = 1e-4,
) -> np.ndarray:
    """Dense centered second-difference oracle away from feature/active-set switches."""
    points = np.asarray(positions, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("positions must be a finite (node_count, 3) array")
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("finite-difference step must be finite and positive")
    dofs = points.size
    result = np.zeros((dofs, dofs), dtype=np.float64)

    def energy(flat: np.ndarray) -> float:
        return segment_contact_energy(
            flat.reshape(points.shape), first_nodes, second_nodes,
            effective_radius=effective_radius,
            penalty_stiffness=penalty_stiffness,
        )

    flat = points.reshape(-1).copy()
    base = energy(flat)
    _require_unique_closest_feature(
        points[first_nodes[0]], points[first_nodes[1]],
        points[second_nodes[0]], points[second_nodes[1]],
    )
    for i in range(dofs):
        ei = np.zeros(dofs)
        ei[i] = step
        result[i, i] = (energy(flat + ei) - 2.0 * base + energy(flat - ei)) / step**2
        for j in range(dofs):
            if i == j:
                continue
            ej = np.zeros(dofs)
            ej[j] = step
            result[i, j] = (
                energy(flat + ei + ej) - energy(flat + ei - ej)
                - energy(flat - ei + ej) + energy(flat - ei - ej)
            ) / (4.0 * step**2)
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("finite-difference contact Hessian became non-finite")
    return result


def _contact_normal_tolerance(
    points: np.ndarray,
    first_nodes: tuple[int, int],
    second_nodes: tuple[int, int],
    effective_radius: float,
) -> float:
    first_length = float(np.linalg.norm(points[first_nodes[1]] - points[first_nodes[0]]))
    second_length = float(np.linalg.norm(points[second_nodes[1]] - points[second_nodes[0]]))
    scale = max(first_length, second_length, float(effective_radius), np.finfo(np.float64).tiny)
    return 64.0 * np.finfo(np.float64).eps * scale


def segment_contact_distance_gradient(
    positions: np.ndarray,
    first_nodes: tuple[int, int],
    second_nodes: tuple[int, int],
    *,
    effective_radius: float,
    penalty_stiffness: float,
) -> np.ndarray:
    """Gradient of closest centerline distance on a unique feature region."""
    points = np.asarray(positions, dtype=np.float64)
    segment_contact_energy(
        points, first_nodes, second_nodes,
        effective_radius=effective_radius,
        penalty_stiffness=penalty_stiffness,
    )
    _require_unique_closest_feature(
        points[first_nodes[0]], points[first_nodes[1]],
        points[second_nodes[0]], points[second_nodes[1]],
    )
    first, second, s, t = closest_points_on_segments(
        points[first_nodes[0]], points[first_nodes[1]],
        points[second_nodes[0]], points[second_nodes[1]],
    )
    difference = first - second
    distance = float(np.linalg.norm(difference))
    if distance <= _contact_normal_tolerance(
        points, first_nodes, second_nodes, effective_radius
    ):
        raise ValueError("contact normal is undefined for coincident or numerically unresolved centerlines")
    gradient = np.zeros_like(points)
    normal = difference / distance
    gradient[first_nodes[0]] += (1.0 - s) * normal
    gradient[first_nodes[1]] += s * normal
    gradient[second_nodes[0]] -= (1.0 - t) * normal
    gradient[second_nodes[1]] -= t * normal
    if not np.all(np.isfinite(gradient)):
        raise FloatingPointError("segment distance gradient became non-finite")
    return gradient


def segment_contact_gradient(
    positions: np.ndarray,
    first_nodes: tuple[int, int],
    second_nodes: tuple[int, int],
    *,
    effective_radius: float,
    penalty_stiffness: float,
) -> np.ndarray:
    """Exact penalty-energy gradient on a fixed closest-feature region."""
    points = np.asarray(positions, dtype=np.float64)
    segment_contact_energy(
        points, first_nodes, second_nodes,
        effective_radius=effective_radius,
        penalty_stiffness=penalty_stiffness,
    )
    first, second, _, _ = closest_points_on_segments(
        points[first_nodes[0]], points[first_nodes[1]],
        points[second_nodes[0]], points[second_nodes[1]],
    )
    distance = float(np.linalg.norm(first - second))
    if not np.isfinite(distance):
        raise FloatingPointError("segment contact distance became non-finite")
    penetration = effective_radius - distance
    if penetration <= 0.0:
        return np.zeros_like(points)
    distance_gradient = segment_contact_distance_gradient(
        points, first_nodes, second_nodes,
        effective_radius=effective_radius,
        penalty_stiffness=penalty_stiffness,
    )
    gradient = -penalty_stiffness * penetration * distance_gradient
    if not np.all(np.isfinite(gradient)):
        raise FloatingPointError("segment contact gradient became non-finite")
    return gradient

def segment_contact_gauss_newton_hessian(
    positions: np.ndarray,
    first_nodes: tuple[int, int],
    second_nodes: tuple[int, int],
    *,
    effective_radius: float,
    penalty_stiffness: float,
) -> np.ndarray:
    """Positive-semidefinite rank-one GN approximation on a fixed feature region."""
    points = np.asarray(positions, dtype=np.float64)
    energy = segment_contact_energy(
        points, first_nodes, second_nodes,
        effective_radius=effective_radius,
        penalty_stiffness=penalty_stiffness,
    )
    result = np.zeros((points.size, points.size), dtype=np.float64)
    if energy == 0.0:
        return result
    distance_gradient = segment_contact_distance_gradient(
        points, first_nodes, second_nodes,
        effective_radius=effective_radius,
        penalty_stiffness=penalty_stiffness,
    )
    result = penalty_stiffness * np.outer(
        distance_gradient.reshape(-1), distance_gradient.reshape(-1)
    )
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("segment contact Gauss-Newton Hessian became non-finite")
    return result
