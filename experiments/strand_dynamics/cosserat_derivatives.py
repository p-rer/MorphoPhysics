from __future__ import annotations

import numpy as np

from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp


def _validate_increment(increment: np.ndarray, node_count: int) -> np.ndarray:
    value = np.asarray(increment, dtype=np.float64)
    if value.shape != (node_count, 6) or not np.all(np.isfinite(value)):
        raise ValueError(f"increment must be a finite array with shape ({node_count}, 6)")
    return value


def perturbed_configuration(
    rod: DiscreteCosseratRod,
    positions: np.ndarray,
    rotations: np.ndarray,
    increment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply world-frame translational and left-trivialized rotational increments."""
    count = len(rod.rest_positions)
    points = np.asarray(positions, dtype=np.float64)
    frames = np.asarray(rotations, dtype=np.float64)
    delta = _validate_increment(increment, count)
    if points.shape != (count, 3) or not np.all(np.isfinite(points)):
        raise ValueError("positions must be finite and match the rod node count")
    if frames.shape != (count, 3, 3) or not np.all(np.isfinite(frames)):
        raise ValueError("rotations must be finite and match the rod node count")
    moved_points = points + delta[:, :3]
    moved_frames = np.stack(
        [so3_exp(delta[index, 3:]) @ frames[index] for index in range(count)]
    )
    return moved_points, moved_frames


def tangent_energy(
    rod: DiscreteCosseratRod,
    positions: np.ndarray,
    rotations: np.ndarray,
    increment: np.ndarray,
) -> float:
    points, frames = perturbed_configuration(rod, positions, rotations, increment)
    return rod.elastic_energy(points, frames)["total"]


def finite_difference_gradient(
    rod: DiscreteCosseratRod,
    positions: np.ndarray,
    rotations: np.ndarray,
    *,
    step: float = 1e-6,
) -> np.ndarray:
    """Centered finite-difference gradient in local R^3 x so(3) coordinates."""
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step must be finite and positive")
    count = len(rod.rest_positions)
    zero = np.zeros((count, 6), dtype=np.float64)
    gradient = np.empty_like(zero)
    for node in range(count):
        for component in range(6):
            plus = zero.copy()
            minus = zero.copy()
            plus[node, component] = step
            minus[node, component] = -step
            gradient[node, component] = (
                tangent_energy(rod, positions, rotations, plus)
                - tangent_energy(rod, positions, rotations, minus)
            ) / (2.0 * step)
    return gradient


def finite_difference_hessian(
    rod: DiscreteCosseratRod,
    positions: np.ndarray,
    rotations: np.ndarray,
    *,
    step: float = 2e-4,
) -> np.ndarray:
    """Dense second-difference oracle; intended only for small reference systems."""
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step must be finite and positive")
    count = len(rod.rest_positions)
    dofs = 6 * count
    zero = np.zeros((count, 6), dtype=np.float64)
    flat_zero = zero.reshape(-1)
    base = tangent_energy(rod, positions, rotations, zero)
    hessian = np.empty((dofs, dofs), dtype=np.float64)
    for column in range(dofs):
        direction = np.zeros(dofs, dtype=np.float64)
        direction[column] = step
        plus = (flat_zero + direction).reshape(count, 6)
        minus = (flat_zero - direction).reshape(count, 6)
        hessian[column, column] = (
            tangent_energy(rod, positions, rotations, plus)
            - 2.0 * base
            + tangent_energy(rod, positions, rotations, minus)
        ) / (step * step)
        for row in range(column):
            row_direction = np.zeros(dofs, dtype=np.float64)
            row_direction[row] = step
            pp = (flat_zero + direction + row_direction).reshape(count, 6)
            pm = (flat_zero + direction - row_direction).reshape(count, 6)
            mp = (flat_zero - direction + row_direction).reshape(count, 6)
            mm = (flat_zero - direction - row_direction).reshape(count, 6)
            value = (
                tangent_energy(rod, positions, rotations, pp)
                - tangent_energy(rod, positions, rotations, pm)
                - tangent_energy(rod, positions, rotations, mp)
                + tangent_energy(rod, positions, rotations, mm)
            ) / (4.0 * step * step)
            hessian[row, column] = value
            hessian[column, row] = value
    return hessian
