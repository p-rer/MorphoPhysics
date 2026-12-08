from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    RodDynamicState,
    RodMassProperties,
)


@dataclass(frozen=True)
class MomentumSnapshot:
    """Linear and angular momentum in world coordinates about a fixed origin."""

    linear: np.ndarray
    angular: np.ndarray


def _validated_arrays(
    state: RodDynamicState,
    mass_properties: RodMassProperties,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    positions = np.asarray(state.positions, dtype=np.float64)
    rotations = np.asarray(state.rotations, dtype=np.float64)
    linear_velocities = np.asarray(state.linear_velocities, dtype=np.float64)
    angular_velocities = np.asarray(state.angular_velocities, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (node_count, 3)")
    count = len(positions)
    expected = (count, 3)
    if rotations.shape != (count, 3, 3):
        raise ValueError("rotations must have shape (node_count, 3, 3)")
    if linear_velocities.shape != expected or angular_velocities.shape != expected:
        raise ValueError("velocity arrays must have shape (node_count, 3)")
    if not all(np.all(np.isfinite(value)) for value in (
        positions, rotations, linear_velocities, angular_velocities
    )):
        raise ValueError("state arrays must be finite")
    identity = np.broadcast_to(np.eye(3), rotations.shape)
    if not np.allclose(
        np.swapaxes(rotations, 1, 2) @ rotations,
        identity,
        atol=2e-9,
        rtol=2e-9,
    ):
        raise ValueError("rotations must be orthogonal")
    if not np.allclose(np.linalg.det(rotations), 1.0, atol=2e-9, rtol=2e-9):
        raise ValueError("rotations must have determinant +1")
    mass = mass_properties.validated(count)
    return (
        positions,
        rotations,
        linear_velocities,
        angular_velocities,
        mass.masses,
    )


def momentum_snapshot(
    state: RodDynamicState,
    mass_properties: RodMassProperties,
    *,
    origin: np.ndarray | None = None,
) -> MomentumSnapshot:
    """Compute total linear and angular momentum, including sectional spin.

    Angular velocity is interpreted in world coordinates. Angular momentum is
    the sum of orbital momentum about origin and each node's spatial spin
    momentum R J_body R^T omega. Keep origin fixed when comparing one trajectory.
    """
    positions, rotations, linear_velocities, angular_velocities, masses = (
        _validated_arrays(state, mass_properties)
    )
    reference = np.zeros(3, dtype=np.float64) if origin is None else np.asarray(
        origin, dtype=np.float64
    )
    if reference.shape != (3,) or not np.all(np.isfinite(reference)):
        raise ValueError("origin must be a finite 3D vector")

    linear = np.einsum("n,ni->i", masses, linear_velocities)
    orbital = np.cross(
        positions - reference[None, :],
        masses[:, None] * linear_velocities,
    )
    inertia_world = np.einsum(
        "nij,njk,nlk->nil",
        rotations,
        mass_properties.body_rotational_inertia,
        rotations,
    )
    spin = np.einsum("nij,nj->ni", inertia_world, angular_velocities)
    angular = np.sum(orbital + spin, axis=0)
    return MomentumSnapshot(linear=linear, angular=angular)


def relative_momentum_drift(
    reference: MomentumSnapshot,
    current: MomentumSnapshot,
) -> tuple[float, float]:
    """Return relative changes in linear and angular momentum norms."""
    tiny = np.finfo(np.float64).tiny
    linear_scale = max(float(np.linalg.norm(reference.linear)), tiny)
    angular_scale = max(float(np.linalg.norm(reference.angular)), tiny)
    linear = float(np.linalg.norm(current.linear - reference.linear) / linear_scale)
    angular = float(np.linalg.norm(current.angular - reference.angular) / angular_scale)
    if not np.isfinite(linear) or not np.isfinite(angular):
        raise FloatingPointError("momentum drift became non-finite")
    return linear, angular
