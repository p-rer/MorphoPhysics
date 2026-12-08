from __future__ import annotations

import numpy as np

from experiments.strand_dynamics.cosserat_rod import _skew, so3_exp


def _validated_rotation(rotation: np.ndarray) -> np.ndarray:
    value = np.asarray(rotation, dtype=np.float64)
    if value.shape != (3, 3) or not np.all(np.isfinite(value)):
        raise ValueError("rotation must be a finite 3x3 matrix")
    if not np.allclose(value.T @ value, np.eye(3), atol=2e-9, rtol=2e-9):
        raise ValueError("rotation must be orthogonal")
    if not np.isclose(np.linalg.det(value), 1.0, atol=2e-9, rtol=2e-9):
        raise ValueError("rotation must have determinant +1")
    return value


def _validated_inertia(body_inertia: np.ndarray) -> np.ndarray:
    value = np.asarray(body_inertia, dtype=np.float64)
    if value.shape != (3, 3) or not np.all(np.isfinite(value)):
        raise ValueError("body_inertia must be a finite 3x3 matrix")
    if not np.allclose(value, value.T, atol=1e-12, rtol=1e-12):
        raise ValueError("body_inertia must be symmetric")
    try:
        np.linalg.cholesky(value)
    except np.linalg.LinAlgError as error:
        raise ValueError("body_inertia must be positive definite") from error
    return value


def _validated_vector(value: np.ndarray, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite 3D vector")
    return vector


def spatial_inertia(
    rotation: np.ndarray,
    body_inertia: np.ndarray,
) -> np.ndarray:
    """Return the sectional inertia tensor expressed in world coordinates."""
    frame = _validated_rotation(rotation)
    inertia = _validated_inertia(body_inertia)
    return frame @ inertia @ frame.T


def spatial_inertia_directional_derivative(
    rotation: np.ndarray,
    body_inertia: np.ndarray,
    world_rotation_direction: np.ndarray,
) -> np.ndarray:
    """Differentiate R J R^T under R(eps)=Exp(eps*[direction]) R."""
    direction = _validated_vector(world_rotation_direction, "world_rotation_direction")
    inertia = spatial_inertia(rotation, body_inertia)
    generator = _skew(direction)
    return generator @ inertia - inertia @ generator


def gyroscopic_torque(
    rotation: np.ndarray,
    body_inertia: np.ndarray,
    world_angular_velocity: np.ndarray,
) -> np.ndarray:
    """Return omega x (I_world omega), with world-frame angular velocity."""
    omega = _validated_vector(world_angular_velocity, "world_angular_velocity")
    inertia = spatial_inertia(rotation, body_inertia)
    return np.cross(omega, inertia @ omega)


def gyroscopic_torque_omega_jacobian(
    rotation: np.ndarray,
    body_inertia: np.ndarray,
    world_angular_velocity: np.ndarray,
) -> np.ndarray:
    """Exact derivative of gyroscopic torque with respect to world omega."""
    omega = _validated_vector(world_angular_velocity, "world_angular_velocity")
    inertia = spatial_inertia(rotation, body_inertia)
    momentum = inertia @ omega
    return -_skew(momentum) + _skew(omega) @ inertia


def rotational_eom_residual(
    rotation: np.ndarray,
    body_inertia: np.ndarray,
    world_angular_velocity: np.ndarray,
    world_angular_acceleration: np.ndarray,
    world_torque: np.ndarray,
) -> np.ndarray:
    """Evaluate I alpha + omega x (I omega) - torque in world coordinates."""
    omega = _validated_vector(world_angular_velocity, "world_angular_velocity")
    alpha = _validated_vector(world_angular_acceleration, "world_angular_acceleration")
    torque = _validated_vector(world_torque, "world_torque")
    inertia = spatial_inertia(rotation, body_inertia)
    return inertia @ alpha + np.cross(omega, inertia @ omega) - torque


def rotational_eom_jacobians(
    rotation: np.ndarray,
    body_inertia: np.ndarray,
    world_angular_velocity: np.ndarray,
    world_angular_acceleration: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return exact local Jacobians for left rotation, omega, and alpha.

    The rotation Jacobian uses a world-frame left perturbation
    R(eps) = Exp(eps * delta_theta) R. Angular velocity and acceleration
    are held fixed when differentiating with respect to orientation.
    """
    omega = _validated_vector(world_angular_velocity, "world_angular_velocity")
    alpha = _validated_vector(world_angular_acceleration, "world_angular_acceleration")
    inertia = spatial_inertia(rotation, body_inertia)
    momentum = inertia @ omega
    orientation = np.empty((3, 3), dtype=np.float64)
    for axis in range(3):
        basis = np.eye(3)[axis]
        delta_inertia = _skew(basis) @ inertia - inertia @ _skew(basis)
        orientation[:, axis] = (
            delta_inertia @ alpha + np.cross(omega, delta_inertia @ omega)
        )
    omega_jacobian = -_skew(momentum) + _skew(omega) @ inertia
    return {
        "orientation": orientation,
        "angular_velocity": omega_jacobian,
        "angular_acceleration": inertia,
    }


def advance_orientation_world(
    rotation: np.ndarray,
    world_angular_velocity: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Apply a constant world-frame angular velocity over one time interval."""
    frame = _validated_rotation(rotation)
    omega = _validated_vector(world_angular_velocity, "world_angular_velocity")
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and non-negative")
    return so3_exp(float(dt) * omega) @ frame
