from __future__ import annotations

import math

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import so3_left_jacobian
from experiments.strand_dynamics.cosserat_rod import _skew, so3_exp
from experiments.strand_dynamics.cosserat_rotational_inertia import spatial_inertia


def so3_left_jacobian_directional_derivative(
    rotation_vector: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    """Return D J_l(phi)[direction] for the world-left SO(3) chart."""
    phi = np.asarray(rotation_vector, dtype=np.float64)
    vector = np.asarray(direction, dtype=np.float64)
    if phi.shape != (3,) or not np.all(np.isfinite(phi)):
        raise ValueError("rotation_vector must be a finite 3D vector")
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError("direction must be a finite 3D vector")

    squared_angle = float(phi @ phi)
    angle = math.sqrt(squared_angle)
    cross = _skew(phi)
    direction_cross = _skew(vector)
    projection = float(phi @ vector)

    if angle < 1e-3:
        # Coefficients are expanded in s = phi.phi to avoid cancellation.
        a = 0.5 - squared_angle / 24.0 + squared_angle**2 / 720.0
        b = 1.0 / 6.0 - squared_angle / 120.0 + squared_angle**2 / 5040.0
        da_ds = -1.0 / 24.0 + squared_angle / 360.0 - squared_angle**2 / 13440.0
        db_ds = -1.0 / 120.0 + squared_angle / 2520.0 - squared_angle**2 / 120960.0
        da = 2.0 * projection * da_ds
        db = 2.0 * projection * db_ds
    else:
        a = (1.0 - math.cos(angle)) / squared_angle
        b = (angle - math.sin(angle)) / (angle**3)
        da_dangle = (
            math.sin(angle) / squared_angle
            - 2.0 * (1.0 - math.cos(angle)) / (angle**3)
        )
        db_dangle = (
            (1.0 - math.cos(angle)) / (angle**3)
            - 3.0 * (angle - math.sin(angle)) / (angle**4)
        )
        dangle = projection / angle
        da = da_dangle * dangle
        db = db_dangle * dangle

    result = (
        da * cross
        + a * direction_cross
        + db * (cross @ cross)
        + b * (direction_cross @ cross + cross @ direction_cross)
    )
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("SO(3) left-Jacobian derivative became non-finite")
    return result


def _vector(value: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite 3D vector")
    return result


def _matrix(value: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3, 3) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite 3x3 matrix")
    return result


def _section_terms(
    rotation_increment: np.ndarray,
    initial_rotation: np.ndarray,
    body_inertia: np.ndarray,
    initial_world_angular_velocity: np.ndarray,
    dt: float,
    external_world_torque: np.ndarray,
    elastic_world_gradient: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    phi = _vector(rotation_increment, "rotation_increment")
    if float(np.linalg.norm(phi)) >= math.pi:
        raise ValueError("rotation_increment must remain inside the principal chart")
    omega_n = _vector(initial_world_angular_velocity, "initial_world_angular_velocity")
    torque = _vector(external_world_torque, "external_world_torque")
    gradient = _vector(elastic_world_gradient, "elastic_world_gradient")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and strictly positive")

    inertia_n = spatial_inertia(initial_rotation, body_inertia)
    rotation_next = so3_exp(phi) @ np.asarray(initial_rotation, dtype=np.float64)
    inertia_next = spatial_inertia(rotation_next, body_inertia)
    left_jacobian = so3_left_jacobian(phi)
    momentum_balance = (
        inertia_next @ phi
        - dt * (inertia_n @ omega_n)
        - dt**2 * torque
        + dt**2 * gradient
    )
    return phi, inertia_next, left_jacobian, momentum_balance


def backward_euler_spatial_momentum_residual(
    rotation_increment: np.ndarray,
    initial_rotation: np.ndarray,
    body_inertia: np.ndarray,
    initial_world_angular_velocity: np.ndarray,
    dt: float,
    *,
    external_world_torque: np.ndarray | None = None,
    elastic_world_gradient: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate the increment-coordinate BE spatial angular-momentum residual.

    The elastic gradient is the endpoint world-frame rotational gradient.
    External torque and elastic gradient are evaluated at the endpoint.
    """
    torque = np.zeros(3) if external_world_torque is None else external_world_torque
    gradient = np.zeros(3) if elastic_world_gradient is None else elastic_world_gradient
    _, _, left_jacobian, momentum_balance = _section_terms(
        rotation_increment,
        initial_rotation,
        body_inertia,
        initial_world_angular_velocity,
        dt,
        torque,
        gradient,
    )
    residual = left_jacobian.T @ momentum_balance
    if not np.all(np.isfinite(residual)):
        raise FloatingPointError("discrete spatial-momentum residual became non-finite")
    return residual


def backward_euler_spatial_momentum_jacobian(
    rotation_increment: np.ndarray,
    initial_rotation: np.ndarray,
    body_inertia: np.ndarray,
    initial_world_angular_velocity: np.ndarray,
    dt: float,
    *,
    external_world_torque: np.ndarray | None = None,
    elastic_world_gradient: np.ndarray | None = None,
    external_torque_increment_jacobian: np.ndarray | None = None,
    elastic_gradient_increment_jacobian: np.ndarray | None = None,
) -> np.ndarray:
    """Return the exact 3x3 Jacobian with supplied endpoint field derivatives.

    The two optional Jacobians are derivatives of the endpoint world-frame
    vector components with respect to phi. They must include all dependence
    of the corresponding fields on the endpoint configuration.
    """
    torque = np.zeros(3) if external_world_torque is None else _vector(
        external_world_torque, "external_world_torque"
    )
    gradient = np.zeros(3) if elastic_world_gradient is None else _vector(
        elastic_world_gradient, "elastic_world_gradient"
    )
    torque_jacobian = (
        np.zeros((3, 3))
        if external_torque_increment_jacobian is None
        else _matrix(external_torque_increment_jacobian, "external_torque_increment_jacobian")
    )
    gradient_jacobian = (
        np.zeros((3, 3))
        if elastic_gradient_increment_jacobian is None
        else _matrix(elastic_gradient_increment_jacobian, "elastic_gradient_increment_jacobian")
    )
    phi, inertia_next, left_jacobian, momentum_balance = _section_terms(
        rotation_increment,
        initial_rotation,
        body_inertia,
        initial_world_angular_velocity,
        dt,
        torque,
        gradient,
    )
    result = np.empty((3, 3), dtype=np.float64)
    for column in range(3):
        direction = np.eye(3)[column]
        world_rotation_direction = left_jacobian @ direction
        delta_inertia = (
            _skew(world_rotation_direction) @ inertia_next
            - inertia_next @ _skew(world_rotation_direction)
        )
        delta_balance = (
            delta_inertia @ phi
            + inertia_next @ direction
            - dt**2 * (torque_jacobian @ direction)
            + dt**2 * (gradient_jacobian @ direction)
        )
        delta_left_jacobian = so3_left_jacobian_directional_derivative(
            phi, direction
        )
        result[:, column] = (
            delta_left_jacobian.T @ momentum_balance
            + left_jacobian.T @ delta_balance
        )
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("discrete spatial-momentum Jacobian became non-finite")
    return result
