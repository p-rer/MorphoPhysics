from __future__ import annotations

import math

import numpy as np

from experiments.strand_dynamics.cosserat_analytic import analytic_energy_gradient
from experiments.strand_dynamics.cosserat_discrete_momentum import (
    so3_left_jacobian_directional_derivative,
)
from experiments.strand_dynamics.cosserat_dynamics import (
    RodDynamicState,
    RodMassProperties,
    so3_left_jacobian,
)
from experiments.strand_dynamics.cosserat_exact_hessian import assemble_exact_hessian
from experiments.strand_dynamics.cosserat_rod import _skew, so3_exp


def _finite_array(value: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    return result


def _prepare(
    rod,
    state: RodDynamicState,
    mass_properties: RodMassProperties,
    dt: float,
    increment: np.ndarray,
    external_force: np.ndarray | None,
    external_torque: np.ndarray | None,
    mass_damping: float,
    rotation_chart_limit: float,
):
    count = len(rod.rest_positions)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if not np.isfinite(mass_damping) or mass_damping < 0.0:
        raise ValueError("mass_damping must be finite and non-negative")
    if not np.isfinite(rotation_chart_limit) or not 0.0 < rotation_chart_limit < math.pi:
        raise ValueError("rotation_chart_limit must lie in (0, pi)")

    positions_n = _finite_array(state.positions, (count, 3), "state.positions")
    rotations_n = np.asarray(state.rotations, dtype=np.float64)
    if rotations_n.shape != (count, 3, 3) or not np.all(np.isfinite(rotations_n)):
        raise ValueError("state.rotations must be finite with shape (node_count, 3, 3)")
    linear_velocity_n = _finite_array(
        state.linear_velocities, (count, 3), "state.linear_velocities"
    )
    angular_velocity_n = _finite_array(
        state.angular_velocities, (count, 3), "state.angular_velocities"
    )
    delta = _finite_array(increment, (count, 6), "increment")
    if not np.isfinite(state.time):
        raise ValueError("state.time must be finite")
    masses = mass_properties.validated(count)

    angles = np.linalg.norm(delta[:, 3:], axis=1)
    if np.any(angles >= rotation_chart_limit):
        raise ValueError("rotation increment approaches the SO(3) chart boundary")

    force = (
        np.zeros((count, 3), dtype=np.float64)
        if external_force is None
        else _finite_array(external_force, (count, 3), "external_force")
    )
    torque = (
        np.zeros((count, 3), dtype=np.float64)
        if external_torque is None
        else _finite_array(external_torque, (count, 3), "external_torque")
    )
    positions = positions_n + delta[:, :3]
    rotations = np.stack([
        so3_exp(delta[index, 3:]) @ rotations_n[index]
        for index in range(count)
    ])
    rod.segment_strains(positions, rotations)
    return (
        positions_n,
        rotations_n,
        linear_velocity_n,
        angular_velocity_n,
        masses,
        delta,
        force,
        torque,
        positions,
        rotations,
    )


def spatial_momentum_residual(
    rod,
    state: RodDynamicState,
    mass_properties: RodMassProperties,
    dt: float,
    increment: np.ndarray,
    *,
    external_force: np.ndarray | None = None,
    external_torque: np.ndarray | None = None,
    mass_damping: float = 0.0,
    rotation_chart_limit: float = math.pi - 1e-5,
) -> np.ndarray:
    """Evaluate a coupled nodal backward-Euler spatial-momentum residual.

    The unknown is (dx_i, phi_i), with x_{n+1}=x_n+dx and
    R_{n+1}=Exp(phi^)R_n. Endpoint velocity is dx/dt and phi/dt.
    Translational momentum uses lumped masses. Rotational momentum uses
    configuration-dependent spatial inertia I(R)=R J_body R^T.

    Each rotational balance is pulled back to the phi chart by J_l(phi)^T.
    Elastic forces/torques are the exact endpoint gradient of the discrete
    Cosserat energy. mass_damping is a mass-proportional Rayleigh coefficient
    (1/s). Stiffness-proportional damping and endpoint-dependent external
    load derivatives are deliberately excluded from this oracle.
    """
    prepared = _prepare(
        rod, state, mass_properties, dt, increment,
        external_force, external_torque, mass_damping, rotation_chart_limit,
    )
    (
        _, rotations_n, linear_velocity_n, angular_velocity_n, masses,
        delta, force, torque, positions, rotations,
    ) = prepared
    gradient = analytic_energy_gradient(rod, positions, rotations)
    result = np.empty_like(delta)
    damping_factor = 1.0 + dt * mass_damping

    for node in range(len(delta)):
        mass = masses.masses[node]
        result[node, :3] = (
            damping_factor * mass * delta[node, :3]
            - dt * mass * linear_velocity_n[node]
            - dt**2 * force[node]
            + dt**2 * gradient[node, :3]
        )

        inertia_body = masses.body_rotational_inertia[node]
        inertia_n = rotations_n[node] @ inertia_body @ rotations_n[node].T
        inertia_next = rotations[node] @ inertia_body @ rotations[node].T
        phi = delta[node, 3:]
        left_jacobian = so3_left_jacobian(phi)
        spatial_balance = (
            damping_factor * (inertia_next @ phi)
            - dt * (inertia_n @ angular_velocity_n[node])
            - dt**2 * torque[node]
        )
        result[node, 3:] = left_jacobian.T @ (
            spatial_balance + dt**2 * gradient[node, 3:]
        )

    if not np.all(np.isfinite(result)):
        raise FloatingPointError("non-finite nodal spatial-momentum residual")
    return result


def spatial_momentum_jacobian(
    rod,
    state: RodDynamicState,
    mass_properties: RodMassProperties,
    dt: float,
    increment: np.ndarray,
    *,
    external_force: np.ndarray | None = None,
    external_torque: np.ndarray | None = None,
    mass_damping: float = 0.0,
    rotation_chart_limit: float = math.pi - 1e-5,
) -> np.ndarray:
    """Return the exact dense Jacobian of spatial_momentum_residual.

    This is a small-system reference Jacobian. It contains:
    - the configuration-dependent spatial-inertia differential;
    - the derivative of the SO(3) left-Jacobian covector pullback;
    - the exact discrete elastic energy Hessian;
    - the derivative of the pullback applied to the elastic gradient.

    The exact elastic Hessian can be indefinite. This routine does not claim
    that the resulting Jacobian is SPD or suitable for an SPD-only solver.
    """
    prepared = _prepare(
        rod, state, mass_properties, dt, increment,
        external_force, external_torque, mass_damping, rotation_chart_limit,
    )
    (
        positions_n, rotations_n, linear_velocity_n, angular_velocity_n,
        masses, delta, force, torque, positions, rotations,
    ) = prepared
    del positions_n, linear_velocity_n, force

    count = len(delta)
    dofs = 6 * count
    gradient = analytic_energy_gradient(rod, positions, rotations)
    energy_hessian = assemble_exact_hessian(rod, positions, rotations)

    # P maps increment-coordinate directions to endpoint tangent directions:
    # dx -> dx, dtheta = J_l(phi) dphi.
    pullback = np.zeros((dofs, dofs), dtype=np.float64)
    elastic_chart_curvature = np.zeros((dofs, dofs), dtype=np.float64)
    for node in range(count):
        start = 6 * node
        pullback[start : start + 3, start : start + 3] = np.eye(3)
        phi = delta[node, 3:]
        left_jacobian = so3_left_jacobian(phi)
        pullback[start + 3 : start + 6, start + 3 : start + 6] = left_jacobian
        for column in range(3):
            derivative = so3_left_jacobian_directional_derivative(
                phi, np.eye(3)[column]
            )
            elastic_chart_curvature[
                start + 3 : start + 6, start + 3 + column
            ] = derivative.T @ gradient[node, 3:]

    pulled_elastic_hessian = (
        pullback.T @ energy_hessian @ pullback + elastic_chart_curvature
    )
    result = dt**2 * pulled_elastic_hessian
    damping_factor = 1.0 + dt * mass_damping

    for node in range(count):
        start = 6 * node
        mass = masses.masses[node]
        result[start : start + 3, start : start + 3] += (
            damping_factor * mass * np.eye(3)
        )

        inertia_body = masses.body_rotational_inertia[node]
        inertia_n = rotations_n[node] @ inertia_body @ rotations_n[node].T
        inertia_next = rotations[node] @ inertia_body @ rotations[node].T
        phi = delta[node, 3:]
        left_jacobian = so3_left_jacobian(phi)
        spatial_balance = (
            damping_factor * (inertia_next @ phi)
            - dt * (inertia_n @ state.angular_velocities[node])
            - dt**2 * torque[node]
        )
        rotational_inertial_jacobian = np.empty((3, 3), dtype=np.float64)
        for column in range(3):
            direction = np.eye(3)[column]
            world_direction = left_jacobian @ direction
            generator = _skew(world_direction)
            inertia_direction = generator @ inertia_next - inertia_next @ generator
            balance_direction = damping_factor * (
                inertia_direction @ phi + inertia_next @ direction
            )
            left_jacobian_direction = so3_left_jacobian_directional_derivative(
                phi, direction
            )
            rotational_inertial_jacobian[:, column] = (
                left_jacobian_direction.T @ spatial_balance
                + left_jacobian.T @ balance_direction
            )
        result[
            start + 3 : start + 6,
            start + 3 : start + 6,
        ] += rotational_inertial_jacobian

    if not np.all(np.isfinite(result)):
        raise FloatingPointError("non-finite nodal spatial-momentum Jacobian")
    return result
