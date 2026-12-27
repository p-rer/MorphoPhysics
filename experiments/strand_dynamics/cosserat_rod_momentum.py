from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from experiments.strand_dynamics.cosserat_analytic import (
    analytic_energy_gradient,
    assemble_gauss_newton_hessian,
)
from experiments.strand_dynamics.cosserat_discrete_momentum import (
    so3_left_jacobian_directional_derivative,
)
from experiments.strand_dynamics.cosserat_dynamics import (
    RodDynamicState,
    RodMassProperties,
    so3_left_jacobian,
)
from experiments.strand_dynamics.cosserat_exact_hessian import assemble_exact_hessian
from experiments.strand_dynamics.cosserat_rotational_inertia import (
    spatial_inertia_directional_derivative,
)
from experiments.strand_dynamics.cosserat_rod import _skew, so3_exp


def _finite_array(value: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    return result




def _validate_fixed_nodes(
    fixed_nodes: tuple[int, ...],
    state: RodDynamicState,
    node_count: int,
) -> tuple[int, ...]:
    """Validate fully fixed nodal configurations for the momentum step."""
    try:
        nodes = tuple(fixed_nodes)
    except TypeError as error:
        raise ValueError("fixed_nodes must be an iterable of node indices") from error
    if any(
        not isinstance(node, (int, np.integer))
        or isinstance(node, (bool, np.bool_))
        or node < 0
        or node >= node_count
        for node in nodes
    ):
        raise ValueError("fixed_nodes contains an invalid node index")
    if len(set(int(node) for node in nodes)) != len(nodes):
        raise ValueError("fixed_nodes must not contain duplicates")
    if len(nodes) >= node_count:
        raise ValueError("at least one rod node must remain unconstrained")
    fixed = tuple(sorted(int(node) for node in nodes))
    if fixed:
        indices = np.asarray(fixed, dtype=np.int64)
        if not np.allclose(
            state.linear_velocities[indices], 0.0, rtol=0.0, atol=1e-14
        ) or not np.allclose(
            state.angular_velocities[indices], 0.0, rtol=0.0, atol=1e-14
        ):
            raise ValueError("fixed-node linear and angular velocities must be zero")
    return fixed


def _prepare(
    rod,
    state: RodDynamicState,
    mass_properties: RodMassProperties,
    dt: float,
    increment: np.ndarray,
    external_force: np.ndarray | None,
    external_torque: np.ndarray | None,
    mass_damping: float,
    stiffness_damping: float,
    inertia_mode: str,
    elastic_hessian_mode: str,
    rotation_chart_limit: float,
    fixed_nodes: tuple[int, ...],
):
    count = len(rod.rest_positions)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if not np.isfinite(mass_damping) or mass_damping < 0.0:
        raise ValueError("mass_damping must be finite and non-negative")
    if not np.isfinite(stiffness_damping) or stiffness_damping < 0.0:
        raise ValueError("stiffness_damping must be finite and non-negative")
    if inertia_mode not in ("configuration_dependent", "frozen"):
        raise ValueError("inertia_mode must be 'configuration_dependent' or 'frozen'")
    if elastic_hessian_mode not in ("exact", "gauss_newton"):
        raise ValueError("elastic_hessian_mode must be 'exact' or 'gauss_newton'")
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
    stiffness_damping: float = 0.0,
    inertia_mode: str = "configuration_dependent",
    elastic_hessian_mode: str = "exact",
    rotation_chart_limit: float = math.pi - 1e-5,
    fixed_nodes: tuple[int, ...] = (),
) -> np.ndarray:
    """Evaluate a coupled nodal backward-Euler spatial-momentum residual.

    The unknown is (dx_i, phi_i), with x_{n+1}=x_n+dx and
    R_{n+1}=Exp(phi^)R_n. Endpoint velocity is dx/dt and phi/dt.
    Translational momentum uses lumped masses. Rotational momentum uses
    configuration-dependent spatial inertia I(R)=R J_body R^T. Its
    orientation dependence carries the gyroscopic contribution implicitly:
    d(I omega)/dt = I omega_dot + omega x (I omega). The endpoint momentum
    difference is used instead of adding a separate gyroscopic torque.

    Each rotational balance is pulled back to the phi chart by J_l(phi)^T.
    Elastic forces/torques are the exact endpoint gradient of the discrete
    Cosserat energy. mass_damping is a mass-proportional Rayleigh coefficient
    (1/s). Optional stiffness_damping (seconds) reproduces the frozen
    initial-configuration Gauss--Newton Rayleigh operator used by the existing
    reference step. Endpoint-dependent external-load derivatives are excluded.
    """
    prepared = _prepare(
        rod, state, mass_properties, dt, increment,
        external_force, external_torque, mass_damping, stiffness_damping,
        inertia_mode, elastic_hessian_mode, rotation_chart_limit, fixed_nodes,
    )
    (
        positions_n, rotations_n, linear_velocity_n, angular_velocity_n, masses,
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
        if inertia_mode == "frozen":
            inertia_next = inertia_n
        phi = delta[node, 3:]
        left_jacobian = so3_left_jacobian(phi)
        inertia_for_step = (
            inertia_next if inertia_mode == "configuration_dependent" else inertia_n
        )
        spatial_balance = (
            damping_factor * (inertia_for_step @ phi)
            - dt * (inertia_n @ angular_velocity_n[node])
            - dt**2 * torque[node]
        )
        result[node, 3:] = left_jacobian.T @ (
            spatial_balance + dt**2 * gradient[node, 3:]
        )

    if stiffness_damping != 0.0:
        frozen_stiffness = assemble_gauss_newton_hessian(
            rod, positions_n, rotations_n
        )
        result += (
            dt * stiffness_damping
            * (frozen_stiffness @ delta.reshape(-1))
        ).reshape(result.shape)
    for node in _validate_fixed_nodes(fixed_nodes, state, len(delta)):
        result[node] = delta[node]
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
    stiffness_damping: float = 0.0,
    inertia_mode: str = "configuration_dependent",
    elastic_hessian_mode: str = "exact",
    rotation_chart_limit: float = math.pi - 1e-5,
    fixed_nodes: tuple[int, ...] = (),
) -> np.ndarray:
    """Return the exact dense Jacobian of spatial_momentum_residual.

    This is a small-system reference Jacobian. It contains the selected
    spatial-inertia derivative, the SO(3) left-Jacobian covector derivative,
    and the chart-transformed elastic Hessian. elastic_hessian_mode='exact'
    uses the full discrete Hessian; 'gauss_newton' deliberately omits the
    residual-weighted strain-curvature term to quantify that approximation.
    stiffness_damping adds the frozen initial-configuration Gauss--Newton
    damping operator used by the existing reference step.

    The exact elastic Hessian can be indefinite. This routine does not claim
    that the resulting Jacobian is SPD or suitable for an SPD-only solver.
    """
    prepared = _prepare(
        rod, state, mass_properties, dt, increment,
        external_force, external_torque, mass_damping, stiffness_damping,
        inertia_mode, elastic_hessian_mode, rotation_chart_limit, fixed_nodes,
    )
    (
        positions_n, rotations_n, linear_velocity_n, angular_velocity_n,
        masses, delta, force, torque, positions, rotations,
    ) = prepared
    del linear_velocity_n, force

    count = len(delta)
    dofs = 6 * count
    gradient = analytic_energy_gradient(rod, positions, rotations)
    if elastic_hessian_mode == "exact":
        energy_hessian = assemble_exact_hessian(rod, positions, rotations)
    else:
        energy_hessian = assemble_gauss_newton_hessian(rod, positions, rotations)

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
            direction = np.eye(3)[column]
            derivative = so3_left_jacobian_directional_derivative(phi, direction)
            world_direction = left_jacobian @ direction
            connection_curvature = np.array([
                -0.5 * float(np.dot(
                    gradient[node, 3:],
                    np.cross(world_direction, left_jacobian[:, row]),
                ))
                for row in range(3)
            ])
            elastic_chart_curvature[
                start + 3 : start + 6, start + 3 + column
            ] = derivative.T @ gradient[node, 3:] + connection_curvature

    pulled_elastic_hessian = (
        pullback.T @ energy_hessian @ pullback + elastic_chart_curvature
    )
    result = dt**2 * pulled_elastic_hessian
    if stiffness_damping != 0.0:
        frozen_stiffness = assemble_gauss_newton_hessian(
            rod, positions_n, rotations_n
        )
        result += dt * stiffness_damping * frozen_stiffness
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
        inertia_for_step = (
            inertia_next if inertia_mode == "configuration_dependent" else inertia_n
        )
        phi = delta[node, 3:]
        left_jacobian = so3_left_jacobian(phi)
        spatial_balance = (
            damping_factor * (inertia_for_step @ phi)
            - dt * (inertia_n @ state.angular_velocities[node])
            - dt**2 * torque[node]
        )
        rotational_inertial_jacobian = np.empty((3, 3), dtype=np.float64)
        for column in range(3):
            direction = np.eye(3)[column]
            world_direction = left_jacobian @ direction
            inertia_direction = (
                spatial_inertia_directional_derivative(
                    rotations[node], inertia_body, world_direction
                )
                if inertia_mode == "configuration_dependent"
                else np.zeros((3, 3), dtype=np.float64)
            )
            balance_direction = damping_factor * (
                inertia_direction @ phi + inertia_for_step @ direction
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

    for node in _validate_fixed_nodes(fixed_nodes, state, count):
        block = slice(6 * node, 6 * node + 6)
        result[block, :] = 0.0
        result[:, block] = 0.0
        result[block, block] = np.eye(6)
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("non-finite nodal spatial-momentum Jacobian")
    return result



@dataclass(frozen=True)
class MomentumStepDiagnostics:
    status: str
    iterations: int
    initial_residual: float
    final_residual: float
    final_relative_residual: float
    line_search_trials: int
    elastic_energy_before: float
    elastic_energy_after: float
    kinetic_energy_before: float
    kinetic_energy_after: float


@dataclass(frozen=True)
class MomentumStepResult:
    success: bool
    state: RodDynamicState
    diagnostics: MomentumStepDiagnostics


def _kinetic_energy(state: RodDynamicState, mass_properties: RodMassProperties) -> float:
    masses = mass_properties.masses
    translational = masses * np.einsum(
        "ni,ni->n", state.linear_velocities, state.linear_velocities
    )
    rotational = np.empty(len(masses), dtype=np.float64)
    for node in range(len(masses)):
        inertia = (
            state.rotations[node]
            @ mass_properties.body_rotational_inertia[node]
            @ state.rotations[node].T
        )
        rotational[node] = (
            state.angular_velocities[node] @ inertia @ state.angular_velocities[node]
        )
    energy = 0.5 * float(np.sum(translational + rotational))
    if not np.isfinite(energy):
        raise FloatingPointError("non-finite kinetic energy")
    return energy


def implicit_euler_spatial_momentum_step(
    rod,
    state: RodDynamicState,
    mass_properties: RodMassProperties,
    dt: float,
    *,
    external_force: np.ndarray | None = None,
    external_torque: np.ndarray | None = None,
    mass_damping: float = 0.0,
    stiffness_damping: float = 0.0,
    inertia_mode: str = "configuration_dependent",
    elastic_hessian_mode: str = "exact",
    max_iterations: int = 25,
    relative_tolerance: float = 1e-9,
    absolute_tolerance: float = 1e-11,
    armijo: float = 1e-4,
    backtracking: float = 0.5,
    max_line_search_iterations: int = 24,
    rotation_chart_limit: float = math.pi - 1e-5,
    fixed_nodes: tuple[int, ...] = (),
) -> MomentumStepResult:
    """Advance one small rod by a dense exact-Newton momentum reference step.

    This deliberately small-system integrator solves the coupled nodal
    backward-Euler momentum residual with a dense direct solve that does not
    assume positive definiteness. inertia_mode and elastic_hessian_mode expose
    controlled ablations of the inertia and nonlinear Jacobian terms.
    stiffness_damping uses the same frozen initial Gauss--Newton operator as
    the existing reference step. Failed solves return the original state
    unchanged.
    """
    if not np.isfinite(stiffness_damping) or stiffness_damping < 0.0:
        raise ValueError("stiffness_damping must be finite and non-negative")
    if max_iterations < 0 or max_line_search_iterations < 1:
        raise ValueError("invalid nonlinear or line-search iteration limit")
    if not np.isfinite(relative_tolerance) or relative_tolerance < 0.0:
        raise ValueError("relative_tolerance must be finite and non-negative")
    if not np.isfinite(absolute_tolerance) or absolute_tolerance < 0.0:
        raise ValueError("absolute_tolerance must be finite and non-negative")
    if not np.isfinite(armijo) or not 0.0 < armijo < 0.5:
        raise ValueError("armijo must lie in (0, 0.5)")
    if not np.isfinite(backtracking) or not 0.0 < backtracking < 1.0:
        raise ValueError("backtracking must lie in (0, 1)")

    original = state.copy()
    count = len(rod.rest_positions)
    try:
        masses = mass_properties.validated(count)
        fixed = _validate_fixed_nodes(fixed_nodes, original, count)
        rod.segment_strains(original.positions, original.rotations)
        before_elastic = rod.elastic_energy(
            original.positions, original.rotations
        )["total"]
        before_kinetic = _kinetic_energy(original, masses)
        increment = dt * np.column_stack((
            original.linear_velocities,
            original.angular_velocities,
        ))
        if fixed:
            increment[np.asarray(fixed, dtype=np.int64)] = 0.0
        if not np.all(np.isfinite(increment)):
            raise FloatingPointError("initial momentum-step increment is non-finite")
        if np.any(np.linalg.norm(increment[:, 3:], axis=1) >= rotation_chart_limit):
            increment[:, 3:] = 0.0
        residual = spatial_momentum_residual(
            rod, original, masses, dt, increment,
            external_force=external_force,
            external_torque=external_torque,
            mass_damping=mass_damping,
            stiffness_damping=stiffness_damping,
            inertia_mode=inertia_mode,
            elastic_hessian_mode=elastic_hessian_mode,
            rotation_chart_limit=rotation_chart_limit,
                fixed_nodes=fixed,
        )
        initial_norm = float(np.linalg.norm(residual))
        final_norm = initial_norm
        line_search_trials = 0
        iterations = 0
        status = "nonlinear_iteration_limit"
        reference_scale = max(initial_norm, np.finfo(np.float64).tiny)
        tolerance = absolute_tolerance + relative_tolerance * reference_scale

        if not np.isfinite(initial_norm):
            raise FloatingPointError("initial momentum residual is non-finite")
        for iteration in range(max_iterations + 1):
            final_norm = float(np.linalg.norm(residual))
            if final_norm <= tolerance:
                status = "converged"
                iterations = iteration
                break
            if iteration == max_iterations:
                status = "nonlinear_iteration_limit"
                iterations = iteration
                break

            jacobian = spatial_momentum_jacobian(
                rod, original, masses, dt, increment,
                external_force=external_force,
                external_torque=external_torque,
                mass_damping=mass_damping,
                stiffness_damping=stiffness_damping,
                inertia_mode=inertia_mode,
                elastic_hessian_mode=elastic_hessian_mode,
                rotation_chart_limit=rotation_chart_limit,
                fixed_nodes=fixed,
            ).reshape(6 * count, 6 * count)
            try:
                direction = np.linalg.solve(
                    jacobian, -residual.reshape(-1)
                ).reshape(count, 6)
            except np.linalg.LinAlgError:
                status = "singular_newton_jacobian"
                iterations = iteration
                break
            if not np.all(np.isfinite(direction)):
                status = "non_finite_newton_direction"
                iterations = iteration
                break

            residual_squared = float(np.dot(residual.reshape(-1), residual.reshape(-1)))
            accepted = False
            step_length = 1.0
            for _ in range(max_line_search_iterations):
                line_search_trials += 1
                candidate = increment + step_length * direction
                try:
                    candidate_residual = spatial_momentum_residual(
                        rod, original, masses, dt, candidate,
                        external_force=external_force,
                        external_torque=external_torque,
                        mass_damping=mass_damping,
                        stiffness_damping=stiffness_damping,
                        inertia_mode=inertia_mode,
                        elastic_hessian_mode=elastic_hessian_mode,
                        rotation_chart_limit=rotation_chart_limit,
                fixed_nodes=fixed,
                    )
                    candidate_squared = float(np.dot(
                        candidate_residual.reshape(-1),
                        candidate_residual.reshape(-1),
                    ))
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    candidate_squared = math.inf
                if (
                    np.isfinite(candidate_squared)
                    and candidate_squared <= (1.0 - 2.0 * armijo * step_length)
                    * residual_squared
                ):
                    increment = candidate
                    residual = candidate_residual
                    accepted = True
                    break
                step_length *= backtracking

            if not accepted:
                status = "line_search_failed"
                iterations = iteration
                break

        if status != "converged":
            diagnostics = MomentumStepDiagnostics(
                status, iterations, initial_norm, final_norm,
                final_norm / reference_scale, line_search_trials,
                before_elastic, before_elastic, before_kinetic, before_kinetic,
            )
            return MomentumStepResult(False, original, diagnostics)

        positions = original.positions + increment[:, :3]
        rotations = np.stack([
            so3_exp(increment[node, 3:]) @ original.rotations[node]
            for node in range(count)
        ])
        updated = RodDynamicState(
            positions,
            rotations,
            increment[:, :3] / dt,
            increment[:, 3:] / dt,
            original.time + dt,
        )
        after_elastic = rod.elastic_energy(positions, rotations)["total"]
        after_kinetic = _kinetic_energy(updated, masses)
        if not np.all(np.isfinite(updated.positions)) or not np.all(
            np.isfinite(updated.linear_velocities)
        ) or not np.all(np.isfinite(updated.angular_velocities)):
            raise FloatingPointError("committed momentum state is non-finite")
        final_norm = float(np.linalg.norm(spatial_momentum_residual(
            rod, original, masses, dt, increment,
            external_force=external_force,
            external_torque=external_torque,
            mass_damping=mass_damping,
            stiffness_damping=stiffness_damping,
            inertia_mode=inertia_mode,
            elastic_hessian_mode=elastic_hessian_mode,
            rotation_chart_limit=rotation_chart_limit,
                fixed_nodes=fixed,
        )))
        diagnostics = MomentumStepDiagnostics(
            "converged", iterations, initial_norm, final_norm,
            final_norm / reference_scale, line_search_trials,
            before_elastic, after_elastic, before_kinetic, after_kinetic,
        )
        return MomentumStepResult(True, updated, diagnostics)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        diagnostics = MomentumStepDiagnostics(
            f"assembly_failed: {error}", 0, math.inf, math.inf, math.inf,
            0, 0.0, 0.0, 0.0, 0.0,
        )
        return MomentumStepResult(False, original, diagnostics)
