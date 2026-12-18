from __future__ import annotations

import numpy as np

from experiments.strand_dynamics.cosserat_analytic import analytic_energy_gradient
from experiments.strand_dynamics.cosserat_discrete_momentum import (
    so3_left_jacobian_directional_derivative,
)
from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    RodMassProperties,
    _configuration_from_increment,
    _prepare_step_terms,
    _validate_state,
    assemble_implicit_euler_newton_system,
    so3_left_jacobian,
)
from experiments.strand_dynamics.cosserat_exact_hessian import assemble_exact_hessian
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod


def _dense_path_bands(diagonal: np.ndarray, lower: np.ndarray) -> np.ndarray:
    blocks = np.asarray(diagonal, dtype=np.float64)
    off_diagonal = np.asarray(lower, dtype=np.float64)
    if blocks.ndim != 3 or blocks.shape[1] != blocks.shape[2] or blocks.shape[0] < 1:
        raise ValueError("diagonal must have shape (node_count, block_size, block_size)")
    count, block_size, _ = blocks.shape
    if off_diagonal.shape != (count - 1, block_size, block_size):
        raise ValueError("lower blocks have an incompatible shape")
    result = np.zeros((count * block_size, count * block_size), dtype=np.float64)
    for node in range(count):
        current = slice(node * block_size, (node + 1) * block_size)
        result[current, current] = blocks[node]
        if node + 1 < count:
            following = slice((node + 1) * block_size, (node + 2) * block_size)
            result[following, current] = off_diagonal[node]
            result[current, following] = off_diagonal[node].T
    return result


def _rotation_chart_curvature(
    increment: np.ndarray,
    world_gradient: np.ndarray,
) -> np.ndarray:
    """Exact second-order term from the SO(3) left-increment coordinate chart."""
    node_count = len(increment)
    result = np.zeros((6 * node_count, 6 * node_count), dtype=np.float64)
    basis = np.eye(3)
    for node in range(node_count):
        block = slice(6 * node + 3, 6 * node + 6)
        phi = increment[node, 3:]
        left_jacobian = so3_left_jacobian(phi)
        rotational_gradient = world_gradient[node, 3:]
        for column in range(3):
            direction = basis[column]
            jacobian_derivative = so3_left_jacobian_directional_derivative(
                phi, direction
            )
            world_direction = left_jacobian @ direction
            connection_curvature = np.array([
                -0.5 * float(np.dot(
                    rotational_gradient,
                    np.cross(world_direction, left_jacobian[:, row]),
                ))
                for row in range(3)
            ])
            result[block, 6 * node + 3 + column] = (
                jacobian_derivative.T @ rotational_gradient
                + connection_curvature
            )
    return result


def assemble_exact_implicit_euler_hessian(
    rod: DiscreteCosseratRod,
    state: RodDynamicState,
    mass_properties: RodMassProperties,
    dt: float,
    *,
    external_force: np.ndarray | None = None,
    gravity: np.ndarray | None = None,
    options: ImplicitEulerOptions | None = None,
    increment: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Assemble the exact dense Hessian of the primary implicit-Euler objective.

    This is a small-system research oracle, not a production Newton path.
    The matrix includes the exact discrete elastic Hessian and the SO(3)
    increment-chart curvature, plus the constant inertial/Rayleigh terms.
    It is reduced by the same fixed-node principal-submatrix elimination and
    scaled by the same generalized-coordinate congruence as the GN assembly.

    The exact elastic tangent can be indefinite away from rest. No SPD solver
    is called here, and no symmetrization or diagonal regularization is applied.
    """
    solver_options = ImplicitEulerOptions() if options is None else options
    solver_options.validate()
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")

    node_count = len(rod.rest_positions)
    current = _validate_state(rod, state)
    validated_mass = mass_properties.validated(node_count)
    force = np.zeros((node_count, 6), dtype=np.float64)
    if external_force is not None:
        supplied = np.asarray(external_force, dtype=np.float64)
        if supplied.shape != force.shape or not np.all(np.isfinite(supplied)):
            raise ValueError("external_force must be finite with shape (node_count, 6)")
        force += supplied
    if gravity is not None:
        acceleration = np.asarray(gravity, dtype=np.float64)
        if acceleration.shape != (3,) or not np.all(np.isfinite(acceleration)):
            raise ValueError("gravity must be a finite 3D vector")
        force[:, :3] += validated_mass.masses[:, None] * acceleration

    delta = (
        np.zeros((node_count, 6), dtype=np.float64)
        if increment is None
        else np.asarray(increment, dtype=np.float64)
    )
    reference_system = assemble_implicit_euler_newton_system(
        rod,
        current,
        validated_mass,
        dt,
        external_force=force,
        options=solver_options,
        increment=delta,
    )
    free_nodes = np.asarray(reference_system["free_nodes"], dtype=np.int64)
    current_positions, current_rotations = _configuration_from_increment(
        rod, current, delta, solver_options.rotation_chart_limit
    )
    terms = _prepare_step_terms(
        rod, current, validated_mass, dt, force, solver_options
    )
    system_diagonal = terms[1]
    system_lower = terms[2]

    world_energy_hessian = assemble_exact_hessian(
        rod, current_positions, current_rotations
    )
    world_energy_gradient = analytic_energy_gradient(
        rod, current_positions, current_rotations
    )

    chart_map = np.zeros((6 * node_count, 6 * node_count), dtype=np.float64)
    for node in range(node_count):
        block = slice(6 * node, 6 * (node + 1))
        chart_map[block, block] = np.eye(6)
        chart_map[6 * node + 3:6 * node + 6, 6 * node + 3:6 * node + 6] = (
            so3_left_jacobian(delta[node, 3:])
        )
    chart_curvature = _rotation_chart_curvature(delta, world_energy_gradient)
    chart_energy_hessian = (
        chart_map.T @ world_energy_hessian @ chart_map + chart_curvature
    )
    constant_hessian = _dense_path_bands(system_diagonal, system_lower)
    full_hessian = constant_hessian + dt**2 * chart_energy_hessian

    dof_indices = np.concatenate([
        np.arange(6 * node, 6 * (node + 1), dtype=np.int64)
        for node in free_nodes
    ])
    reduced_hessian = full_hessian[np.ix_(dof_indices, dof_indices)]
    coordinate_scale = np.tile(
        np.asarray(reference_system["coordinate_scale"], dtype=np.float64),
        len(free_nodes),
    )
    scaled_hessian = (
        coordinate_scale[:, None] * reduced_hessian * coordinate_scale[None, :]
    )

    scale = max(1.0, float(np.linalg.norm(scaled_hessian, ord=np.inf)))
    asymmetry = float(np.linalg.norm(scaled_hessian - scaled_hessian.T, ord=np.inf))
    if asymmetry > 2e-9 * scale:
        raise FloatingPointError(
            "exact implicit-Euler Hessian lost symmetry; "
            f"relative asymmetry={asymmetry / scale:.3e}"
        )
    if not np.all(np.isfinite(scaled_hessian)):
        raise FloatingPointError("exact implicit-Euler Hessian became non-finite")
    return {
        "hessian": scaled_hessian,
        "unscaled_hessian": reduced_hessian,
        "world_energy_hessian": world_energy_hessian,
        "chart_curvature": chart_curvature,
        "free_nodes": free_nodes,
        "coordinate_scale": np.asarray(
            reference_system["coordinate_scale"], dtype=np.float64
        ),
    }
