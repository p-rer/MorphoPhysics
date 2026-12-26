from __future__ import annotations

import math

import numpy as np

from experiments.strand_dynamics.cosserat_analytic import analytic_energy_gradient
from experiments.strand_dynamics.cosserat_discrete_momentum import (
    so3_left_jacobian_directional_derivative,
)
from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    RodMassProperties,
    RodStepResult,
    StepDiagnostics,
    _configuration_from_increment,
    _kinetic_energy,
    _prepare_step_terms,
    _validate_state,
    assemble_implicit_euler_newton_system,
    block_tridiagonal_matvec,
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
        phi = increment[node, 3:]
        rotational_gradient = world_gradient[node, 3:]
        jacobian_derivatives = [
            so3_left_jacobian_directional_derivative(phi, basis[index])
            for index in range(3)
        ]

        # The left-Jacobian Maurer-Cartan identity is
        #   D J[b] a - D J[a] b = -(J a) x (J b).
        # Hence the connection-corrected chart Hessian entry
        #   g . (D J[b] a + 0.5 (J a x J b))
        # equals the symmetric bilinear expression
        #   0.5 g . (D J[b] a + D J[a] b).
        # Evaluate this equivalent expression directly: it avoids subtracting
        # two large antisymmetric contributions and is symmetric by
        # construction, without projecting or symmetrizing an assembled matrix.
        for row in range(3):
            for column in range(row, 3):
                value = 0.5 * float(np.dot(
                    rotational_gradient,
                    jacobian_derivatives[column][:, row]
                    + jacobian_derivatives[row][:, column],
                ))
                result[6 * node + 3 + row, 6 * node + 3 + column] = value
                result[6 * node + 3 + column, 6 * node + 3 + row] = value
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
) -> dict[str, np.ndarray | float]:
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

    def relative_asymmetry(matrix: np.ndarray) -> float:
        matrix_scale = max(
            float(np.linalg.norm(matrix, ord=np.inf)),
            np.finfo(np.float64).tiny,
        )
        return float(
            np.linalg.norm(matrix - matrix.T, ord=np.inf) / matrix_scale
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
        "symmetry_diagnostics": {
            "world_energy_hessian_relative_asymmetry": relative_asymmetry(
                world_energy_hessian
            ),
            "chart_curvature_relative_asymmetry": relative_asymmetry(
                chart_curvature
            ),
            "chart_energy_hessian_relative_asymmetry": relative_asymmetry(
                chart_energy_hessian
            ),
            "constant_hessian_relative_asymmetry": relative_asymmetry(
                constant_hessian
            ),
            "scaled_hessian_relative_asymmetry": relative_asymmetry(
                scaled_hessian
            ),
            "scaled_hessian_relative_asymmetry_spectral": float(
                np.linalg.norm(scaled_hessian - scaled_hessian.T, ord=2)
                / max(
                    float(np.linalg.norm(scaled_hessian, ord=2)),
                    np.finfo(np.float64).tiny,
                )
            ),
        },
        "free_nodes": free_nodes,
        "coordinate_scale": np.asarray(
            reference_system["coordinate_scale"], dtype=np.float64
        ),
        "residual": np.asarray(reference_system["residual"], dtype=np.float64),
        "residual_scale": float(reference_system["scale"]),
        "relative_residual": float(reference_system["relative_residual"]),
        "residual_component_sum_norm": float(
            reference_system["residual_component_sum_norm"]
        ),
        "residual_cancellation_ratio": float(
            reference_system["residual_cancellation_ratio"]
        ),
        "objective": float(reference_system["objective"]),
        "objective_roundoff_estimate": float(
            reference_system["objective_roundoff_estimate"]
        ),
        "objective_component_abs_sum": float(
            reference_system["objective_component_abs_sum"]
        ),
        "objective_operation_count": int(
            reference_system["objective_operation_count"]
        ),
        "damping_diagonal": np.asarray(terms[4], dtype=np.float64),
        "damping_lower": np.asarray(terms[5], dtype=np.float64),
    }


def implicit_euler_exact_newton_reference_step(
    rod: DiscreteCosseratRod,
    state: RodDynamicState,
    mass_properties: RodMassProperties,
    dt: float,
    *,
    external_force: np.ndarray | None = None,
    gravity: np.ndarray | None = None,
    options: ImplicitEulerOptions | None = None,
) -> RodStepResult:
    """Dense exact-Newton reference step with residual-merit globalization.

    This small-system research solver uses the exact Hessian oracle above and
    a general dense solve, so it does not assume the exact tangent is positive
    definite. Backtracking uses the squared nonlinear-residual merit function.
    It is intentionally separate from the production block-SPD Gauss-Newton
    step; failed solves return the original state unchanged.
    """
    solver_options = ImplicitEulerOptions() if options is None else options
    solver_options.validate()
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    current = _validate_state(rod, state)
    masses = mass_properties.validated(len(current.positions))
    count = len(current.positions)
    force = np.zeros((count, 6), dtype=np.float64)
    if external_force is not None:
        supplied = np.asarray(external_force, dtype=np.float64)
        if supplied.shape != force.shape or not np.all(np.isfinite(supplied)):
            raise ValueError("external_force must be finite with shape (node_count, 6)")
        force += supplied
    if gravity is not None:
        acceleration = np.asarray(gravity, dtype=np.float64)
        if acceleration.shape != (3,) or not np.all(np.isfinite(acceleration)):
            raise ValueError("gravity must be a finite 3D vector")
        force[:, :3] += masses.masses[:, None] * acceleration

    before_energy = float(rod.elastic_energy(
        current.positions, current.rotations
    )["total"])
    before_kinetic = _kinetic_energy(current, masses)
    terms = _prepare_step_terms(
        rod, current, masses, dt, force, solver_options
    )
    damping_diagonal = terms[4]
    damping_lower = terms[5]

    increment = np.zeros((count, 6), dtype=np.float64)
    initial_residual = math.nan
    final_residual = math.nan
    final_relative = math.nan
    maximum_linear_residual = 0.0
    line_search_trials = 0
    iterations = 0
    status = "nonlinear_iteration_limit"
    iteration_history: list[dict[str, float | int | str | bool | None]] = []

    for iteration in range(solver_options.max_iterations + 1):
        try:
            system = assemble_exact_implicit_euler_hessian(
                rod, current, masses, dt,
                external_force=force,
                options=solver_options,
                increment=increment,
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            status = f"assembly_failed: {error}"
            iterations = iteration
            break

        residual = np.asarray(system["residual"], dtype=np.float64).reshape(-1)
        residual_norm = float(np.linalg.norm(residual))
        residual_scale = float(system["residual_scale"])
        tolerance = (
            solver_options.absolute_tolerance
            + solver_options.relative_tolerance * residual_scale
        )
        if math.isnan(initial_residual):
            initial_residual = residual_norm
        final_residual = residual_norm
        final_relative = float(system["relative_residual"])
        if residual_norm <= tolerance:
            iteration_history.append({
                "iteration": iteration,
                "status": "converged",
                "residual_norm": residual_norm,
                "relative_residual": final_relative,
                "residual_scale": residual_scale,
                "tolerance": tolerance,
            })
            status = "converged"
            iterations = iteration
            break
        if iteration == solver_options.max_iterations:
            iteration_history.append({
                "iteration": iteration,
                "status": "nonlinear_iteration_limit",
                "residual_norm": residual_norm,
                "relative_residual": final_relative,
                "residual_scale": residual_scale,
                "tolerance": tolerance,
            })
            status = "nonlinear_iteration_limit"
            iterations = iteration
            break

        hessian = np.asarray(system["hessian"], dtype=np.float64)
        try:
            eigenvalues = np.linalg.eigvalsh(hessian)
        except np.linalg.LinAlgError as error:
            status = f"exact_hessian_spectrum_failed: {error}"
            iterations = iteration
            break
        minimum_eigenvalue = float(eigenvalues[0])
        maximum_eigenvalue = float(eigenvalues[-1])
        try:
            scaled_direction = np.linalg.solve(hessian, -residual)
        except np.linalg.LinAlgError as error:
            iteration_history.append({
                "iteration": iteration,
                "status": "exact_linear_solve_failed",
                "residual_norm": residual_norm,
                "relative_residual": final_relative,
                "error": str(error),
                "exact_hessian_min_eigenvalue": minimum_eigenvalue,
                "exact_hessian_max_eigenvalue": maximum_eigenvalue,
            })
            status = f"exact_linear_solve_failed: {error}"
            iterations = iteration
            break
        if not np.all(np.isfinite(scaled_direction)):
            status = "non_finite_exact_newton_direction"
            iterations = iteration
            break

        linear_residual = hessian @ scaled_direction + residual
        linear_relative_residual = float(
            np.linalg.norm(linear_residual)
            / max(residual_norm, np.finfo(np.float64).tiny)
        )
        maximum_linear_residual = max(
            maximum_linear_residual, linear_relative_residual
        )
        if (
            not np.isfinite(linear_relative_residual)
            or linear_relative_residual > 5e-9
        ):
            status = "exact_linear_true_residual_failed"
            iterations = iteration
            break

        merit_directional_derivative = float(
            np.dot(residual, hessian @ scaled_direction)
        )
        if (
            not np.isfinite(merit_directional_derivative)
            or merit_directional_derivative >= 0.0
        ):
            status = "non_descent_residual_merit_direction"
            iterations = iteration
            break

        free_nodes = np.asarray(system["free_nodes"], dtype=np.int64)
        coordinate_scale = np.asarray(system["coordinate_scale"], dtype=np.float64)
        direction = np.zeros_like(increment)
        direction[free_nodes] = (
            scaled_direction.reshape(len(free_nodes), 6)
            * coordinate_scale[None, :]
        )

        accepted = False
        step_length = 1.0
        line_search_this_iteration = 0
        merit = 0.5 * residual_norm**2
        candidate_residual_norm: float | None = None
        merit_bound: float | None = None
        last_step_length = 0.0
        for _ in range(solver_options.max_line_search_iterations):
            line_search_trials += 1
            line_search_this_iteration += 1
            last_step_length = step_length
            candidate = increment + step_length * direction
            try:
                candidate_system = assemble_implicit_euler_newton_system(
                    rod, current, masses, dt,
                    external_force=force,
                    options=solver_options,
                    increment=candidate,
                )
                candidate_residual = np.asarray(
                    candidate_system["residual"], dtype=np.float64
                ).reshape(-1)
                candidate_residual_norm = float(np.linalg.norm(candidate_residual))
                candidate_merit = 0.5 * candidate_residual_norm**2
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                candidate_residual_norm = None
                candidate_merit = math.inf
            merit_bound = (1.0 - 2.0 * solver_options.armijo * step_length) * merit
            if np.isfinite(candidate_merit) and candidate_merit <= merit_bound:
                increment = candidate
                accepted = True
                break
            step_length *= solver_options.backtracking

        iteration_history.append({
            "iteration": iteration,
            "status": "accepted" if accepted else "line_search_failed",
            "residual_norm": residual_norm,
            "relative_residual": final_relative,
            "residual_scale": residual_scale,
            "tolerance": tolerance,
            "linear_relative_residual": linear_relative_residual,
            "merit_directional_derivative": merit_directional_derivative,
            "exact_hessian_min_eigenvalue": minimum_eigenvalue,
            "exact_hessian_max_eigenvalue": maximum_eigenvalue,
            "exact_hessian_condition_number": (
                maximum_eigenvalue / minimum_eigenvalue
                if minimum_eigenvalue > 0.0 else None
            ),
            "step_length": last_step_length,
            "line_search_trials": line_search_this_iteration,
            "candidate_residual_norm": candidate_residual_norm,
            "residual_merit_bound": merit_bound,
        })
        if not accepted:
            status = "line_search_failed"
            iterations = iteration
            break

    if status != "converged":
        if math.isnan(initial_residual):
            initial_residual = math.inf
        if math.isnan(final_residual):
            final_residual = math.inf
        if math.isnan(final_relative):
            final_relative = math.inf
        diagnostics = StepDiagnostics(
            status, iterations, initial_residual, final_residual, final_relative,
            maximum_linear_residual, line_search_trials, before_energy, before_energy,
            before_kinetic, before_kinetic, 0.0, 0.0, 0.0,
            tuple(iteration_history),
        )
        return RodStepResult(False, current, diagnostics)

    try:
        positions, rotations = _configuration_from_increment(
            rod, current, increment, solver_options.rotation_chart_limit
        )
        new_velocity = increment / dt
        if not np.all(np.isfinite(new_velocity)):
            raise FloatingPointError("updated velocity became non-finite")
        updated = RodDynamicState(
            positions,
            rotations,
            new_velocity[:, :3].copy(),
            new_velocity[:, 3:].copy(),
            current.time + dt,
        )
        after_energy = float(rod.elastic_energy(
            positions, rotations
        )["total"])
        after_kinetic = _kinetic_energy(updated, masses)
        velocity = new_velocity
        damping_action = block_tridiagonal_matvec(
            damping_diagonal, damping_lower, velocity
        )
        damping_dissipation = dt * float(np.sum(velocity * damping_action))
        external_work = float(np.sum(force * increment))
        if (
            not np.isfinite(after_energy)
            or not np.isfinite(after_kinetic)
            or not np.isfinite(damping_dissipation)
            or damping_dissipation < -1e-10
            or not np.isfinite(external_work)
        ):
            raise FloatingPointError("non-finite or non-dissipative step diagnostic")
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        diagnostics = StepDiagnostics(
            f"commit_failed: {error}", iterations, initial_residual, final_residual,
            final_relative, maximum_linear_residual, line_search_trials,
            before_energy, before_energy, before_kinetic, before_kinetic,
            0.0, 0.0, 0.0, tuple(iteration_history),
        )
        return RodStepResult(False, current, diagnostics)

    mechanical_change = (
        after_energy + after_kinetic
    ) - (before_energy + before_kinetic)
    diagnostics = StepDiagnostics(
        "converged", iterations, initial_residual, final_residual, final_relative,
        maximum_linear_residual, line_search_trials, before_energy, after_energy,
        before_kinetic, after_kinetic, max(0.0, damping_dissipation),
        external_work, mechanical_change, tuple(iteration_history),
    )
    return RodStepResult(True, updated, diagnostics)
