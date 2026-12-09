from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.strand_dynamics.cosserat_contact import (
    segment_contact_energy,
    segment_contact_gauss_newton_hessian,
    segment_contact_gradient,
    segment_contact_distance_gradient,
)
from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    RodMassProperties,
    block_tridiagonal_matvec,
    _configuration_from_increment,
    _kinetic_energy,
    _validate_state,
    assemble_implicit_euler_newton_system,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod


@dataclass(frozen=True)
class SegmentContact:
    first_nodes: tuple[int, int]
    second_nodes: tuple[int, int]
    effective_radius: float
    penalty_stiffness: float


def _dense_from_path_bands(
    diagonal: np.ndarray,
    lower: np.ndarray,
) -> np.ndarray:
    blocks = np.asarray(diagonal, dtype=np.float64)
    links = np.asarray(lower, dtype=np.float64)
    if blocks.ndim != 3 or blocks.shape[1:] != (6, 6) or len(blocks) < 1:
        raise ValueError("diagonal must have shape (free_node_count, 6, 6)")
    if links.shape != (len(blocks) - 1, 6, 6):
        raise ValueError("lower must have shape (free_node_count - 1, 6, 6)")
    result = np.zeros((6 * len(blocks), 6 * len(blocks)), dtype=np.float64)
    for node in range(len(blocks)):
        current = slice(6 * node, 6 * (node + 1))
        result[current, current] = blocks[node]
        if node + 1 < len(blocks):
            following = slice(6 * (node + 1), 6 * (node + 2))
            result[following, current] = links[node]
            result[current, following] = links[node].T
    return result


def assemble_contact_augmented_newton_system(
    rod: DiscreteCosseratRod,
    state: RodDynamicState,
    mass_properties: RodMassProperties,
    dt: float,
    contacts: tuple[SegmentContact, ...],
    *,
    external_force: np.ndarray | None = None,
    gravity: np.ndarray | None = None,
    options: ImplicitEulerOptions | None = None,
    increment: np.ndarray | None = None,
) -> dict[str, np.ndarray | float | tuple[SegmentContact, ...]]:
    """Assemble a dense reference Newton system with segment-contact GN terms.

    This augments the existing contact-free implicit-Euler residual and path
    Hessian. It is an assembly/linear-solve oracle, not a full contact time step.
    """
    contact_items = tuple(contacts)
    base = assemble_implicit_euler_newton_system(
        rod,
        state,
        mass_properties,
        dt,
        external_force=external_force,
        gravity=gravity,
        options=options,
        increment=increment,
    )
    node_count = len(state.positions)
    delta = (
        np.zeros((node_count, 6), dtype=np.float64)
        if increment is None
        else np.asarray(increment, dtype=np.float64)
    )
    if delta.shape != (node_count, 6) or not np.all(np.isfinite(delta)):
        raise ValueError("increment must be finite with shape (node_count, 6)")
    positions = np.asarray(state.positions, dtype=np.float64) + delta[:, :3]

    contact_energy = 0.0
    contact_gradient = np.zeros((node_count, 3), dtype=np.float64)
    contact_hessian = np.zeros((3 * node_count, 3 * node_count), dtype=np.float64)
    contact_factors: list[tuple[float, np.ndarray]] = []
    free_nodes = np.asarray(base["free_nodes"], dtype=np.int64)
    coordinate_scale = np.asarray(base["coordinate_scale"], dtype=np.float64)
    for contact in contact_items:
        arguments = dict(
            effective_radius=contact.effective_radius,
            penalty_stiffness=contact.penalty_stiffness,
        )
        pair_energy = segment_contact_energy(
            positions, contact.first_nodes, contact.second_nodes, **arguments
        )
        contact_energy += pair_energy
        contact_gradient += segment_contact_gradient(
            positions, contact.first_nodes, contact.second_nodes, **arguments
        )
        contact_hessian += segment_contact_gauss_newton_hessian(
            positions, contact.first_nodes, contact.second_nodes, **arguments
        )
        if pair_energy > 0.0:
            distance_gradient = segment_contact_distance_gradient(
                positions, contact.first_nodes, contact.second_nodes, **arguments
            )
            generalized_gradient = np.zeros((node_count, 6), dtype=np.float64)
            generalized_gradient[:, :3] = distance_gradient
            scaled_factor = (
                generalized_gradient[free_nodes] * coordinate_scale[None, :]
            ).reshape(-1)
            contact_factors.append((dt**2 * contact.penalty_stiffness, scaled_factor))

    dense = _dense_from_path_bands(base["diagonal"], base["lower"])
    full_contact_hessian = np.zeros((6 * node_count, 6 * node_count), dtype=np.float64)
    position_dofs = np.array(
        [6 * node + axis for node in range(node_count) for axis in range(3)],
        dtype=np.int64,
    )
    full_contact_hessian[np.ix_(position_dofs, position_dofs)] = contact_hessian
    free_dofs = np.array(
        [6 * node + dof for node in free_nodes for dof in range(6)],
        dtype=np.int64,
    )
    reduced_contact_hessian = full_contact_hessian[np.ix_(free_dofs, free_dofs)]
    scale_vector = np.tile(coordinate_scale, len(free_nodes))
    dense += dt**2 * (
        reduced_contact_hessian * scale_vector[:, None] * scale_vector[None, :]
    )

    contact_gradient_generalized = np.zeros((node_count, 6), dtype=np.float64)
    contact_gradient_generalized[:, :3] = contact_gradient
    reduced_gradient = contact_gradient_generalized[free_nodes]
    scaled_gradient = reduced_gradient * coordinate_scale[None, :]
    residual = np.asarray(base["residual"]).reshape(len(free_nodes), 6).copy()
    residual += dt**2 * scaled_gradient
    rhs = -residual.reshape(-1)
    objective = float(base["objective"]) + dt**2 * contact_energy
    scale = max(
        float(base["scale"]),
        dt**2 * float(np.linalg.norm(scaled_gradient)),
        np.finfo(np.float64).tiny,
    )
    if (
        not np.all(np.isfinite(dense))
        or not np.all(np.isfinite(residual))
        or not np.isfinite(objective)
        or not np.isfinite(scale)
    ):
        raise FloatingPointError("contact-augmented Newton system became non-finite")
    symmetry_error = float(np.max(np.abs(dense - dense.T)))
    symmetry_scale = max(1.0, float(np.max(np.abs(dense))))
    if symmetry_error > 1e-10 * symmetry_scale:
        raise ValueError("contact-augmented Newton matrix lost symmetry")

    return {
        "matrix": dense,
        "rhs": rhs,
        "residual": residual,
        "free_nodes": free_nodes,
        "coordinate_scale": coordinate_scale,
        "objective": objective,
        "contact_energy": contact_energy,
        "contact_gradient": contact_gradient,
        "contact_hessian": contact_hessian,
        "contact_factors": tuple(contact_factors),
        "preconditioner_diagonal": np.asarray(base["diagonal"], dtype=np.float64),
        "preconditioner_lower": np.asarray(base["lower"], dtype=np.float64),
        "scale": scale,
        "relative_residual": float(np.linalg.norm(residual) / scale),
        "contacts": contact_items,
    }


def solve_contact_augmented_spd(
    system: dict[str, np.ndarray | float | tuple[SegmentContact, ...]],
    *,
    true_residual_tolerance: float = 1e-9,
) -> tuple[np.ndarray, float]:
    """Solve the dense SPD reference system and verify its recomputed residual."""
    if not np.isfinite(true_residual_tolerance) or true_residual_tolerance <= 0.0:
        raise ValueError("true_residual_tolerance must be finite and positive")
    matrix = np.asarray(system["matrix"], dtype=np.float64)
    rhs = np.asarray(system["rhs"], dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or rhs.shape != (matrix.shape[0],):
        raise ValueError("contact-augmented matrix and rhs dimensions are incompatible")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(rhs)):
        raise ValueError("contact-augmented linear system must be finite")
    try:
        factor = np.linalg.cholesky(matrix)
        solution = np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))
    except np.linalg.LinAlgError as error:
        raise np.linalg.LinAlgError(
            "contact-augmented Gauss-Newton matrix is not positive definite"
        ) from error
    residual = matrix @ solution - rhs
    denominator = max(float(np.linalg.norm(rhs)), np.finfo(np.float64).tiny)
    relative_residual = float(np.linalg.norm(residual) / denominator)
    if not np.all(np.isfinite(solution)) or not np.isfinite(relative_residual):
        raise FloatingPointError("contact-augmented solve produced non-finite values")
    if relative_residual > true_residual_tolerance:
        raise ArithmeticError(
            f"contact-augmented true residual {relative_residual:.6e} exceeds "
            f"tolerance {true_residual_tolerance:.6e}"
        )
    return solution, relative_residual


@dataclass(frozen=True)
class ContactStepDiagnostics:
    status: str
    iterations: int
    initial_residual: float
    final_residual: float
    final_relative_residual: float
    maximum_linear_relative_residual: float
    line_search_trials: int
    contact_energy_before: float
    contact_energy_after: float
    mechanical_energy_change: float


@dataclass(frozen=True)
class ContactRodStepResult:
    success: bool
    state: RodDynamicState
    diagnostics: ContactStepDiagnostics


def implicit_euler_step_with_contacts(
    rod: DiscreteCosseratRod,
    state: RodDynamicState,
    mass_properties: RodMassProperties,
    dt: float,
    contacts: tuple[SegmentContact, ...],
    *,
    external_force: np.ndarray | None = None,
    gravity: np.ndarray | None = None,
    options: ImplicitEulerOptions | None = None,
) -> ContactRodStepResult:
    """Transactional contact-coupled backward-Euler reference step.

    The nonlinear residual includes the frictionless segment penalty gradient;
    the dense Newton matrix adds its PSD Gauss-Newton tangent to the rod path
    Hessian. This deliberately small-system reference is not a production
    sparse solver and does not cover friction or contact feature transitions.
    """
    solver_options = ImplicitEulerOptions() if options is None else options
    solver_options.validate()
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    current = _validate_state(rod, state)
    masses = mass_properties.validated(len(current.positions))
    contact_items = tuple(contacts)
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

    before_elastic = float(rod.elastic_energy(current.positions, current.rotations)["total"])
    before_kinetic = _kinetic_energy(current, masses)
    before_contact = sum(
        segment_contact_energy(
            current.positions, item.first_nodes, item.second_nodes,
            effective_radius=item.effective_radius,
            penalty_stiffness=item.penalty_stiffness,
        )
        for item in contact_items
    )
    increment = np.zeros((count, 6), dtype=np.float64)
    initial_residual = np.inf
    final_residual = np.inf
    final_relative = np.inf
    maximum_linear_residual = 0.0
    line_search_trials = 0
    iterations = 0
    status = "nonlinear_iteration_limit"

    for iteration in range(solver_options.max_iterations + 1):
        try:
            system = assemble_contact_augmented_newton_system(
                rod, current, masses, dt, contact_items,
                external_force=force, options=solver_options, increment=increment,
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            status = f"assembly_failed: {error}"
            iterations = iteration
            break
        residual = np.asarray(system["residual"], dtype=np.float64).reshape(-1)
        residual_norm = float(np.linalg.norm(residual))
        scale = float(system["scale"])
        tolerance = solver_options.absolute_tolerance + solver_options.relative_tolerance * scale
        if iteration == 0:
            initial_residual = residual_norm
        final_residual = residual_norm
        final_relative = float(system["relative_residual"])
        if residual_norm <= tolerance:
            status = "converged"
            iterations = iteration
            break
        if iteration == solver_options.max_iterations:
            status = "nonlinear_iteration_limit"
            iterations = iteration
            break
        try:
            scaled_direction, linear_residual, _ = solve_contact_augmented_pcg(
                system,
                relative_tolerance=5e-10,
                max_iterations=max(100, 10 * len(np.asarray(system["rhs"]))),
            )
        except (ValueError, FloatingPointError, ArithmeticError, np.linalg.LinAlgError) as error:
            status = f"linear_solve_failed: {error}"
            iterations = iteration
            break
        maximum_linear_residual = max(maximum_linear_residual, linear_residual)
        scaled_direction = scaled_direction.reshape(-1, 6)
        coordinate_scale = np.asarray(system["coordinate_scale"], dtype=np.float64)
        direction = np.zeros_like(increment)
        direction[np.asarray(system["free_nodes"], dtype=np.int64)] = (
            scaled_direction * coordinate_scale[None, :]
        )
        directional_derivative = float(np.dot(residual, scaled_direction.reshape(-1)))
        if not np.isfinite(directional_derivative) or directional_derivative >= 0.0:
            status = "non_descent_newton_direction"
            iterations = iteration
            break

        accepted = False
        step_length = 1.0
        for _ in range(solver_options.max_line_search_iterations):
            line_search_trials += 1
            candidate = increment + step_length * direction
            try:
                candidate_system = assemble_contact_augmented_newton_system(
                    rod, current, masses, dt, contact_items,
                    external_force=force, options=solver_options, increment=candidate,
                )
                candidate_objective = float(candidate_system["objective"])
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                candidate_objective = np.inf
            armijo_bound = float(system["objective"]) + (
                solver_options.armijo * step_length * directional_derivative
            )
            if np.isfinite(candidate_objective) and candidate_objective <= armijo_bound:
                increment = candidate
                accepted = True
                break
            step_length *= solver_options.backtracking
        if not accepted:
            status = "line_search_failed"
            iterations = iteration
            break

    if status != "converged":
        diagnostics = ContactStepDiagnostics(
            status, iterations, initial_residual, final_residual, final_relative,
            maximum_linear_residual, line_search_trials,
            before_contact, before_contact, 0.0,
        )
        return ContactRodStepResult(False, current, diagnostics)

    try:
        positions, rotations = _configuration_from_increment(
            rod, current, increment, solver_options.rotation_chart_limit
        )
        velocity = increment / dt
        if not np.all(np.isfinite(velocity)):
            raise FloatingPointError("updated generalized velocity became non-finite")
        updated = RodDynamicState(
            positions, rotations, velocity[:, :3].copy(), velocity[:, 3:].copy(),
            current.time + dt,
        )
        after_elastic = float(rod.elastic_energy(positions, rotations)["total"])
        after_kinetic = _kinetic_energy(updated, masses)
        after_contact = sum(
            segment_contact_energy(
                positions, item.first_nodes, item.second_nodes,
                effective_radius=item.effective_radius,
                penalty_stiffness=item.penalty_stiffness,
            )
            for item in contact_items
        )
        mechanical_change = (
            after_elastic + after_kinetic + after_contact
            - before_elastic - before_kinetic - before_contact
        )
        if not np.all(np.isfinite((after_elastic, after_kinetic, after_contact, mechanical_change))):
            raise FloatingPointError("committed contact-step diagnostics became non-finite")
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        diagnostics = ContactStepDiagnostics(
            f"commit_failed: {error}", iterations, initial_residual, final_residual,
            final_relative, maximum_linear_residual, line_search_trials,
            before_contact, before_contact, 0.0,
        )
        return ContactRodStepResult(False, current, diagnostics)

    diagnostics = ContactStepDiagnostics(
        "converged", iterations, initial_residual, final_residual, final_relative,
        maximum_linear_residual, line_search_trials, before_contact, after_contact,
        mechanical_change,
    )
    return ContactRodStepResult(True, updated, diagnostics)


def apply_contact_augmented_operator(
    vector: np.ndarray,
    diagonal: np.ndarray,
    lower: np.ndarray,
    contact_factors: tuple[tuple[float, np.ndarray], ...],
) -> np.ndarray:
    """Matrix-free path operator plus low-rank contact Gauss-Newton terms."""
    values = np.asarray(vector, dtype=np.float64)
    result = block_tridiagonal_matvec(diagonal, lower, values)
    flat = values.reshape(-1)
    output = result.reshape(-1).copy()
    for coefficient, factor in contact_factors:
        direction = np.asarray(factor, dtype=np.float64)
        if not np.isfinite(coefficient) or coefficient < 0.0:
            raise ValueError("contact factor coefficient must be finite and non-negative")
        if direction.shape != flat.shape or not np.all(np.isfinite(direction)):
            raise ValueError("contact factor has an incompatible shape or non-finite values")
        output += coefficient * direction * float(np.dot(direction, flat))
    if not np.all(np.isfinite(output)):
        raise FloatingPointError("matrix-free contact operator became non-finite")
    return output.reshape(values.shape)



def _factor_path_preconditioner(
    diagonal: np.ndarray,
    lower: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    blocks = np.asarray(diagonal, dtype=np.float64)
    links = np.asarray(lower, dtype=np.float64)
    if blocks.ndim != 3 or blocks.shape[1:] != (6, 6) or len(blocks) < 1:
        raise ValueError("preconditioner diagonal must have shape (n, 6, 6)")
    if links.shape != (len(blocks) - 1, 6, 6):
        raise ValueError("preconditioner lower blocks have an incompatible shape")
    if not np.all(np.isfinite(blocks)) or not np.all(np.isfinite(links)):
        raise ValueError("preconditioner blocks must be finite")
    for block in blocks:
        scale = max(1.0, float(np.max(np.abs(block))))
        if float(np.max(np.abs(block - block.T))) > 1e-10 * scale:
            raise ValueError("preconditioner diagonal blocks must be symmetric")
    cholesky = np.empty_like(blocks)
    multipliers = np.empty_like(links)
    schur = 0.5 * (blocks[0] + blocks[0].T)
    try:
        cholesky[0] = np.linalg.cholesky(schur)
        for index in range(len(blocks) - 1):
            multipliers[index] = np.linalg.solve(
                schur, links[index].T
            ).T
            next_schur = blocks[index + 1] - multipliers[index] @ links[index].T
            scale = max(1.0, float(np.max(np.abs(next_schur))))
            if float(np.max(np.abs(next_schur - next_schur.T))) > 1e-10 * scale:
                raise ValueError("preconditioner Schur complement lost symmetry")
            schur = 0.5 * (next_schur + next_schur.T)
            cholesky[index + 1] = np.linalg.cholesky(schur)
    except np.linalg.LinAlgError as error:
        raise np.linalg.LinAlgError("path preconditioner has a non-positive Schur pivot") from error
    return cholesky, multipliers


def _solve_factored_path_preconditioner(
    factorization: tuple[np.ndarray, np.ndarray],
    rhs: np.ndarray,
) -> np.ndarray:
    cholesky, multipliers = factorization
    values = np.asarray(rhs, dtype=np.float64)
    count = len(cholesky)
    if values.shape not in ((count, 6), (count * 6,)) or not np.all(np.isfinite(values)):
        raise ValueError("preconditioner rhs has an incompatible shape or non-finite values")
    shape = values.shape
    blocks = values.reshape(count, 6)
    forward = np.empty_like(blocks)
    for index in range(count):
        value = blocks[index].copy()
        if index > 0:
            value -= multipliers[index - 1] @ forward[index - 1]
        forward[index] = value
    diagonal_solution = np.empty_like(blocks)
    for index in range(count):
        intermediate = np.linalg.solve(cholesky[index], forward[index])
        diagonal_solution[index] = np.linalg.solve(cholesky[index].T, intermediate)
    solution = diagonal_solution.copy()
    for index in range(count - 2, -1, -1):
        solution[index] -= multipliers[index].T @ solution[index + 1]
    if not np.all(np.isfinite(solution)):
        raise FloatingPointError("factored path preconditioner produced non-finite values")
    return solution.reshape(shape)


def solve_contact_augmented_pcg(
    system: dict[str, object],
    *,
    relative_tolerance: float = 1e-10,
    max_iterations: int = 1000,
) -> tuple[np.ndarray, float, int]:
    """PCG with the existing SPD path LDLT as preconditioner.

    Contact contributions are applied as rank-one updates without assembling
    a global sparse matrix. The preconditioner is the contact-free path block
    matrix and must itself pass the existing no-pivot SPD factorization.
    """
    if not np.isfinite(relative_tolerance) or relative_tolerance <= 0.0:
        raise ValueError("relative_tolerance must be finite and positive")
    if not isinstance(max_iterations, int) or isinstance(max_iterations, bool) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    diagonal = np.asarray(system["preconditioner_diagonal"], dtype=np.float64)
    lower = np.asarray(system["preconditioner_lower"], dtype=np.float64)
    rhs = np.asarray(system["rhs"], dtype=np.float64)
    factors = tuple(system["contact_factors"])
    if rhs.ndim != 1 or not np.all(np.isfinite(rhs)):
        raise ValueError("rhs must be a finite flat vector")
    denominator = max(float(np.linalg.norm(rhs)), np.finfo(np.float64).tiny)
    if float(np.linalg.norm(rhs)) == 0.0:
        return np.zeros_like(rhs), 0.0, 0

    def apply(vector: np.ndarray) -> np.ndarray:
        return apply_contact_augmented_operator(vector, diagonal, lower, factors)

    factorization = _factor_path_preconditioner(diagonal, lower)

    def precondition(vector: np.ndarray) -> np.ndarray:
        return _solve_factored_path_preconditioner(factorization, vector)

    solution = np.zeros_like(rhs)
    residual = rhs.copy()
    preconditioned = precondition(residual)
    rz = float(np.dot(residual, preconditioned))
    if not np.isfinite(rz) or rz <= 0.0:
        raise ArithmeticError("path preconditioner is not positive definite")
    direction = preconditioned.copy()
    for iteration in range(1, max_iterations + 1):
        product = apply(direction)
        curvature = float(np.dot(direction, product))
        if not np.isfinite(curvature) or curvature <= 0.0:
            raise ArithmeticError("contact-augmented operator is not positive definite")
        alpha = rz / curvature
        solution += alpha * direction
        residual = rhs - apply(solution)
        relative_residual = float(np.linalg.norm(residual) / denominator)
        if not np.isfinite(relative_residual):
            raise FloatingPointError("PCG true residual became non-finite")
        if relative_residual <= relative_tolerance:
            return solution, relative_residual, iteration
        next_preconditioned = precondition(residual)
        next_rz = float(np.dot(residual, next_preconditioned))
        if not np.isfinite(next_rz) or next_rz <= 0.0:
            raise ArithmeticError("preconditioned residual lost positive definiteness")
        beta = next_rz / rz
        direction = next_preconditioned + beta * direction
        preconditioned = next_preconditioned
        rz = next_rz
    final_residual = float(np.linalg.norm(rhs - apply(solution)) / denominator)
    raise ArithmeticError(
        f"PCG reached {max_iterations} iterations with true relative residual "
        f"{final_residual:.6e}"
    )
