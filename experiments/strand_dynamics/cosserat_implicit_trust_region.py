from __future__ import annotations

import math

import numpy as np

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
)
from experiments.strand_dynamics.cosserat_implicit_exact_hessian import (
    assemble_exact_implicit_euler_hessian,
)
from experiments.strand_dynamics.cosserat_quadratic_trust_region import (
    solve_quadratic_trust_region,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod


def implicit_euler_exact_trust_region_reference_step(
    rod: DiscreteCosseratRod,
    state: RodDynamicState,
    mass_properties: RodMassProperties,
    dt: float,
    *,
    external_force: np.ndarray | None = None,
    gravity: np.ndarray | None = None,
    options: ImplicitEulerOptions | None = None,
    initial_radius: float = 1.0,
    maximum_radius: float = 100.0,
    minimum_radius: float = 1e-10,
    acceptance_threshold: float = 0.1,
) -> RodStepResult:
    """Dense exact-Hessian implicit-Euler reference with objective trust regions.

    The quadratic subproblem is solved globally, including indefinite-Hessian
    hard cases. Actual/predicted reduction is measured using the same nonlinear
    implicit-Euler objective. This is a small-system research reference.
    """
    solver_options = ImplicitEulerOptions() if options is None else options
    solver_options.validate()
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if (
        not np.isfinite(initial_radius) or initial_radius <= 0.0
        or not np.isfinite(maximum_radius) or maximum_radius < initial_radius
        or not np.isfinite(minimum_radius) or minimum_radius <= 0.0
        or minimum_radius >= initial_radius
        or not np.isfinite(acceptance_threshold)
        or not 0.0 < acceptance_threshold < 0.25
    ):
        raise ValueError("invalid trust-region radius or acceptance parameters")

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

    before_energy = float(rod.elastic_energy(current.positions, current.rotations)["total"])
    before_kinetic = _kinetic_energy(current, masses)
    terms = _prepare_step_terms(rod, current, masses, dt, force, solver_options)
    damping_diagonal, damping_lower = terms[4], terms[5]
    increment = np.zeros((count, 6), dtype=np.float64)
    radius = float(initial_radius)
    initial_residual = math.nan
    final_residual = math.nan
    final_relative = math.nan
    maximum_linear_residual = 0.0
    iterations = 0
    accepted_steps = 0
    rejected_steps = 0
    status = "nonlinear_iteration_limit"
    history: list[dict[str, float | int | str | bool | None]] = []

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

        gradient = np.asarray(system["residual"], dtype=np.float64).reshape(-1)
        residual_norm = float(np.linalg.norm(gradient))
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
            history.append({
                "iteration": iteration,
                "status": "converged",
                "residual_norm": residual_norm,
                "relative_residual": final_relative,
                "radius": radius,
            })
            status = "converged"
            iterations = iteration
            break
        if iteration == solver_options.max_iterations:
            status = "nonlinear_iteration_limit"
            iterations = iteration
            break

        try:
            subproblem = solve_quadratic_trust_region(
                np.asarray(system["hessian"], dtype=np.float64),
                gradient,
                radius,
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            status = f"trust_region_subproblem_failed: {error}"
            iterations = iteration
            break

        linear_relative_residual = (
            subproblem.stationarity_norm
            / max(residual_norm, np.finfo(np.float64).tiny)
        )
        maximum_linear_residual = max(
            maximum_linear_residual, linear_relative_residual
        )
        model_scale = max(
            1.0,
            residual_norm * subproblem.step_norm,
            float(np.linalg.norm(system["hessian"], ord=2))
            * subproblem.step_norm**2,
        )
        if (
            subproblem.stationarity_norm > 2e-8 * model_scale
            or not np.isfinite(subproblem.predicted_reduction)
            or subproblem.predicted_reduction <= 0.0
        ):
            status = "trust_region_model_invalid"
            iterations = iteration
            break

        free_nodes = np.asarray(system["free_nodes"], dtype=np.int64)
        coordinate_scale = np.asarray(system["coordinate_scale"], dtype=np.float64)
        direction = np.zeros_like(increment)
        direction[free_nodes] = (
            subproblem.step.reshape(len(free_nodes), 6)
            * coordinate_scale[None, :]
        )
        objective_before = float(system["objective"])
        candidate = increment + direction
        candidate_objective: float | None = None
        actual_reduction = -math.inf
        ratio = -math.inf
        try:
            candidate_system = assemble_implicit_euler_newton_system(
                rod, current, masses, dt,
                external_force=force,
                options=solver_options,
                increment=candidate,
            )
            candidate_objective = float(candidate_system["objective"])
            actual_reduction = objective_before - candidate_objective
            ratio = actual_reduction / subproblem.predicted_reduction
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            pass

        old_radius = radius
        if not np.isfinite(ratio) or ratio < 0.25:
            radius = max(minimum_radius, 0.25 * radius)
        elif ratio > 0.75 and subproblem.step_norm >= 0.8 * old_radius:
            radius = min(maximum_radius, 2.0 * radius)

        accepted = bool(
            np.isfinite(ratio)
            and ratio > acceptance_threshold
            and actual_reduction > 0.0
        )
        if accepted:
            increment = candidate
            accepted_steps += 1
        else:
            rejected_steps += 1

        history.append({
            "iteration": iteration,
            "status": "accepted" if accepted else "rejected",
            "residual_norm": residual_norm,
            "relative_residual": final_relative,
            "objective_before": objective_before,
            "candidate_objective": candidate_objective,
            "actual_reduction": actual_reduction,
            "predicted_reduction": subproblem.predicted_reduction,
            "reduction_ratio": ratio,
            "radius_before": old_radius,
            "radius_after": radius,
            "step_norm": subproblem.step_norm,
            "multiplier": subproblem.multiplier,
            "minimum_hessian_eigenvalue": subproblem.minimum_eigenvalue,
            "hard_case": subproblem.hard_case,
            "subproblem_stationarity_norm": subproblem.stationarity_norm,
        })
        iterations = iteration + 1
        if not accepted and radius <= minimum_radius:
            status = "trust_region_radius_exhausted"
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
            maximum_linear_residual, accepted_steps + rejected_steps,
            before_energy, before_energy, before_kinetic, before_kinetic,
            0.0, 0.0, 0.0, tuple(history),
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
            positions, rotations, new_velocity[:, :3].copy(),
            new_velocity[:, 3:].copy(), current.time + dt,
        )
        after_energy = float(rod.elastic_energy(positions, rotations)["total"])
        after_kinetic = _kinetic_energy(updated, masses)
        damping_action = block_tridiagonal_matvec(
            damping_diagonal, damping_lower, new_velocity
        )
        damping_dissipation = dt * float(np.sum(new_velocity * damping_action))
        external_work = float(np.sum(force * increment))
        if (
            not np.isfinite(after_energy) or not np.isfinite(after_kinetic)
            or not np.isfinite(damping_dissipation) or damping_dissipation < -1e-10
            or not np.isfinite(external_work)
        ):
            raise FloatingPointError("non-finite or non-dissipative step diagnostic")
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        diagnostics = StepDiagnostics(
            f"commit_failed: {error}", iterations, initial_residual, final_residual,
            final_relative, maximum_linear_residual, accepted_steps + rejected_steps,
            before_energy, before_energy, before_kinetic, before_kinetic,
            0.0, 0.0, 0.0, tuple(history),
        )
        return RodStepResult(False, current, diagnostics)

    mechanical_change = (after_energy + after_kinetic) - (before_energy + before_kinetic)
    diagnostics = StepDiagnostics(
        "converged", iterations, initial_residual, final_residual, final_relative,
        maximum_linear_residual, accepted_steps + rejected_steps,
        before_energy, after_energy, before_kinetic, after_kinetic,
        max(0.0, damping_dissipation), external_work, mechanical_change,
        tuple(history),
    )
    return RodStepResult(True, updated, diagnostics)
