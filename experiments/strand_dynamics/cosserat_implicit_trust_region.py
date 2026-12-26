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
from experiments.strand_dynamics.cosserat_residual_trust_region import (
    solve_residual_trust_region,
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
    radius_shrink_threshold: float = 0.25,
    radius_growth_threshold: float = 0.75,
    radius_shrink_factor: float = 0.25,
    radius_growth_factor: float = 2.0,
    merit_mode: str = "objective",
) -> RodStepResult:
    """Dense exact-Jacobian implicit-Euler reference with trust-region globalization.

    Objective mode solves the exact-Hessian quadratic model, including indefinite
    hard cases, and accepts by actual/predicted objective reduction. Residual mode
    solves the least-squares model min ||r + H p|| using the exact residual
    Jacobian H and accepts by squared-residual reduction. Radius-update
    thresholds and factors are configurable for controlled globalization
    experiments; a growth threshold above one delays expansion until actual
    reduction exceeds the model prediction. Both modes are dense research
    references.
    """
    solver_options = ImplicitEulerOptions() if options is None else options
    solver_options.validate()
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if merit_mode not in ("objective", "residual"):
        raise ValueError("merit_mode must be 'objective' or 'residual'")
    if (
        not np.isfinite(initial_radius) or initial_radius <= 0.0
        or not np.isfinite(maximum_radius) or maximum_radius < initial_radius
        or not np.isfinite(minimum_radius) or minimum_radius <= 0.0
        or minimum_radius >= initial_radius
        or not np.isfinite(acceptance_threshold)
        or not 0.0 < acceptance_threshold < 0.25
        or not np.isfinite(radius_shrink_threshold)
        or radius_shrink_threshold < 0.0
        or not np.isfinite(radius_growth_threshold)
        or radius_growth_threshold <= radius_shrink_threshold
        or not np.isfinite(radius_shrink_factor)
        or not 0.0 < radius_shrink_factor < 1.0
        or not np.isfinite(radius_growth_factor)
        or radius_growth_factor <= 1.0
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

        hessian = np.asarray(system["hessian"], dtype=np.float64)
        try:
            if merit_mode == "objective":
                subproblem = solve_quadratic_trust_region(
                    hessian, gradient, radius
                )
                minimum_hessian_eigenvalue = subproblem.minimum_eigenvalue
                hard_case = subproblem.hard_case
                subproblem_numerical_rank = None
                subproblem_gradient_norm = float(np.linalg.norm(gradient))
                subproblem_operator_norm = float(
                    np.linalg.norm(hessian, ord=2)
                )
                model_scale = max(
                    subproblem_gradient_norm
                    + (
                        subproblem_operator_norm
                        + abs(subproblem.multiplier)
                    ) * subproblem.step_norm,
                    np.finfo(np.float64).tiny,
                )
            else:
                subproblem = solve_residual_trust_region(
                    hessian, gradient, radius
                )
                minimum_hessian_eigenvalue = float(
                    np.min(np.linalg.eigvalsh(hessian))
                )
                hard_case = False
                subproblem_numerical_rank = subproblem.numerical_rank
                subproblem_gradient_norm = float(
                    np.linalg.norm(hessian.T @ gradient)
                )
                subproblem_operator_norm = float(
                    np.linalg.norm(hessian, ord=2)
                )
                model_scale = max(
                    subproblem_gradient_norm
                    + (
                        subproblem_operator_norm**2
                        + abs(subproblem.multiplier)
                    ) * subproblem.step_norm,
                    np.finfo(np.float64).tiny,
                )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            hessian_scale = max(
                float(np.linalg.norm(hessian, ord=2)),
                np.finfo(np.float64).tiny,
            )
            hessian_asymmetry = float(
                np.linalg.norm(hessian - hessian.T, ord=2)
            )
            symmetry_diagnostics = system.get("symmetry_diagnostics", {})
            history.append({
                "iteration": iteration,
                "status": "trust_region_subproblem_failed",
                "error": str(error),
                "hessian_norm_2": hessian_scale,
                "hessian_asymmetry_norm_2": hessian_asymmetry,
                "hessian_relative_asymmetry_2": (
                    hessian_asymmetry / hessian_scale
                ),
                **{
                    key: float(value)
                    for key, value in symmetry_diagnostics.items()
                },
            })
            status = f"trust_region_subproblem_failed: {error}"
            iterations = iteration
            break

        stationarity_norm = subproblem.stationarity_norm
        stationarity_relative = stationarity_norm / model_scale
        maximum_linear_residual = max(
            maximum_linear_residual, stationarity_relative
        )
        if (
            stationarity_norm > 2e-8 * model_scale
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
        residual_merit_before = 0.5 * residual_norm**2
        candidate = increment + direction
        candidate_objective: float | None = None
        candidate_residual_norm: float | None = None
        candidate_relative_residual: float | None = None
        candidate_residual_merit: float | None = None
        candidate_objective_roundoff_estimate: float | None = None
        candidate_system: dict[str, np.ndarray | float | int | str | None] | None = None
        linearized_residual: np.ndarray | None = None
        residual_model_defect_norm: float | None = None
        residual_model_defect_relative: float | None = None
        objective_actual_reduction = -math.inf
        objective_reduction_ratio = -math.inf
        residual_actual_reduction = -math.inf
        residual_predicted_reduction = -math.inf
        residual_reduction_ratio = -math.inf
        try:
            candidate_system = assemble_implicit_euler_newton_system(
                rod, current, masses, dt,
                external_force=force,
                options=solver_options,
                increment=candidate,
            )
            candidate_objective = float(candidate_system["objective"])
            candidate_objective_roundoff_estimate = float(
                candidate_system["objective_roundoff_estimate"]
            )
            candidate_residual = np.asarray(
                candidate_system["residual"], dtype=np.float64
            ).reshape(-1)
            candidate_residual_norm = float(np.linalg.norm(candidate_residual))
            candidate_relative_residual = float(
                candidate_system["relative_residual"]
            )
            candidate_residual_merit = 0.5 * float(
                np.dot(candidate_residual, candidate_residual)
            )
            objective_actual_reduction = objective_before - candidate_objective
            objective_reduction_ratio = (
                objective_actual_reduction / subproblem.predicted_reduction
                if merit_mode == "objective" else -math.inf
            )

            linearized_residual = gradient + hessian @ subproblem.step
            linearized_residual_merit = 0.5 * float(
                np.dot(linearized_residual, linearized_residual)
            )
            residual_model_defect = candidate_residual - linearized_residual
            residual_model_defect_norm = float(
                np.linalg.norm(residual_model_defect)
            )
            # Normalize by the current residual scale. Using the candidate
            # residual would make an accurate Newton linearization appear to
            # have unit relative defect when its predicted residual is near zero.
            residual_model_defect_relative = (
                residual_model_defect_norm
                / max(
                    residual_norm,
                    float(np.linalg.norm(linearized_residual)),
                    np.finfo(np.float64).tiny,
                )
            )
            residual_predicted_reduction = (
                residual_merit_before - linearized_residual_merit
            )
            residual_actual_reduction = (
                residual_merit_before - candidate_residual_merit
            )
            residual_reduction_ratio = (
                residual_actual_reduction / residual_predicted_reduction
                if residual_predicted_reduction > 0.0 else -math.inf
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            pass

        objective_roundoff_bound = (
            float(system["objective_roundoff_estimate"])
            + (
                candidate_objective_roundoff_estimate
                if candidate_objective_roundoff_estimate is not None else 0.0
            )
        )
        # The actual objective difference is unresolved when it is no larger
        # than the sum of the current and candidate objective-evaluation error
        # estimates. The exact Hessian is the Jacobian of the scaled residual,
        # so its linearized residual supplies an independent local merit model.
        objective_reduction_unresolved = bool(
            merit_mode == "objective"
            and np.isfinite(objective_actual_reduction)
            and abs(objective_actual_reduction) <= objective_roundoff_bound
        )

        if merit_mode == "objective" and objective_reduction_unresolved:
            acceptance_mode = "residual_roundoff_fallback"
            merit_before = residual_merit_before
            candidate_merit = candidate_residual_merit
            actual_reduction = residual_actual_reduction
            predicted_reduction = residual_predicted_reduction
            ratio = residual_reduction_ratio
        elif merit_mode == "objective":
            acceptance_mode = "objective"
            merit_before = objective_before
            candidate_merit = candidate_objective
            actual_reduction = objective_actual_reduction
            predicted_reduction = subproblem.predicted_reduction
            ratio = objective_reduction_ratio
        else:
            acceptance_mode = "residual"
            merit_before = residual_merit_before
            candidate_merit = candidate_residual_merit
            actual_reduction = residual_actual_reduction
            predicted_reduction = subproblem.predicted_reduction
            ratio = residual_reduction_ratio

        old_radius = radius
        if not np.isfinite(ratio) or ratio < radius_shrink_threshold:
            radius = max(minimum_radius, radius_shrink_factor * radius)
        elif (
            ratio > radius_growth_threshold
            and subproblem.step_norm >= 0.8 * old_radius
        ):
            radius = min(maximum_radius, radius_growth_factor * radius)

        candidate_increment_delta = candidate - increment
        increment_change_norm = float(np.linalg.norm(candidate_increment_delta))
        candidate_increment_unchanged = bool(np.array_equal(candidate, increment))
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
            "merit_mode": merit_mode,
            "acceptance_mode": acceptance_mode,
            "residual_norm": residual_norm,
            "relative_residual": final_relative,
            "candidate_residual_norm": candidate_residual_norm,
            "candidate_relative_residual": candidate_relative_residual,
            "objective_before": objective_before,
            "candidate_objective": candidate_objective,
            "objective_actual_reduction": objective_actual_reduction,
            "objective_predicted_reduction": (
                subproblem.predicted_reduction if merit_mode == "objective" else None
            ),
            "objective_reduction_ratio": objective_reduction_ratio,
            "objective_roundoff_bound": objective_roundoff_bound,
            "objective_reduction_unresolved": objective_reduction_unresolved,
            "residual_merit_before": residual_merit_before,
            "candidate_residual_merit": candidate_residual_merit,
            "residual_actual_reduction": residual_actual_reduction,
            "residual_predicted_reduction": residual_predicted_reduction,
            "residual_reduction_ratio": residual_reduction_ratio,
            "linearized_residual_norm": (
                float(np.linalg.norm(linearized_residual))
                if linearized_residual is not None else None
            ),
            "residual_model_defect_norm": residual_model_defect_norm,
            "residual_model_defect_relative": residual_model_defect_relative,
            "residual_cancellation_ratio": float(
                system["residual_cancellation_ratio"]
            ),
            "candidate_residual_cancellation_ratio": (
                float(candidate_system["residual_cancellation_ratio"])
                if candidate_system is not None else None
            ),
            "residual_component_sum_norm": float(
                system["residual_component_sum_norm"]
            ),
            "candidate_residual_component_sum_norm": (
                float(candidate_system["residual_component_sum_norm"])
                if candidate_system is not None else None
            ),
            "merit_before": merit_before,
            "candidate_merit": candidate_merit,
            "actual_reduction": actual_reduction,
            "predicted_reduction": predicted_reduction,
            "merit_ulp": math.ulp(merit_before),
            "actual_reduction_in_merit_ulps": (
                actual_reduction / math.ulp(merit_before)
                if np.isfinite(actual_reduction) else None
            ),
            "predicted_reduction_in_merit_ulps": (
                predicted_reduction / math.ulp(merit_before)
                if np.isfinite(predicted_reduction) else None
            ),
            "direction_norm": float(np.linalg.norm(direction)),
            "increment_change_norm": increment_change_norm,
            "candidate_increment_unchanged": candidate_increment_unchanged,
            "reduction_ratio": ratio,
            "radius_before": old_radius,
            "radius_after": radius,
            "radius_shrink_threshold": radius_shrink_threshold,
            "radius_growth_threshold": radius_growth_threshold,
            "radius_shrink_factor": radius_shrink_factor,
            "radius_growth_factor": radius_growth_factor,
            "step_norm": subproblem.step_norm,
            "multiplier": subproblem.multiplier,
            "multiplier_shift": getattr(subproblem, "multiplier_shift", 0.0),
            "minimum_hessian_eigenvalue": minimum_hessian_eigenvalue,
            "hard_case": hard_case,
            "multiplier_resolution_limited": bool(
                getattr(subproblem, "multiplier_resolution_limited", False)
            ),
            "subproblem_numerical_rank": subproblem_numerical_rank,
            "subproblem_stationarity_norm": stationarity_norm,
            "subproblem_gradient_norm": subproblem_gradient_norm,
            "subproblem_operator_norm": subproblem_operator_norm,
            "subproblem_model_scale": model_scale,
            "subproblem_stationarity_relative": stationarity_relative,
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
