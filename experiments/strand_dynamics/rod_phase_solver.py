from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from experiments.solver_baselines.block_banded_ldlt import (
    block_banded_matvec,
    factor_block_banded_ldlt,
)
from .discrete_rod import DiscreteRod


@dataclass(frozen=True)
class MaterialPhaseNewtonResult:
    material_phases: np.ndarray
    converged: bool
    iterations: int
    initial_energy: float
    final_energy: float
    initial_gradient_norm: float
    final_gradient_norm: float
    maximum_linear_relative_residual: float
    backtracking_steps: tuple[int, ...]


def minimize_fixed_geometry_material_phases(
    rod: DiscreteRod,
    positions: np.ndarray,
    *,
    initial_phases: np.ndarray | None = None,
    max_iterations: int = 30,
    tolerance: float = 1e-10,
    armijo_constant: float = 1e-4,
    minimum_step: float = 2.0**-24,
) -> MaterialPhaseNewtonResult:
    """Relax rod material phases for fixed vertex positions using banded Newton steps.

    The phase Hessian is tridiagonal. Each Newton system is factored by the
    no-pivoting block-banded LDLᵀ solver. A Cholesky-checked pivot failure is
    reported rather than regularized. Backtracking accepts only a finite
    Armijo energy decrease; the rod and input phase array are never mutated.

    This is a fixed-geometry constitutive subproblem, not a dynamic rod solver.
    """
    if not isinstance(rod, DiscreteRod):
        raise TypeError("rod must be a DiscreteRod instance")
    points = np.asarray(positions, dtype=np.float64)
    if points.shape != rod.rest_positions.shape or not np.all(np.isfinite(points)):
        raise ValueError("positions must be finite and have the rest-position shape")
    if not isinstance(max_iterations, int) or isinstance(max_iterations, bool) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if not math.isfinite(armijo_constant) or not 0.0 < armijo_constant < 0.5:
        raise ValueError("armijo_constant must be finite and in (0, 0.5)")
    if not math.isfinite(minimum_step) or not 0.0 < minimum_step <= 1.0:
        raise ValueError("minimum_step must be finite and in (0, 1]")

    phases = (
        rod.rest_material_phases.copy()
        if initial_phases is None
        else np.asarray(initial_phases, dtype=np.float64).copy()
    )
    if phases.shape != rod.rest_twist_angles.shape or not np.all(np.isfinite(phases)):
        raise ValueError("initial_phases must be finite with one value per interior edge")

    initial_energy = rod.elastic_energy_from_material_phases(
        points, material_phases=phases
    )["total"]
    if not math.isfinite(initial_energy):
        raise FloatingPointError("initial material-phase energy is non-finite")
    initial_gradient = rod.elastic_material_phase_gradient(
        points, material_phases=phases
    )
    initial_gradient_norm = float(np.linalg.norm(initial_gradient))
    if not math.isfinite(initial_gradient_norm):
        raise FloatingPointError("initial material-phase gradient is non-finite")
    gradient_threshold = tolerance * max(1.0, initial_gradient_norm)

    if initial_gradient_norm <= gradient_threshold:
        return MaterialPhaseNewtonResult(
            phases,
            True,
            0,
            initial_energy,
            initial_energy,
            initial_gradient_norm,
            initial_gradient_norm,
            0.0,
            (),
        )

    maximum_linear_residual = 0.0
    accepted_backtracking: list[int] = []
    energy = initial_energy
    converged = False
    final_gradient_norm = initial_gradient_norm
    iterations = 0

    for iteration in range(max_iterations):
        gradient = rod.elastic_material_phase_gradient(
            points, material_phases=phases
        )
        gradient_norm = float(np.linalg.norm(gradient))
        if not math.isfinite(gradient_norm):
            raise FloatingPointError("material-phase gradient became non-finite")
        final_gradient_norm = gradient_norm
        if gradient_norm <= gradient_threshold:
            converged = True
            break

        diagonal, upper = rod.elastic_material_phase_hessian_bands(
            points, material_phases=phases
        )
        coordinate_count = phases.size
        bandwidth = 1 if coordinate_count > 1 else 0
        bands = np.zeros(
            (bandwidth + 1, coordinate_count, 1, 1), dtype=np.float64
        )
        bands[0, :, 0, 0] = diagonal
        if bandwidth:
            bands[1, :-1, 0, 0] = upper

        factor = factor_block_banded_ldlt(bands)
        direction = factor.solve(-gradient)
        linear_residual = (
            block_banded_matvec(bands, direction) + gradient
        )
        relative_linear_residual = float(
            np.linalg.norm(linear_residual)
            / max(gradient_norm, np.finfo(np.float64).tiny)
        )
        if not math.isfinite(relative_linear_residual):
            raise FloatingPointError("Newton linear residual became non-finite")
        maximum_linear_residual = max(
            maximum_linear_residual, relative_linear_residual
        )

        directional_derivative = float(np.dot(gradient, direction))
        if not math.isfinite(directional_derivative) or directional_derivative >= 0.0:
            raise ArithmeticError("banded Newton direction is not a descent direction")

        step_length = 1.0
        accepted = False
        accepted_candidate = phases
        accepted_energy = energy
        used_backtracking = 0
        while step_length >= minimum_step:
            candidate = phases + step_length * direction
            if np.all(np.isfinite(candidate)):
                candidate_energy = rod.elastic_energy_from_material_phases(
                    points, material_phases=candidate
                )["total"]
                if (
                    math.isfinite(candidate_energy)
                    and candidate_energy
                    <= energy + armijo_constant * step_length * directional_derivative
                ):
                    accepted = True
                    accepted_candidate = candidate
                    accepted_energy = candidate_energy
                    break
            step_length *= 0.5
            used_backtracking += 1

        if not accepted:
            raise ArithmeticError(
                "material-phase Newton line search failed to find an energy-decreasing step"
            )

        phases = accepted_candidate.copy()
        energy = float(accepted_energy)
        accepted_backtracking.append(used_backtracking)
        iterations = iteration + 1
        final_gradient_norm = float(np.linalg.norm(
            rod.elastic_material_phase_gradient(points, material_phases=phases)
        ))
        if not math.isfinite(final_gradient_norm):
            raise FloatingPointError("updated material-phase gradient became non-finite")
        if final_gradient_norm <= gradient_threshold:
            converged = True
            break

    final_energy = rod.elastic_energy_from_material_phases(
        points, material_phases=phases
    )["total"]
    if not math.isfinite(final_energy):
        raise FloatingPointError("final material-phase energy is non-finite")
    if final_energy > initial_energy:
        raise ArithmeticError("material-phase solve increased elastic energy")

    return MaterialPhaseNewtonResult(
        phases,
        converged,
        iterations,
        initial_energy,
        float(final_energy),
        initial_gradient_norm,
        final_gradient_norm,
        maximum_linear_residual,
        tuple(accepted_backtracking),
    )
