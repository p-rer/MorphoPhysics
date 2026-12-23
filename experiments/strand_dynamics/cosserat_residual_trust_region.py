from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ResidualTrustRegionResult:
    step: np.ndarray
    multiplier: float
    predicted_reduction: float
    residual_norm: float
    step_norm: float
    numerical_rank: int
    boundary_active: bool
    stationarity_norm: float
    bisection_iterations: int


def solve_residual_trust_region(
    jacobian: np.ndarray,
    residual: np.ndarray,
    radius: float,
    *,
    relative_tolerance: float = 1e-12,
    max_iterations: int = 200,
) -> ResidualTrustRegionResult:
    """Solve min 0.5*||r + J p||^2 subject to ||p|| <= radius.

    This dense SVD implementation is a small-system research reference. It
    makes no definiteness assumption about J and returns the minimum-norm
    unconstrained least-squares solution when that solution is inside the
    trust region.
    """
    matrix = np.asarray(jacobian, dtype=np.float64)
    vector = np.asarray(residual, dtype=np.float64)
    if matrix.ndim != 2 or min(matrix.shape, default=0) < 1:
        raise ValueError("jacobian must be a non-empty matrix")
    if vector.shape != (matrix.shape[0],):
        raise ValueError("residual must match the jacobian row count")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(vector)):
        raise ValueError("jacobian and residual must be finite")
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius must be finite and positive")
    if not np.isfinite(relative_tolerance) or relative_tolerance <= 0.0:
        raise ValueError("relative_tolerance must be finite and positive")
    if not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")

    left, singular_values, right_transpose = np.linalg.svd(
        matrix, full_matrices=False
    )
    largest = float(singular_values[0]) if singular_values.size else 0.0
    rank_threshold = (
        np.finfo(np.float64).eps * max(matrix.shape) * largest
    )
    rank = int(np.count_nonzero(singular_values > rank_threshold))
    projected_residual = left.T @ vector

    if rank:
        unconstrained_step = -right_transpose[:rank, :].T @ (
            projected_residual[:rank] / singular_values[:rank]
        )
    else:
        unconstrained_step = np.zeros(matrix.shape[1], dtype=np.float64)

    unconstrained_norm = float(np.linalg.norm(unconstrained_step))
    iterations = 0
    if unconstrained_norm <= radius:
        step = unconstrained_step
        multiplier = 0.0
        boundary_active = False
    else:
        def step_for_multiplier(value: float) -> np.ndarray:
            factors = singular_values / (singular_values**2 + value)
            return -(right_transpose.T @ (factors * projected_residual))

        lower = 0.0
        upper = max(largest * largest, np.finfo(np.float64).tiny)
        while float(np.linalg.norm(step_for_multiplier(upper))) > radius:
            upper *= 2.0
            if not np.isfinite(upper):
                raise FloatingPointError("failed to bracket trust-region multiplier")

        converged = False
        for iterations in range(1, max_iterations + 1):
            midpoint = lower + 0.5 * (upper - lower)
            candidate = step_for_multiplier(midpoint)
            candidate_norm = float(np.linalg.norm(candidate))
            if candidate_norm > radius:
                lower = midpoint
            else:
                upper = midpoint
            if (
                candidate_norm <= radius
                and radius - candidate_norm <= relative_tolerance * radius
            ):
                converged = True
                break
            if np.nextafter(lower, upper) >= upper:
                endpoint_norm = float(np.linalg.norm(step_for_multiplier(upper)))
                if (
                    endpoint_norm <= radius
                    and radius - endpoint_norm
                    <= 100.0 * np.finfo(np.float64).eps * radius
                ):
                    converged = True
                    break
                raise FloatingPointError(
                    "trust-region multiplier reached floating-point resolution "
                    "before satisfying the radius tolerance"
                )
        if not converged:
            raise FloatingPointError(
                "trust-region multiplier bisection did not converge "
                f"within {max_iterations} iterations"
            )

        multiplier = upper
        step = step_for_multiplier(multiplier)
        boundary_active = True

    step_norm = float(np.linalg.norm(step))
    linearized_residual = vector + matrix @ step
    final_residual_norm = float(np.linalg.norm(linearized_residual))
    predicted_reduction = 0.5 * (
        float(np.dot(vector, vector))
        - float(np.dot(linearized_residual, linearized_residual))
    )
    stationarity = matrix.T @ linearized_residual + multiplier * step
    stationarity_norm = float(np.linalg.norm(stationarity))

    if (
        not np.all(np.isfinite(step))
        or not np.isfinite(multiplier)
        or not np.isfinite(predicted_reduction)
        or not np.isfinite(stationarity_norm)
    ):
        raise FloatingPointError("trust-region solve produced non-finite diagnostics")
    if step_norm > radius * (1.0 + 10.0 * relative_tolerance):
        raise FloatingPointError("trust-region step exceeds the requested radius")
    residual_squared = float(np.dot(vector, vector))
    if predicted_reduction < (
        -100.0 * np.finfo(np.float64).eps * residual_squared
    ):
        raise FloatingPointError("trust-region model predicted an increase")

    return ResidualTrustRegionResult(
        step=step,
        multiplier=float(multiplier),
        predicted_reduction=max(0.0, predicted_reduction),
        residual_norm=final_residual_norm,
        step_norm=step_norm,
        numerical_rank=rank,
        boundary_active=boundary_active,
        stationarity_norm=stationarity_norm,
        bisection_iterations=iterations,
    )
