from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class _TrustRegionMultiplierResolutionError(FloatingPointError):
    def __init__(
        self, *, iterations: int, lower_shift: float, upper_shift: float,
        radius_gap: float, radius: float,
    ) -> None:
        self.iterations = iterations
        self.lower_shift = lower_shift
        self.upper_shift = upper_shift
        self.radius_gap = radius_gap
        self.radius = radius
        super().__init__(
            "trust-region multiplier shift reached floating-point resolution "
            f"(iterations={iterations}, lower_shift={lower_shift:.17g}, "
            f"upper_shift={upper_shift:.17g}, radius_gap={radius_gap:.6e}, "
            f"relative_radius_gap={radius_gap / radius:.6e})"
        )


@dataclass(frozen=True)
class QuadraticTrustRegionResult:
    step: np.ndarray
    multiplier: float
    multiplier_shift: float
    predicted_reduction: float
    step_norm: float
    minimum_eigenvalue: float
    stationarity_norm: float
    boundary_active: bool
    hard_case: bool
    multiplier_resolution_limited: bool
    iterations: int


def solve_quadratic_trust_region(
    hessian: np.ndarray,
    gradient: np.ndarray,
    radius: float,
    *,
    relative_tolerance: float = 1e-12,
    max_iterations: int = 200,
) -> QuadraticTrustRegionResult:
    """Globally minimize g.T p + 0.5 p.T H p over ||p|| <= radius.

    Dense symmetric-eigendecomposition reference. Supports indefinite H and
    the trust-region hard case; intended for small research systems.
    """
    matrix = np.asarray(hessian, dtype=np.float64)
    vector = np.asarray(gradient, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("hessian must be a non-empty square matrix")
    if vector.shape != (matrix.shape[0],):
        raise ValueError("gradient must match the hessian dimension")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(vector)):
        raise ValueError("hessian and gradient must be finite")
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius must be finite and positive")
    if not np.isfinite(relative_tolerance) or relative_tolerance <= 0.0:
        raise ValueError("relative_tolerance must be finite and positive")
    if not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")

    scale = max(float(np.linalg.norm(matrix, ord=2)), np.finfo(np.float64).tiny)
    asymmetry = float(np.linalg.norm(matrix - matrix.T, ord=2))
    if asymmetry > 100.0 * np.finfo(np.float64).eps * scale:
        raise ValueError("hessian must be symmetric to numerical precision")
    symmetric = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    projected_gradient = eigenvectors.T @ vector
    minimum_eigenvalue = float(eigenvalues[0])
    spectral_tolerance = 100.0 * np.finfo(np.float64).eps * scale
    lower_multiplier = max(0.0, -minimum_eigenvalue)

    def step_at(multiplier: float) -> np.ndarray:
        denominators = eigenvalues + multiplier
        return eigenvectors @ (-projected_gradient / denominators)

    iterations = 0
    hard_case = False
    multiplier_resolution_limited = False
    multiplier_shift = 0.0
    if minimum_eigenvalue > 0.0:
        unconstrained = step_at(0.0)
        if float(np.linalg.norm(unconstrained)) <= radius:
            step = unconstrained
            multiplier = 0.0
            boundary_active = False
        else:
            try:
                step, multiplier, multiplier_shift, iterations = _boundary_solution(
                    eigenvalues, eigenvectors, projected_gradient, lower_multiplier,
                    radius, relative_tolerance, max_iterations,
                )
            except _TrustRegionMultiplierResolutionError as error:
                resolution_step = _resolution_limited_boundary_step(
                    eigenvalues, eigenvectors, projected_gradient,
                    lower_multiplier, radius, relative_tolerance,
                )
                if resolution_step is None:
                    raise error
                step = resolution_step
                multiplier = lower_multiplier
                multiplier_shift = 0.0
                iterations = error.iterations
                multiplier_resolution_limited = True
            boundary_active = True
    else:
        shifted = eigenvalues + lower_multiplier
        null_mask = shifted <= spectral_tolerance
        regular_mask = ~null_mask
        projected_null = projected_gradient[null_mask]
        null_gradient_norm = float(np.linalg.norm(projected_null))
        regular_coordinates = np.zeros_like(projected_gradient)
        regular_coordinates[regular_mask] = (
            -projected_gradient[regular_mask] / shifted[regular_mask]
        )
        regular_step = eigenvectors @ regular_coordinates
        regular_norm = float(np.linalg.norm(regular_step))
        null_gradient_tolerance = (
            100.0 * np.finfo(np.float64).eps
            * max(float(np.linalg.norm(vector)), np.finfo(np.float64).tiny)
        )
        exact_hard_case = null_gradient_norm <= null_gradient_tolerance

        # If the first representable multiplier above -lambda_min already
        # gives a feasible step, the secular root lies between adjacent
        # floating-point numbers. Bisection cannot resolve that root.
        resolution_limited = False
        if lower_multiplier > 0.0 and regular_norm <= radius:
            first_multiplier = np.nextafter(lower_multiplier, np.inf)
            if np.isfinite(first_multiplier):
                first_denominators = eigenvalues + first_multiplier
                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                    first_coordinates = -projected_gradient / first_denominators
                first_norm = float(np.linalg.norm(first_coordinates))
                resolution_limited = (
                    np.isfinite(first_norm) and first_norm <= radius
                )

        if (exact_hard_case or resolution_limited) and regular_norm <= radius:
            remaining = float(np.sqrt(max(0.0, radius * radius - regular_norm * regular_norm)))
            coordinates = regular_coordinates.copy()
            null_indices = np.flatnonzero(null_mask)
            if remaining > 0.0 and null_gradient_norm > 0.0:
                coordinates[null_mask] = (
                    -remaining * projected_null / null_gradient_norm
                )
            elif remaining > 0.0:
                coordinates[null_indices[0]] = remaining
            step = eigenvectors @ coordinates
            multiplier = lower_multiplier
            multiplier_shift = 0.0
            boundary_active = True
            hard_case = exact_hard_case
            multiplier_resolution_limited = (
                resolution_limited and not exact_hard_case
            )
        else:
            try:
                step, multiplier, multiplier_shift, iterations = _boundary_solution(
                    eigenvalues, eigenvectors, projected_gradient, lower_multiplier,
                    radius, relative_tolerance, max_iterations,
                )
            except _TrustRegionMultiplierResolutionError as error:
                resolution_step = _resolution_limited_boundary_step(
                    eigenvalues, eigenvectors, projected_gradient,
                    lower_multiplier, radius, relative_tolerance,
                )
                if resolution_step is None:
                    raise error
                step = resolution_step
                multiplier = lower_multiplier
                multiplier_shift = 0.0
                iterations = error.iterations
                multiplier_resolution_limited = True
            boundary_active = True

    step_norm = float(np.linalg.norm(step))
    step_coordinates = eigenvectors.T @ step
    shifted_eigenvalues = (
        eigenvalues - minimum_eigenvalue
        if lower_multiplier > 0.0
        else eigenvalues
    )
    stationarity_coordinates = (
        (shifted_eigenvalues + multiplier_shift) * step_coordinates
        + projected_gradient
    )
    stationarity_norm = float(np.linalg.norm(stationarity_coordinates))
    predicted_reduction = -(
        float(np.dot(vector, step))
        + 0.5 * float(step @ symmetric @ step)
    )
    feasibility_tolerance = 100.0 * np.finfo(np.float64).eps * radius
    if step_norm > radius + feasibility_tolerance:
        raise FloatingPointError("trust-region step exceeds the requested radius")
    if boundary_active and abs(step_norm - radius) > max(
        20.0 * relative_tolerance * radius,
        feasibility_tolerance,
    ):
        raise FloatingPointError("trust-region boundary solve did not reach the radius")
    if multiplier < lower_multiplier - spectral_tolerance:
        raise FloatingPointError("trust-region multiplier violates the PSD shift condition")
    if not all(np.isfinite(value) for value in (
        multiplier, predicted_reduction, step_norm, stationarity_norm
    )):
        raise FloatingPointError("trust-region solve produced non-finite diagnostics")
    model_term_scale = (
        abs(float(np.dot(vector, step)))
        + 0.5 * abs(float(step @ symmetric @ step))
    )
    if predicted_reduction < (
        -100.0 * np.finfo(np.float64).eps
        * max(model_term_scale, np.finfo(np.float64).tiny)
    ):
        raise FloatingPointError("trust-region model predicted an increase")

    return QuadraticTrustRegionResult(
        step=step,
        multiplier=float(multiplier),
        multiplier_shift=float(multiplier_shift),
        predicted_reduction=max(0.0, predicted_reduction),
        step_norm=step_norm,
        minimum_eigenvalue=minimum_eigenvalue,
        stationarity_norm=stationarity_norm,
        boundary_active=boundary_active,
        hard_case=hard_case,
        multiplier_resolution_limited=multiplier_resolution_limited,
        iterations=iterations,
    )


def _resolution_limited_boundary_step(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    projected_gradient: np.ndarray,
    lower_multiplier: float,
    radius: float,
    relative_tolerance: float,
) -> np.ndarray | None:
    """Return a backward-error-qualified step for an unrepresentable secular root."""
    operator_scale = max(
        float(np.max(np.abs(eigenvalues))),
        abs(lower_multiplier),
        np.finfo(np.float64).tiny,
    )
    spectral_tolerance = 100.0 * np.finfo(np.float64).eps * operator_scale
    shifted = eigenvalues + lower_multiplier
    null_mask = shifted <= spectral_tolerance
    if not np.any(null_mask):
        return None

    regular_mask = ~null_mask
    coordinates = np.zeros_like(projected_gradient)
    coordinates[regular_mask] = (
        -projected_gradient[regular_mask] / shifted[regular_mask]
    )
    regular_step = eigenvectors @ coordinates
    regular_norm = float(np.linalg.norm(regular_step))
    if not np.isfinite(regular_norm) or regular_norm > radius:
        return None

    projected_null = projected_gradient[null_mask]
    null_gradient_norm = float(np.linalg.norm(projected_null))
    if null_gradient_norm == 0.0:
        return None

    remaining = float(np.sqrt(max(0.0, radius * radius - regular_norm * regular_norm)))
    if remaining == 0.0:
        return None
    coordinates[null_mask] = (
        -remaining * projected_null / null_gradient_norm
    )
    step = eigenvectors @ coordinates

    stationarity_coordinates = shifted * coordinates + projected_gradient
    stationarity_norm = float(np.linalg.norm(stationarity_coordinates))
    step_norm = float(np.linalg.norm(step))
    stationarity_scale = (
        float(np.linalg.norm(projected_gradient))
        + (operator_scale + abs(lower_multiplier)) * step_norm
    )
    stationarity_scale = max(stationarity_scale, np.finfo(np.float64).tiny)
    if (
        not np.all(np.isfinite(step))
        or abs(step_norm - radius) > 100.0 * np.finfo(np.float64).eps * radius
        or stationarity_norm > relative_tolerance * stationarity_scale
    ):
        return None
    return step


def _boundary_solution(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    projected_gradient: np.ndarray,
    lower_multiplier: float,
    radius: float,
    relative_tolerance: float,
    max_iterations: int,
) -> tuple[np.ndarray, float, float, int]:
    operator_scale = max(
        float(np.max(np.abs(eigenvalues))),
        abs(lower_multiplier),
        np.finfo(np.float64).tiny,
    )
    # Solve for the nonnegative offset from the PSD-shift boundary rather than
    # bisecting the absolute multiplier. The offset remains representable even
    # when lower_multiplier + offset rounds back to lower_multiplier.
    shifted_eigenvalues = (
        eigenvalues - eigenvalues[0]
        if lower_multiplier > 0.0
        else eigenvalues
    )
    lower_shift = 0.0
    upper_shift = max(
        operator_scale,
        float(np.linalg.norm(projected_gradient)) / radius,
        np.finfo(np.float64).tiny,
    )

    def coordinates(multiplier_shift: float) -> np.ndarray:
        denominator = shifted_eigenvalues + multiplier_shift
        return -projected_gradient / denominator

    def norm_at(multiplier_shift: float) -> float:
        return float(np.linalg.norm(coordinates(multiplier_shift)))

    while norm_at(upper_shift) > radius:
        upper_shift = 2.0 * upper_shift
        if not np.isfinite(upper_shift):
            raise FloatingPointError("failed to bracket trust-region multiplier shift")
    converged = False
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        midpoint = lower_shift + 0.5 * (upper_shift - lower_shift)
        candidate_norm = norm_at(midpoint)
        if candidate_norm > radius:
            lower_shift = midpoint
        else:
            upper_shift = midpoint
        if (
            candidate_norm <= radius
            and radius - candidate_norm <= relative_tolerance * radius
        ):
            converged = True
            break
        if np.nextafter(lower_shift, upper_shift) >= upper_shift:
            endpoint_gap = radius - norm_at(upper_shift)
            if endpoint_gap <= 100.0 * np.finfo(np.float64).eps * radius:
                converged = True
                break
            raise _TrustRegionMultiplierResolutionError(
                iterations=iterations,
                lower_shift=lower_shift,
                upper_shift=upper_shift,
                radius_gap=endpoint_gap,
                radius=radius,
            )
    if not converged:
        raise FloatingPointError(
            f"trust-region multiplier-shift bisection did not converge within {max_iterations} iterations"
        )
    multiplier_shift = upper_shift
    multiplier = lower_multiplier + multiplier_shift
    step = eigenvectors @ coordinates(multiplier_shift)
    return step, multiplier, multiplier_shift, iterations
