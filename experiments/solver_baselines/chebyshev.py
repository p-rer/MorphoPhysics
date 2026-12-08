from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .linear_chain import LinearSolveResult


def chebyshev_semi_iteration(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    spectral_bounds: tuple[float, float],
    *,
    preconditioner_solve: Callable[[np.ndarray], np.ndarray] | None = None,
    preconditioner_name: str = "none",
    iterations: int = 32,
    tolerance: float = 1e-10,
) -> LinearSolveResult:
    """Solve an SPD system with a fixed Chebyshev recurrence.

    The supplied interval must bound the spectrum of P A, where P is the
    identity or the SPD preconditioner action. For non-identity P, P A is
    self-adjoint in the P^{-1} inner product and has positive real spectrum.

    The iteration loop uses matrix-vector products, preconditioner applications,
    and vector updates only. It performs no inner-product reductions or
    convergence-dependent branching. A true residual is recomputed once after
    the fixed iteration budget; callers must reject an unconverged result.
    """
    b = np.asarray(rhs, dtype=np.float64)
    if b.ndim != 1 or b.size == 0 or not np.all(np.isfinite(b)):
        raise ValueError("rhs must be a non-empty finite 1D array")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if (
        len(spectral_bounds) != 2
        or not all(math.isfinite(value) for value in spectral_bounds)
    ):
        raise ValueError("spectral_bounds must contain two finite values")
    lower, upper = map(float, spectral_bounds)
    if lower <= 0.0 or upper < lower:
        raise ValueError("spectral bounds must satisfy 0 < lower <= upper")
    if preconditioner_solve is None and preconditioner_name != "none":
        raise ValueError("a named preconditioner requires a solve callback")

    norm_b = float(np.linalg.norm(b))
    x_zero = np.zeros_like(b)
    if norm_b == 0.0:
        return LinearSolveResult(
            x_zero, 0, 0.0, True, "chebyshev", preconditioner_name
        )

    def apply_preconditioner(value: np.ndarray) -> np.ndarray:
        result = (
            value.copy()
            if preconditioner_solve is None
            else np.asarray(preconditioner_solve(value), dtype=np.float64)
        )
        if result.shape != b.shape:
            raise ValueError("preconditioner returned a vector with the wrong shape")
        return result

    center = 0.5 * (lower + upper)
    radius = 0.5 * (upper - lower)
    if not math.isfinite(center) or not math.isfinite(radius):
        raise FloatingPointError("spectral interval arithmetic became non-finite")

    # A degenerate interval means P A is exactly a scalar multiple of I
    # in exact arithmetic, so one scaled preconditioned residual is sufficient.
    performed_iterations = iterations
    if radius == 0.0:
        x = apply_preconditioner(b) / center
        performed_iterations = 1
    else:
        z = center / radius
        x_previous = x_zero
        x_current = apply_preconditioner(b) / center
        ratio_previous = 1.0 / z

        for _ in range(1, iterations):
            residual = b - np.asarray(matvec(x_current), dtype=np.float64)
            if residual.shape != b.shape:
                raise ValueError("matrix-vector product returned a vector with the wrong shape")
            preconditioned_residual = apply_preconditioner(residual)
            ratio = 1.0 / (2.0 * z - ratio_previous)
            alpha = 2.0 * z * ratio
            beta = ratio_previous * ratio
            x_next = alpha * (
                x_current + preconditioned_residual / center
            ) - beta * x_previous
            x_previous, x_current = x_current, x_next
            ratio_previous = ratio
        x = x_current

    if not np.all(np.isfinite(x)):
        raise FloatingPointError("Chebyshev iterate became non-finite")
    true_residual = b - np.asarray(matvec(x), dtype=np.float64)
    if true_residual.shape != b.shape or not np.all(np.isfinite(true_residual)):
        raise FloatingPointError("Chebyshev true residual is invalid")
    relative_residual = float(np.linalg.norm(true_residual)) / norm_b
    if not math.isfinite(relative_residual):
        raise FloatingPointError("Chebyshev relative residual became non-finite")
    return LinearSolveResult(
        x,
        performed_iterations,
        relative_residual,
        relative_residual <= tolerance,
        "chebyshev",
        preconditioner_name,
    )
