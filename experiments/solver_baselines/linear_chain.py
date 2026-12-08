from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class CGResult:
    solution: np.ndarray
    iterations: int
    relative_residual: float
    converged: bool


class SolverConvergenceError(RuntimeError):
    def __init__(self, result: CGResult) -> None:
        super().__init__(
            f"conjugate gradient did not converge after {result.iterations} iterations "
            f"(relative residual {result.relative_residual:.3e})"
        )
        self.result = result


def conjugate_gradient(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    diagonal: np.ndarray,
    *,
    tolerance: float = 1e-10,
    max_iterations: int | None = None,
) -> CGResult:
    b = np.asarray(rhs, dtype=np.float64)
    d = np.asarray(diagonal, dtype=np.float64)
    if b.ndim != 1 or b.size == 0 or d.shape != b.shape:
        raise ValueError("rhs and diagonal must be non-empty 1D arrays of equal shape")
    if not np.all(np.isfinite(b)) or not np.all(np.isfinite(d)):
        raise ValueError("rhs and diagonal must be finite")
    if np.any(d <= 0.0):
        raise ValueError("preconditioner diagonal must be strictly positive")
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and greater than zero")
    limit = max(1, 4 * b.size) if max_iterations is None else max_iterations
    if limit < 1:
        raise ValueError("max_iterations must be positive")

    norm_b = float(np.linalg.norm(b))
    x = np.zeros_like(b)
    if norm_b == 0.0:
        return CGResult(x, 0, 0.0, True)

    r = b.copy()
    z = r / d
    p = z.copy()
    rz = float(np.dot(r, z))
    if not math.isfinite(rz) or rz <= 0.0:
        raise ArithmeticError("preconditioned residual is not positive")

    relative_residual = 1.0
    for iteration in range(1, limit + 1):
        ap = np.asarray(matvec(p), dtype=np.float64)
        if ap.shape != b.shape or not np.all(np.isfinite(ap)):
            raise FloatingPointError("matrix-vector product is invalid")
        curvature = float(np.dot(p, ap))
        if not math.isfinite(curvature) or curvature <= 0.0:
            raise ArithmeticError("operator is not numerically positive definite")

        alpha = rz / curvature
        x_next = x + alpha * p
        r_next = r - alpha * ap
        if not np.all(np.isfinite(x_next)) or not np.all(np.isfinite(r_next)):
            raise FloatingPointError("conjugate-gradient iterate became non-finite")

        relative_residual = float(np.linalg.norm(r_next)) / norm_b
        if not math.isfinite(relative_residual):
            raise FloatingPointError("conjugate-gradient residual became non-finite")
        if relative_residual <= tolerance:
            true_residual = b - np.asarray(matvec(x_next), dtype=np.float64)
            if true_residual.shape != b.shape or not np.all(np.isfinite(true_residual)):
                raise FloatingPointError("true conjugate-gradient residual is invalid")
            true_relative_residual = float(np.linalg.norm(true_residual)) / norm_b
            if not math.isfinite(true_relative_residual):
                raise FloatingPointError("true conjugate-gradient residual became non-finite")
            if true_relative_residual <= tolerance:
                return CGResult(x_next, iteration, true_relative_residual, True)
            x = x_next
            r = true_residual
            z = r / d
            p = z.copy()
            rz = float(np.dot(r, z))
            if not math.isfinite(rz) or rz <= 0.0:
                raise ArithmeticError("restarted preconditioned residual is not positive")
            relative_residual = true_relative_residual
            continue

        z_next = r_next / d
        rz_next = float(np.dot(r_next, z_next))
        if not math.isfinite(rz_next) or rz_next <= 0.0:
            raise ArithmeticError("preconditioned residual lost positive definiteness")
        beta = rz_next / rz
        p = z_next + beta * p
        x, r, z, rz = x_next, r_next, z_next, rz_next

    true_residual = b - np.asarray(matvec(x), dtype=np.float64)
    if true_residual.shape != b.shape or not np.all(np.isfinite(true_residual)):
        raise FloatingPointError("true conjugate-gradient residual is invalid")
    relative_residual = float(np.linalg.norm(true_residual)) / norm_b
    if not math.isfinite(relative_residual):
        raise FloatingPointError("true conjugate-gradient residual became non-finite")
    return CGResult(x, limit, relative_residual, relative_residual <= tolerance)


class ImplicitLinearChain:
    """A one-dimensional spring chain advanced by an implicit-Euler CG solve."""

    def __init__(
        self,
        masses: np.ndarray,
        edge_stiffness: np.ndarray,
        anchor_stiffness: float,
        positions: np.ndarray,
        velocities: np.ndarray,
        *,
        mass_damping: float = 0.0,
        stiffness_damping: float = 0.0,
        tolerance: float = 1e-10,
        max_iterations: int | None = None,
    ) -> None:
        m = np.asarray(masses, dtype=np.float64)
        k = np.asarray(edge_stiffness, dtype=np.float64)
        x = np.asarray(positions, dtype=np.float64)
        v = np.asarray(velocities, dtype=np.float64)
        if m.ndim != 1 or m.size < 2 or k.shape != (m.size - 1,):
            raise ValueError("masses must have at least two entries and edge_stiffness must have n-1 entries")
        if x.shape != m.shape or v.shape != m.shape:
            raise ValueError("positions and velocities must match masses")
        if not all(np.all(np.isfinite(a)) for a in (m, k, x, v)):
            raise ValueError("mass, stiffness, and initial state must be finite")
        if np.any(m <= 0.0) or np.any(k <= 0.0):
            raise ValueError("masses and edge stiffnesses must be strictly positive")
        if not math.isfinite(anchor_stiffness) or anchor_stiffness <= 0.0:
            raise ValueError("anchor_stiffness must be finite and strictly positive")
        if not math.isfinite(mass_damping) or mass_damping < 0.0:
            raise ValueError("mass_damping must be finite and non-negative")
        if not math.isfinite(stiffness_damping) or stiffness_damping < 0.0:
            raise ValueError("stiffness_damping must be finite and non-negative")
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("tolerance must be finite and greater than zero")
        if max_iterations is not None and max_iterations < 1:
            raise ValueError("max_iterations must be positive")

        self.masses = m.copy()
        self.edge_stiffness = k.copy()
        self.anchor_stiffness = float(anchor_stiffness)
        self.mass_damping = float(mass_damping)
        self.stiffness_damping = float(stiffness_damping)
        self.tolerance = float(tolerance)
        self.max_iterations = max_iterations
        initial_energy = 0.5 * float(np.dot(m, v * v)) + 0.5 * (
            anchor_stiffness * x[0] * x[0]
            + float(np.dot(k, np.diff(x) * np.diff(x)))
        )
        if not math.isfinite(initial_energy):
            raise ValueError("initial state energy must be finite")

        self.positions = x.copy()
        self.velocities = v.copy()
        self.steps = 0

        diagonal = np.zeros_like(m)
        diagonal[0] += self.anchor_stiffness
        diagonal[:-1] += k
        diagonal[1:] += k
        self.stiffness_diagonal = diagonal

    def stiffness_matvec(self, vector: np.ndarray) -> np.ndarray:
        y = self.stiffness_diagonal * vector
        flux = self.edge_stiffness * (vector[:-1] - vector[1:])
        y[:-1] -= self.edge_stiffness * vector[1:]
        y[1:] -= self.edge_stiffness * vector[:-1]
        return y

    def stiffness_energy(self, positions: np.ndarray | None = None) -> float:
        x = self.positions if positions is None else positions
        edge_strain = x[1:] - x[:-1]
        return 0.5 * (
            self.anchor_stiffness * x[0] * x[0]
            + float(np.dot(self.edge_stiffness, edge_strain * edge_strain))
        )

    def energy(self) -> float:
        return 0.5 * float(np.dot(self.masses, self.velocities * self.velocities)) + self.stiffness_energy()

    def _system_diagonal(self, dt: float) -> np.ndarray:
        damping_diagonal = self.mass_damping * self.masses + self.stiffness_damping * self.stiffness_diagonal
        return self.masses + dt * damping_diagonal + dt * dt * self.stiffness_diagonal

    def _system_matvec(self, vector: np.ndarray, dt: float) -> np.ndarray:
        stiffness_vector = self.stiffness_matvec(vector)
        damping_vector = self.mass_damping * self.masses * vector + self.stiffness_damping * stiffness_vector
        return self.masses * vector + dt * damping_vector + dt * dt * stiffness_vector

    def step(self, dt: float, external_force: np.ndarray | None = None) -> dict[str, float | int]:
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and greater than zero")
        force = np.zeros_like(self.positions) if external_force is None else np.asarray(external_force, dtype=np.float64)
        if force.shape != self.positions.shape or not np.all(np.isfinite(force)):
            raise ValueError("external_force must be finite and match the chain shape")

        old_x = self.positions
        old_v = self.velocities
        energy_before = self.energy()
        if not math.isfinite(energy_before):
            raise FloatingPointError("current chain energy is non-finite")
        with np.errstate(over="ignore", invalid="ignore"):
            stiffness_x = self.stiffness_matvec(old_x)
            rhs = self.masses * old_v - dt * stiffness_x + dt * force
            diagonal = self._system_diagonal(dt)
        if not np.all(np.isfinite(rhs)) or not np.all(np.isfinite(diagonal)):
            raise FloatingPointError("implicit system contains non-finite values")

        result = conjugate_gradient(
            lambda vector: self._system_matvec(vector, dt),
            rhs,
            diagonal,
            tolerance=self.tolerance,
            max_iterations=self.max_iterations,
        )
        if not result.converged:
            raise SolverConvergenceError(result)

        next_v = result.solution
        next_x = old_x + dt * next_v
        if not np.all(np.isfinite(next_x)) or not np.all(np.isfinite(next_v)):
            raise FloatingPointError("candidate chain state is non-finite")

        with np.errstate(over="ignore", invalid="ignore"):
            next_energy = 0.5 * float(np.dot(self.masses, next_v * next_v)) + self.stiffness_energy(next_x)
            residual = self._system_matvec(next_v, dt) - rhs
        if not math.isfinite(next_energy) or not np.all(np.isfinite(residual)):
            raise FloatingPointError("candidate energy or residual is non-finite")

        residual_norm = float(np.linalg.norm(residual))
        rhs_norm = float(np.linalg.norm(rhs))
        relative_residual = residual_norm / rhs_norm if rhs_norm > 0.0 else residual_norm
        if not math.isfinite(relative_residual):
            raise FloatingPointError("normalized system residual is non-finite")
        if relative_residual > self.tolerance:
            raise SolverConvergenceError(CGResult(
                next_v,
                result.iterations,
                relative_residual,
                False,
            ))

        self.positions = next_x
        self.velocities = next_v
        self.steps += 1

        return {
            "iterations": result.iterations,
            "relative_residual": relative_residual,
            "energy_change": next_energy - energy_before,
        }

    def dense_system_matrix(self, dt: float) -> np.ndarray:
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and greater than zero")
        n = self.masses.size
        stiffness = np.diag(self.stiffness_diagonal)
        stiffness += np.diag(-self.edge_stiffness, 1)
        stiffness += np.diag(-self.edge_stiffness, -1)
        damping = self.mass_damping * np.diag(self.masses) + self.stiffness_damping * stiffness
        return np.diag(self.masses) + dt * damping + dt * dt * stiffness
