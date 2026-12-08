from __future__ import annotations

import math

import numpy as np


class XPBDStrand:
    """A point-mass strand with stretch and discrete chord-based bend constraints."""

    def __init__(
        self,
        positions: np.ndarray,
        inverse_masses: np.ndarray | None = None,
        *,
        initial_velocities: np.ndarray | None = None,
        initial_dt: float = 1.0 / 60.0,
        stretch_compliance: float = 0.0,
        bend_compliance: float = 1e-3,
        damping: float = 0.1,
    ) -> None:
        points = np.asarray(positions, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
            raise ValueError("positions must have shape (n, 3), with n >= 2")
        if not np.all(np.isfinite(points)):
            raise ValueError("positions must contain only finite values")

        masses = np.ones(len(points), dtype=np.float64) if inverse_masses is None else np.asarray(inverse_masses, dtype=np.float64)
        if masses.shape != (len(points),) or not np.all(np.isfinite(masses)) or np.any(masses < 0.0):
            raise ValueError("inverse_masses must be a finite, non-negative array with shape (n,)")

        for name, value in (("stretch_compliance", stretch_compliance), ("bend_compliance", bend_compliance), ("damping", damping)):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")

        velocities = np.zeros_like(points) if initial_velocities is None else np.asarray(initial_velocities, dtype=np.float64)
        if velocities.shape != points.shape or not np.all(np.isfinite(velocities)):
            raise ValueError("initial_velocities must be a finite array with the same shape as positions")
        if not math.isfinite(initial_dt) or initial_dt <= 0.0:
            raise ValueError("initial_dt must be finite and greater than zero")

        self.positions = points.copy()
        self.previous_positions = points - velocities * initial_dt
        self.previous_positions[masses == 0.0] = points[masses == 0.0]
        self.inverse_masses = masses.copy()
        self._anchors = points.copy()
        self.stretch_compliance = float(stretch_compliance)
        self.bend_compliance = float(bend_compliance)
        self.damping = float(damping)

        self._stretch_i = np.arange(len(points) - 1)
        self._stretch_j = self._stretch_i + 1
        self._stretch_rest = np.linalg.norm(points[self._stretch_j] - points[self._stretch_i], axis=1)
        if np.any(self._stretch_rest <= 1e-12):
            raise ValueError("adjacent strand particles must not overlap")

        self._bend_i = np.arange(len(points) - 2)
        self._bend_j = self._bend_i + 1
        self._bend_k = self._bend_i + 2
        self._bend_rest = (
            points[self._bend_i]
            - 2.0 * points[self._bend_j]
            + points[self._bend_k]
        )

    def _solve_distance_constraints(
        self,
        indices_i: np.ndarray,
        indices_j: np.ndarray,
        rest_lengths: np.ndarray,
        compliance: float,
        lambdas: np.ndarray,
        dt: float,
    ) -> None:
        alpha = compliance / (dt * dt)
        for k, (i, j) in enumerate(zip(indices_i, indices_j)):
            delta = self.positions[j] - self.positions[i]
            distance = float(np.linalg.norm(delta))
            if distance <= 1e-12:
                continue

            weight_i = self.inverse_masses[i]
            weight_j = self.inverse_masses[j]
            denominator = weight_i + weight_j + alpha
            if denominator <= 0.0:
                continue

            constraint = distance - rest_lengths[k]
            delta_lambda = (-constraint - alpha * lambdas[k]) / denominator
            correction = (delta / distance) * delta_lambda
            self.positions[i] -= weight_i * correction
            self.positions[j] += weight_j * correction
            lambdas[k] += delta_lambda

    def _solve_bend_constraints(self, lambdas: np.ndarray, dt: float) -> None:
        alpha = self.bend_compliance / (dt * dt)
        for k, (i, j, m) in enumerate(zip(self._bend_i, self._bend_j, self._bend_k)):
            curvature = (
                self.positions[i]
                - 2.0 * self.positions[j]
                + self.positions[m]
                - self._bend_rest[k]
            )
            weight_i = self.inverse_masses[i]
            weight_j = self.inverse_masses[j]
            weight_m = self.inverse_masses[m]
            denominator = weight_i + 4.0 * weight_j + weight_m + alpha
            if denominator <= 0.0:
                continue

            delta_lambda = (-curvature - alpha * lambdas[k]) / denominator
            self.positions[i] += weight_i * delta_lambda
            self.positions[j] -= 2.0 * weight_j * delta_lambda
            self.positions[m] += weight_m * delta_lambda
            lambdas[k] += delta_lambda

    def step(
        self,
        dt: float,
        *,
        gravity: tuple[float, float, float] = (0.0, -9.81, 0.0),
        substeps: int = 4,
        iterations: int = 12,
    ) -> None:
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and greater than zero")
        if substeps < 1 or iterations < 1:
            raise ValueError("substeps and iterations must be positive integers")

        acceleration = np.asarray(gravity, dtype=np.float64)
        if acceleration.shape != (3,) or not np.all(np.isfinite(acceleration)):
            raise ValueError("gravity must be a finite 3D vector")

        sub_dt = dt / substeps
        damping_factor = math.exp(-self.damping * sub_dt)
        fixed = self.inverse_masses == 0.0
        for _ in range(substeps):
            old_positions = self.positions.copy()
            displacement = self.positions - self.previous_positions
            self.positions[~fixed] += displacement[~fixed] * damping_factor + acceleration * (sub_dt * sub_dt)
            self.positions[fixed] = self._anchors[fixed]

            stretch_lambdas = np.zeros_like(self._stretch_rest)
            bend_lambdas = np.zeros_like(self._bend_rest)
            for _ in range(iterations):
                self._solve_distance_constraints(
                    self._stretch_i, self._stretch_j, self._stretch_rest,
                    self.stretch_compliance, stretch_lambdas, sub_dt,
                )
                self._solve_bend_constraints(bend_lambdas, sub_dt)

            self.previous_positions = old_positions
            self.previous_positions[fixed] = self._anchors[fixed]

    def constraint_errors(self) -> dict[str, float]:
        stretch_lengths = np.linalg.norm(
            self.positions[self._stretch_j] - self.positions[self._stretch_i], axis=1
        )
        stretch_error = np.abs(stretch_lengths - self._stretch_rest)

        current_curvature = (
            self.positions[self._bend_i]
            - 2.0 * self.positions[self._bend_j]
            + self.positions[self._bend_k]
        )
        bend_error = np.linalg.norm(current_curvature - self._bend_rest, axis=1)
        max_bend_error = float(np.max(bend_error)) if len(bend_error) else 0.0

        return {
            "max_stretch_error": float(np.max(stretch_error)),
            "max_bend_error": max_bend_error,
        }
