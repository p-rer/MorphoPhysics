from __future__ import annotations

import math

import numpy as np


class OscillatorBatch:
    """Vectorized independent damped linear oscillators."""

    def __init__(
        self,
        mass: float | np.ndarray,
        stiffness: float | np.ndarray,
        damping: float | np.ndarray,
        positions: np.ndarray,
        velocities: np.ndarray,
    ) -> None:
        x = np.asarray(positions, dtype=np.float64)
        v = np.asarray(velocities, dtype=np.float64)
        if x.ndim != 1 or x.size == 0 or v.shape != x.shape:
            raise ValueError("positions and velocities must be non-empty 1D arrays of equal shape")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(v)):
            raise ValueError("initial state must contain only finite values")

        self.mass = self._parameter("mass", mass, x.size)
        self.stiffness = self._parameter("stiffness", stiffness, x.size)
        self.damping = self._parameter("damping", damping, x.size)
        if np.any(self.mass <= 0.0):
            raise ValueError("mass must be strictly positive")
        if np.any(self.stiffness < 0.0) or np.any(self.damping < 0.0):
            raise ValueError("stiffness and damping must be non-negative")

        with np.errstate(over="ignore", invalid="ignore"):
            initial_energy = 0.5 * (
                self.mass * v * v + self.stiffness * x * x
            )
        if not np.all(np.isfinite(initial_energy)):
            raise ValueError("initial state energy must be finite")

        self.positions = x.copy()
        self.velocities = v.copy()
        self.steps = 0

    @staticmethod
    def _parameter(name: str, value: float | np.ndarray, size: int) -> np.ndarray:
        parameter = np.asarray(value, dtype=np.float64)
        if parameter.ndim == 0:
            parameter = np.full(size, float(parameter), dtype=np.float64)
        if parameter.shape != (size,) or not np.all(np.isfinite(parameter)):
            raise ValueError(f"{name} must be finite and scalar or have shape ({size},)")
        return parameter.copy()

    def energy(self) -> np.ndarray:
        return 0.5 * (
            self.mass * self.velocities * self.velocities
            + self.stiffness * self.positions * self.positions
        )

    def exact_state(
        self,
        time: float,
        initial_positions: np.ndarray,
        initial_velocities: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not math.isfinite(time) or time < 0.0:
            raise ValueError("time must be finite and non-negative")
        x0 = np.asarray(initial_positions, dtype=np.float64)
        v0 = np.asarray(initial_velocities, dtype=np.float64)
        if x0.shape != self.positions.shape or v0.shape != self.positions.shape:
            raise ValueError("initial state arrays must match the batch shape")
        if not np.all(np.isfinite(x0)) or not np.all(np.isfinite(v0)):
            raise ValueError("initial state arrays must be finite")

        alpha = self.damping / (2.0 * self.mass)
        omega_squared = self.stiffness / self.mass
        discriminant = alpha * alpha - omega_squared
        tolerance = 32.0 * np.finfo(np.float64).eps * np.maximum(alpha * alpha, omega_squared)
        underdamped = discriminant < -tolerance
        overdamped = discriminant > tolerance
        critical = ~(underdamped | overdamped)
        next_x = np.empty_like(x0)
        next_v = np.empty_like(v0)

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if np.any(underdamped):
                frequency = np.sqrt(-discriminant[underdamped])
                decay = np.exp(-alpha[underdamped] * time)
                sine = np.sin(frequency * time)
                cosine = np.cos(frequency * time)
                b = (v0[underdamped] + alpha[underdamped] * x0[underdamped]) / frequency
                next_x[underdamped] = decay * (
                    x0[underdamped] * cosine + b * sine
                )
                next_v[underdamped] = decay * (
                    v0[underdamped] * cosine
                    - (
                        omega_squared[underdamped] * x0[underdamped]
                        + alpha[underdamped] * v0[underdamped]
                    ) / frequency * sine
                )

            if np.any(overdamped):
                root = np.sqrt(discriminant[overdamped])
                r1 = -alpha[overdamped] + root
                r2 = -alpha[overdamped] - root
                a = (v0[overdamped] - r2 * x0[overdamped]) / (r1 - r2)
                b = (r1 * x0[overdamped] - v0[overdamped]) / (r1 - r2)
                e1 = np.exp(r1 * time)
                e2 = np.exp(r2 * time)
                next_x[overdamped] = a * e1 + b * e2
                next_v[overdamped] = a * r1 * e1 + b * r2 * e2

            if np.any(critical):
                decay = np.exp(-alpha[critical] * time)
                b = v0[critical] + alpha[critical] * x0[critical]
                next_x[critical] = decay * (x0[critical] + b * time)
                next_v[critical] = decay * (v0[critical] - alpha[critical] * b * time)

        if not np.all(np.isfinite(next_x)) or not np.all(np.isfinite(next_v)):
            raise FloatingPointError("exact reference solution is non-finite")
        return next_x, next_v

    def step(self, dt: float, method: str = "implicit_euler") -> dict[str, float | None]:
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and greater than zero")
        if method not in {"explicit_euler", "symplectic_euler", "implicit_euler"}:
            raise ValueError("method must be explicit_euler, symplectic_euler, or implicit_euler")

        x = self.positions
        v = self.velocities
        energy_before = self.energy()
        equation_residual: np.ndarray | None = None
        normalized_residual: np.ndarray | None = None

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if method == "explicit_euler":
                acceleration = -(self.damping * v + self.stiffness * x) / self.mass
                next_x = x + dt * v
                next_v = v + dt * acceleration
            elif method == "symplectic_euler":
                acceleration = -(self.damping * v + self.stiffness * x) / self.mass
                next_v = v + dt * acceleration
                next_x = x + dt * next_v
            else:
                denominator = self.mass + dt * self.damping + dt * dt * self.stiffness
                if not np.all(np.isfinite(denominator)):
                    raise FloatingPointError("non-finite implicit-system denominator; the previous state was preserved")
                next_v = (self.mass * v - dt * self.stiffness * x) / denominator
                next_x = x + dt * next_v
                inertial_term = self.mass * (next_v - v)
                damping_term = dt * self.damping * next_v
                elastic_term = dt * self.stiffness * next_x
                equation_residual = inertial_term + damping_term + elastic_term
                residual_scale = (
                    np.abs(inertial_term) + np.abs(damping_term) + np.abs(elastic_term)
                )
                normalized_residual = np.abs(equation_residual) / np.maximum(
                    residual_scale, np.finfo(np.float64).tiny
                )

            next_energy = 0.5 * (
                self.mass * next_v * next_v
                + self.stiffness * next_x * next_x
            )

        if not np.all(np.isfinite(next_x)) or not np.all(np.isfinite(next_v)):
            raise FloatingPointError("non-finite candidate state; the previous state was preserved")
        if not np.all(np.isfinite(next_energy)):
            raise FloatingPointError("non-finite candidate energy; the previous state was preserved")
        energy_change = next_energy - energy_before
        if not np.all(np.isfinite(energy_change)):
            raise FloatingPointError("non-finite energy change; the previous state was preserved")
        if equation_residual is not None and (
            not np.all(np.isfinite(equation_residual))
            or not np.all(np.isfinite(normalized_residual))
        ):
            raise FloatingPointError("non-finite implicit equation residual; the previous state was preserved")

        self.positions = next_x
        self.velocities = next_v
        self.steps += 1

        residual_max = None
        normalized_residual_max = None
        if equation_residual is not None:
            residual_max = float(np.max(np.abs(equation_residual)))
            normalized_residual_max = float(np.max(normalized_residual))

        return {
            "max_energy_change": float(np.max(energy_change)),
            "max_equation_residual": residual_max,
            "max_normalized_equation_residual": normalized_residual_max,
        }
