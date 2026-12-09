from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import RodDynamicState
from experiments.strand_dynamics.cosserat_rod import so3_exp
from experiments.strand_dynamics.cosserat_rod_momentum import (
    implicit_euler_spatial_momentum_step,
)
from experiments.strand_dynamics.kirchhoff_dynamic_reference import _build_cantilever


def _der_first_bending_mode(
    node_count: int,
    *,
    length: float,
    radius: float,
    density: float,
    young_modulus: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Independent planar DER reference using discrete curvature-binormal energy.

    The small-slope planar curvature-binormal reduces to the centered second
    difference divided by h**2. The discrete bending energy is
    EI/2 * sum(kappa_i**2 * h), with the first two centerline vertices fixed
    to impose clamped position and tangent. No Cosserat director or shear
    variable enters this reference model.
    """
    if node_count < 4:
        raise ValueError("node_count must be at least four")
    scalars = (length, radius, density, young_modulus)
    if not all(np.isfinite(value) and value > 0.0 for value in scalars):
        raise ValueError("DER material and geometric parameters must be positive")
    area = math.pi * radius**2
    second_moment = math.pi * radius**4 / 4.0
    h = length / (node_count - 1)
    free_nodes = np.arange(2, node_count)
    curvature_operator = np.zeros((node_count - 2, len(free_nodes)))
    for joint in range(1, node_count - 1):
        for node, coefficient in ((joint - 1, 1.0), (joint, -2.0), (joint + 1, 1.0)):
            if node >= 2:
                curvature_operator[joint - 1, node - 2] += coefficient
    stiffness = young_modulus * second_moment / h**3 * (
        curvature_operator.T @ curvature_operator
    )
    nodal_weights = np.full(node_count, h)
    nodal_weights[-1] = 0.5 * h
    mass = density * area * nodal_weights[free_nodes]
    inverse_sqrt_mass = 1.0 / np.sqrt(mass)
    whitened = (
        inverse_sqrt_mass[:, None]
        * stiffness
        * inverse_sqrt_mass[None, :]
    )
    eigenvalues, eigenvectors = np.linalg.eigh(whitened)
    positive = np.flatnonzero(eigenvalues > 1e-12 * max(float(eigenvalues[-1]), 1.0))
    if positive.size == 0:
        raise RuntimeError("DER bending operator has no positive eigenvalue")
    index = int(positive[0])
    frequency = math.sqrt(float(eigenvalues[index]))
    mode = inverse_sqrt_mass * eigenvectors[:, index]
    if abs(float(mode[-1])) <= np.finfo(np.float64).tiny:
        raise RuntimeError("DER first bending mode has zero tip amplitude")
    mode /= mode[-1]
    return mode, mass, stiffness, frequency


def _der_backward_euler(
    mode: np.ndarray,
    mass: np.ndarray,
    stiffness: np.ndarray,
    dt: float,
    final_time: float,
    amplitude: float,
) -> list[np.ndarray]:
    steps = int(round(final_time / dt))
    if steps < 1 or not np.isclose(steps * dt, final_time, rtol=1e-10, atol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")
    q = amplitude * mode.copy()
    velocity = np.zeros_like(q)
    system = np.diag(mass) + dt * dt * stiffness
    history = [q.copy()]
    for _ in range(steps):
        rhs = mass * (q + dt * velocity)
        next_q = np.linalg.solve(system, rhs)
        next_velocity = (next_q - q) / dt
        q, velocity = next_q, next_velocity
        history.append(q.copy())
    return history


def run_case(
    node_count: int,
    dt: float,
    final_time: float,
    *,
    length: float = 1.0,
    radius: float = 0.02,
    density: float = 1000.0,
    young_modulus: float = 1.0e6,
    poisson_ratio: float = 0.3,
    amplitude: float = 1.0e-3,
    max_iterations: int = 30,
    relative_tolerance: float = 2e-9,
    absolute_tolerance: float = 1e-13,
) -> dict[str, object]:
    if not all(np.isfinite(value) and value > 0.0 for value in (dt, final_time, amplitude)):
        raise ValueError("dt, final_time, and amplitude must be finite and positive")
    mode, der_mass, der_stiffness, der_frequency = _der_first_bending_mode(
        node_count,
        length=length,
        radius=radius,
        density=density,
        young_modulus=young_modulus,
    )
    der_history = _der_backward_euler(
        mode, der_mass, der_stiffness, dt, final_time, amplitude
    )
    rod, rod_mass, state, _, _, _ = _build_cantilever(
        node_count,
        length=length,
        radius=radius,
        density=density,
        young_modulus=young_modulus,
        poisson_ratio=poisson_ratio,
        amplitude=amplitude,
        shear_correction=1.0,
    )
    state.positions[:, 0] = 0.0
    state.positions[2:, 0] = amplitude * mode
    state.positions[1, 0] = 0.0
    rotations = []
    for index in range(node_count):
        segment = min(index, node_count - 2)
        edge = state.positions[segment + 1] - state.positions[segment]
        angle = math.atan2(float(edge[0]), float(edge[2]))
        rotations.append(so3_exp(np.array((0.0, angle, 0.0))))
    state = RodDynamicState(
        state.positions.copy(),
        np.stack(rotations),
        np.zeros_like(state.linear_velocities),
        np.zeros_like(state.angular_velocities),
        state.time,
    )

    weights = np.full(node_count, length / (node_count - 1))
    weights[-1] *= 0.5
    weights = weights[2:] * density * math.pi * radius**2
    denominator = float(np.sum(weights * mode**2))

    def project(values: np.ndarray) -> float:
        return float(np.sum(weights * mode * values[2:, 0]) / denominator)

    history = []
    max_residual = 0.0
    max_relative_residual = 0.0
    max_iterations_used = 0
    steps = int(round(final_time / dt))
    if steps < 1 or not np.isclose(steps * dt, final_time, rtol=1e-10, atol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")
    for step_index in range(steps + 1):
        der_q = der_history[step_index]
        history.append({
            "time": step_index * dt,
            "der_modal_amplitude_m": float(np.sum(weights * mode * der_q) / denominator),
            "cosserat_modal_amplitude_m": project(state.positions),
            "der_tip_displacement_m": float(der_q[-1]),
            "cosserat_tip_displacement_m": float(state.positions[-1, 0]),
        })
        if step_index == steps:
            break
        result = implicit_euler_spatial_momentum_step(
            rod,
            state,
            rod_mass,
            dt,
            fixed_nodes=(0,),
            inertia_mode="configuration_dependent",
            elastic_hessian_mode="exact",
            max_iterations=max_iterations,
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
        )
        if not result.success:
            raise RuntimeError(
                f"Cosserat DER-comparison step {step_index} failed: {result.diagnostics.status}"
            )
        state = result.state
        max_residual = max(max_residual, result.diagnostics.final_residual)
        max_relative_residual = max(max_relative_residual, result.diagnostics.final_relative_residual)
        max_iterations_used = max(max_iterations_used, result.diagnostics.iterations)

    modal_error = np.asarray([
        row["cosserat_modal_amplitude_m"] - row["der_modal_amplitude_m"]
        for row in history
    ])
    tip_error = np.asarray([
        row["cosserat_tip_displacement_m"] - row["der_tip_displacement_m"]
        for row in history
    ])
    return {
        "node_count": node_count,
        "element_count": node_count - 1,
        "dt_s": dt,
        "final_time_s": final_time,
        "steps_completed": len(history) - 1,
        "failure_count": 0,
        "initialization": "deterministic_DER_first_bending_eigenmode",
        "random_seed": None,
        "newton_max_iterations": max_iterations,
        "newton_relative_tolerance": relative_tolerance,
        "newton_absolute_tolerance": absolute_tolerance,
        "fixed_nodes": [0],
        "external_loads": "none",
        "damping": "none",
        "amplitude_m": amplitude,
        "material_parameters": {
            "length_m": length,
            "radius_m": radius,
            "density_kg_per_m3": density,
            "young_modulus_pa": young_modulus,
            "poisson_ratio": poisson_ratio,
        },
        "der_reference": {
            "model": "planar discrete elastic rod with discrete curvature-binormal bending energy",
            "bending_energy": "0.5 * E*I / h^3 * ||D2 q||^2",
            "fixed_centerline_nodes": [0, 1],
            "first_bending_frequency_rad_per_s": der_frequency,
        },
        "cosserat_model": {
            "model": "shearable nodal Cosserat rod with configuration-dependent sectional inertia and exact elastic Hessian",
            "fixed_nodes": [0],
            "maximum_absolute_newton_residual": max_residual,
            "maximum_relative_newton_residual": max_relative_residual,
            "maximum_newton_iterations": max_iterations_used,
        },
        "modal_rms_difference_m": float(np.sqrt(np.mean(modal_error**2))),
        "modal_max_abs_difference_m": float(np.max(np.abs(modal_error))),
        "tip_rms_difference_m": float(np.sqrt(np.mean(tip_error**2))),
        "tip_max_abs_difference_m": float(np.max(np.abs(tip_error))),
        "history": history,
    }


def run_study(
    node_counts: tuple[int, ...] = (5, 9, 17),
    dts: tuple[float, ...] = (0.02, 0.01),
    final_time: float = 0.5,
    **parameters,
) -> dict[str, object]:
    nodes = tuple(sorted(set(int(value) for value in node_counts)))
    steps = tuple(sorted(set(float(value) for value in dts), reverse=True))
    if len(nodes) < 3 or nodes[0] < 4:
        raise ValueError("at least three distinct node counts >= 4 are required")
    if len(steps) < 2 or any(not np.isfinite(value) or value <= 0.0 for value in steps):
        raise ValueError("at least two positive finite time steps are required")
    if not np.isclose(steps[0] / steps[1], round(steps[0] / steps[1]), atol=1e-12, rtol=0.0):
        raise ValueError("coarse timestep must be an integer multiple of fine timestep")
    cases = [
        run_case(node_count, dt, final_time, **parameters)
        for node_count in nodes
        for dt in steps
    ]
    return {
        "reference_model": "independent planar discrete elastic rod (DER), centerline-only",
        "candidate_model": "shearable nodal Cosserat rod with configuration-dependent inertia",
        "scope": (
            "small-amplitude straight cantilever bending; planar DER curvature-binormal limit; "
            "shared material, mass density, geometry, clamped centerline position/tangent, "
            "no damping or external loads. Cosserat shear and sectional rotary inertia remain "
            "model discrepancies and are not tuned away."
        ),
        "parameters": {
            "node_counts": list(nodes),
            "time_steps_s": list(steps),
            "final_time_s": final_time,
            "newton_max_iterations": parameters.get("max_iterations", 30),
            "newton_relative_tolerance": parameters.get("relative_tolerance", 2e-9),
            "newton_absolute_tolerance": parameters.get("absolute_tolerance", 1e-13),
            "random_seed": None,
            "randomness": "none; deterministic generalized eigenmode initialization",
            **parameters,
        },
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Cosserat transient with an independent planar DER reference.")
    parser.add_argument("--nodes", type=int, nargs="+", default=[5, 9, 17])
    parser.add_argument("--dts", type=float, nargs="+", default=[0.02, 0.01])
    parser.add_argument("--final-time", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = run_study(tuple(args.nodes), tuple(args.dts), args.final_time)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "case_count": len(payload["cases"]),
        "maximum_modal_rms_difference_m": max(case["modal_rms_difference_m"] for case in payload["cases"]),
        "maximum_tip_rms_difference_m": max(case["tip_rms_difference_m"] for case in payload["cases"]),
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
