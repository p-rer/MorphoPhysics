from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.strand_dynamics.cosserat_discrete_modes import (
    _generalized_mass_matrix,
    first_bending_mode,
)
from experiments.strand_dynamics.cosserat_dynamics import RodDynamicState
from experiments.strand_dynamics.cosserat_rod import so3_exp, so3_log
from experiments.strand_dynamics.cosserat_rod_momentum import (
    _kinetic_energy,
    implicit_euler_spatial_momentum_step,
)
from experiments.strand_dynamics.kirchhoff_dynamic_reference import (
    _build_cantilever,
)


def _rest_state(rod) -> RodDynamicState:
    zeros = np.zeros_like(rod.rest_positions)
    return RodDynamicState(
        rod.rest_positions.copy(),
        rod.rest_rotations.copy(),
        zeros.copy(),
        zeros.copy(),
        0.0,
    )


def _configuration_coordinates(rod, state: RodDynamicState) -> np.ndarray:
    translations = state.positions - rod.rest_positions
    rotations = np.stack([
        so3_log(state.rotations[node] @ rod.rest_rotations[node].T)
        for node in range(len(rod.rest_positions))
    ])
    return np.column_stack((translations, rotations)).reshape(-1)


def _modal_amplitude(
    rod,
    mass_matrix: np.ndarray,
    mode: np.ndarray,
    state: RodDynamicState,
) -> float:
    coordinates = _configuration_coordinates(rod, state)
    denominator = float(mode @ mass_matrix @ mode)
    return float(mode @ mass_matrix @ coordinates / denominator)


def _mechanical_energy(rod, state, mass) -> float:
    elastic = float(rod.elastic_energy(state.positions, state.rotations)["total"])
    return elastic + _kinetic_energy(state, mass)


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
    shear_correction: float = 1.0,
    max_iterations: int = 30,
    relative_tolerance: float = 2e-9,
    absolute_tolerance: float = 1e-13,
) -> dict[str, object]:
    if not all(np.isfinite(value) and value > 0.0 for value in (dt, final_time, amplitude)):
        raise ValueError("dt, final_time, and amplitude must be finite and positive")
    steps = int(round(final_time / dt))
    if steps < 1 or not np.isclose(steps * dt, final_time, rtol=1e-10, atol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")

    rod, mass, _, _, _, continuum_frequency = _build_cantilever(
        node_count,
        length=length,
        radius=radius,
        density=density,
        young_modulus=young_modulus,
        poisson_ratio=poisson_ratio,
        amplitude=amplitude,
        shear_correction=shear_correction,
    )
    rest = _rest_state(rod)
    discrete_mode = first_bending_mode(rod, mass, rest, fixed_nodes=(0,))
    mode = discrete_mode.generalized_mode.reshape(-1)
    mass_matrix = _generalized_mass_matrix(mass, rest.rotations)
    coordinates = amplitude * mode.reshape(node_count, 6)
    positions = rest.positions + coordinates[:, :3]
    rotations = np.stack([
        so3_exp(coordinates[node, 3:]) @ rest.rotations[node]
        for node in range(node_count)
    ])
    state = RodDynamicState(
        positions,
        rotations,
        np.zeros_like(positions),
        np.zeros_like(positions),
        0.0,
    )
    initial_amplitude = _modal_amplitude(rod, mass_matrix, mode, state)
    initial_energy = _mechanical_energy(rod, state, mass)
    history = [{
        "time": 0.0,
        "modal_amplitude_m": initial_amplitude,
        "discrete_reference_amplitude_m": initial_amplitude,
        "tip_displacement_m": float(state.positions[-1, 0] - rod.rest_positions[-1, 0]),
        "discrete_reference_tip_m": initial_amplitude,
        "absolute_nonlinear_residual": 0.0,
    }]
    maximum_residual = 0.0
    maximum_relative_residual = 0.0
    maximum_iterations_used = 0
    for step in range(steps):
        result = implicit_euler_spatial_momentum_step(
            rod,
            state,
            mass,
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
                f"discrete-mode transient failed at step {step}: {result.diagnostics.status}"
            )
        state = result.state
        diagnostics = result.diagnostics
        maximum_residual = max(maximum_residual, diagnostics.final_residual)
        maximum_relative_residual = max(
            maximum_relative_residual, diagnostics.final_relative_residual
        )
        maximum_iterations_used = max(maximum_iterations_used, diagnostics.iterations)
        reference = initial_amplitude * np.cos(discrete_mode.angular_frequency * state.time)
        projected = _modal_amplitude(rod, mass_matrix, mode, state)
        history.append({
            "time": state.time,
            "modal_amplitude_m": projected,
            "discrete_reference_amplitude_m": reference,
            "tip_displacement_m": float(
                state.positions[-1, 0] - rod.rest_positions[-1, 0]
            ),
            "discrete_reference_tip_m": reference,
            "absolute_nonlinear_residual": diagnostics.final_residual,
        })

    errors = np.asarray([
        item["modal_amplitude_m"] - item["discrete_reference_amplitude_m"]
        for item in history
    ])
    final_energy = _mechanical_energy(rod, state, mass)
    energy_scale = max(abs(initial_energy), np.finfo(np.float64).tiny)
    return {
        "node_count": node_count,
        "element_count": node_count - 1,
        "dt_s": dt,
        "steps_requested": steps,
        "steps_completed": len(history) - 1,
        "failure_count": 0,
        "final_time_s": state.time,
        "fixed_nodes": [0],
        "external_generalized_loads": False,
        "damping": "none",
        "inertia_mode": "configuration_dependent",
        "elastic_hessian_mode": "exact",
        "initialization": "exact_discrete_linearized_first_bending_mode",
        "initial_modal_amplitude_m": initial_amplitude,
        "discrete_angular_frequency_rad_per_s": discrete_mode.angular_frequency,
        "continuum_euler_bernoulli_frequency_rad_per_s": continuum_frequency,
        "relative_frequency_difference_to_continuum": (
            discrete_mode.angular_frequency - continuum_frequency
        ) / continuum_frequency,
        "generalized_eigen_residual": discrete_mode.relative_eigen_residual,
        "eigenvalue_cluster_size": discrete_mode.eigenvalue_cluster_size,
        "initial_mechanical_energy_j": initial_energy,
        "final_mechanical_energy_j": final_energy,
        "relative_mechanical_energy_change": (final_energy - initial_energy) / energy_scale,
        "maximum_absolute_nonlinear_residual": maximum_residual,
        "maximum_relative_nonlinear_residual": maximum_relative_residual,
        "maximum_newton_iterations": maximum_iterations_used,
        "modal_rms_error_to_discrete_linear_reference_m": float(
            np.sqrt(np.mean(errors**2))
        ),
        "modal_max_abs_error_to_discrete_linear_reference_m": float(
            np.max(np.abs(errors))
        ),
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
    if len(nodes) < 3 or nodes[0] < 3:
        raise ValueError("at least three distinct node counts >= 3 are required")
    if len(steps) < 2 or any(not np.isfinite(value) or value <= 0.0 for value in steps):
        raise ValueError("at least two finite positive time steps are required")
    ratio = steps[0] / steps[1]
    integer_ratio = int(round(ratio))
    if integer_ratio < 2 or not np.isclose(ratio, integer_ratio, rtol=0.0, atol=1e-12):
        raise ValueError("the coarse timestep must be an integer multiple of the fine timestep")

    cases = [
        run_case(node_count, dt, final_time, **parameters)
        for node_count in nodes
        for dt in steps
    ]
    by_key = {(case["node_count"], case["dt_s"]): case for case in cases}
    temporal_errors = []
    for node_count in nodes:
        coarse = by_key[(node_count, steps[0])]["history"]
        fine = by_key[(node_count, steps[1])]["history"]
        delta = np.asarray([
            coarse[index]["modal_amplitude_m"]
            - fine[index * integer_ratio]["modal_amplitude_m"]
            for index in range(len(coarse))
        ])
        temporal_errors.append({
            "node_count": node_count,
            "coarse_dt_s": steps[0],
            "fine_dt_s": steps[1],
            "modal_rms_difference_m": float(np.sqrt(np.mean(delta**2))),
            "modal_max_abs_difference_m": float(np.max(np.abs(delta))),
        })
    return {
        "reference_model": "linearized discrete Cosserat rod generalized eigenmode",
        "integrator": "configuration-dependent spatial-momentum backward Euler",
        "scope": "small-amplitude clamped cantilever; no external loads or damping",
        "parameters": {
            "length_m": parameters.get("length", 1.0),
            "radius_m": parameters.get("radius", 0.02),
            "density_kg_per_m3": parameters.get("density", 1000.0),
            "young_modulus_pa": parameters.get("young_modulus", 1.0e6),
            "poisson_ratio": parameters.get("poisson_ratio", 0.3),
            "amplitude_m": parameters.get("amplitude", 1.0e-3),
            "node_counts": list(nodes),
            "time_steps_s": list(steps),
            "final_time_s": final_time,
        },
        "temporal_refinement_errors": temporal_errors,
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a clamped Cosserat cantilever initialized in its discrete first bending mode."
    )
    parser.add_argument("--nodes", type=int, nargs="+", default=[5, 9, 17])
    parser.add_argument("--dts", type=float, nargs="+", default=[0.02, 0.01])
    parser.add_argument("--final-time", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_study(tuple(args.nodes), tuple(args.dts), args.final_time)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "case_count": len(result["cases"]),
        "failure_count": sum(case["failure_count"] for case in result["cases"]),
        "maximum_modal_rms_error_m": max(
            case["modal_rms_error_to_discrete_linear_reference_m"]
            for case in result["cases"]
        ),
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
