from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    RodDynamicState,
    circular_section_properties,
    lumped_mass_properties,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp
from experiments.strand_dynamics.cosserat_rod_momentum import (
    _kinetic_energy,
    implicit_euler_spatial_momentum_step,
)


_BETA_FIRST_CANTILEVER = 1.875104068711961


def _mode_shape(material_coordinate: np.ndarray) -> np.ndarray:
    beta = _BETA_FIRST_CANTILEVER
    sigma = (math.cosh(beta) + math.cos(beta)) / (math.sinh(beta) + math.sin(beta))
    argument = beta * material_coordinate
    raw = (
        np.cosh(argument) - np.cos(argument)
        - sigma * (np.sinh(argument) - np.sin(argument))
    )
    tip_value = math.cosh(beta) - math.cos(beta) - sigma * (math.sinh(beta) - math.sin(beta))
    return raw / tip_value


def _mode_slope(material_coordinate: np.ndarray, length: float) -> np.ndarray:
    beta = _BETA_FIRST_CANTILEVER
    sigma = (math.cosh(beta) + math.cos(beta)) / (math.sinh(beta) + math.sin(beta))
    argument = beta * material_coordinate
    tip_value = math.cosh(beta) - math.cos(beta) - sigma * (math.sinh(beta) - math.sin(beta))
    derivative = beta * (
        np.sinh(argument) + np.sin(argument)
        - sigma * (np.cosh(argument) - np.cos(argument))
    ) / tip_value
    return derivative / length


def euler_bernoulli_first_frequency(
    *,
    young_modulus: float,
    second_moment: float,
    density: float,
    area: float,
    length: float,
) -> float:
    values = (young_modulus, second_moment, density, area, length)
    if not all(np.isfinite(value) and value > 0.0 for value in values):
        raise ValueError("beam material, section, and length parameters must be finite and positive")
    return _BETA_FIRST_CANTILEVER**2 * math.sqrt(
        young_modulus * second_moment / (density * area * length**4)
    )


def _build_cantilever(
    node_count: int,
    *,
    length: float,
    radius: float,
    density: float,
    young_modulus: float,
    poisson_ratio: float,
    amplitude: float,
    shear_correction: float,
):
    if node_count < 3:
        raise ValueError("node_count must be at least three")
    scalars = (length, radius, density, young_modulus, poisson_ratio, amplitude, shear_correction)
    if not all(np.isfinite(value) for value in scalars):
        raise ValueError("cantilever parameters must be finite")
    if min(length, radius, density, young_modulus, amplitude, shear_correction) <= 0.0:
        raise ValueError("length, radius, density, Young's modulus, amplitude, and shear correction must be positive")
    if not -1.0 < poisson_ratio < 0.5:
        raise ValueError("Poisson ratio must lie in (-1, 0.5)")
    coordinate = np.linspace(0.0, 1.0, node_count)
    rest_positions = np.column_stack((
        np.zeros(node_count),
        np.zeros(node_count),
        length * coordinate,
    ))
    rest_rotations = np.broadcast_to(np.eye(3), (node_count, 3, 3)).copy()
    area, moments = circular_section_properties(radius)
    second_moment = moments[0]
    polar_moment = moments[0] + moments[1]
    shear_modulus = young_modulus / (2.0 * (1.0 + poisson_ratio))
    shear_stiffness = np.diag((
        shear_correction * shear_modulus * area,
        shear_correction * shear_modulus * area,
        young_modulus * area,
    ))
    curvature_stiffness = np.diag((
        young_modulus * moments[0],
        young_modulus * moments[1],
        shear_modulus * polar_moment,
    ))
    rod = DiscreteCosseratRod(
        rest_positions,
        rest_rotations,
        shear_stiffness=shear_stiffness,
        curvature_stiffness=curvature_stiffness,
    )
    mass = lumped_mass_properties(
        rod,
        density=density,
        cross_section_area=area,
        second_moments=moments,
    )
    shape = _mode_shape(coordinate)
    positions = rest_positions.copy()
    positions[:, 0] = amplitude * shape
    # The current element shear quadrature uses the left nodal director.
    # Keep the clamped first segment aligned with its fixed director, then
    # align each remaining nodal director with its outgoing segment chord.
    positions[1, 0] = positions[0, 0]
    rotations = []
    for index in range(node_count):
        segment = min(index, node_count - 2)
        edge = positions[segment + 1] - positions[segment]
        angle = math.atan2(float(edge[0]), float(edge[2]))
        rotations.append(so3_exp(np.array((0.0, angle, 0.0))))
    rotations = np.stack(rotations)
    state = RodDynamicState(
        positions,
        rotations,
        np.zeros((node_count, 3), dtype=np.float64),
        np.zeros((node_count, 3), dtype=np.float64),
        0.0,
    )
    frequency = euler_bernoulli_first_frequency(
        young_modulus=young_modulus,
        second_moment=second_moment,
        density=density,
        area=area,
        length=length,
    )
    return rod, mass, state, coordinate, shape, frequency


def _modal_amplitude(
    positions: np.ndarray,
    shape: np.ndarray,
    coordinate: np.ndarray,
) -> float:
    weights = np.ones(len(coordinate), dtype=np.float64)
    weights[[0, -1]] = 0.5
    weights /= float(len(coordinate) - 1)
    displacement = positions[:, 0]
    denominator = float(np.sum(weights * shape * shape))
    return float(np.sum(weights * shape * displacement) / denominator)


def _mechanical_energy(rod, state: RodDynamicState, mass) -> float:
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
    shear_correction: float = 1.0,
    amplitude: float = 1.0e-3,
    max_iterations: int = 30,
    relative_tolerance: float = 2e-9,
    absolute_tolerance: float = 1e-13,
) -> dict[str, object]:
    scalars = (dt, final_time, amplitude, shear_correction)
    if not all(np.isfinite(value) for value in scalars) or min(dt, final_time, amplitude, shear_correction) <= 0.0:
        raise ValueError("dt, final_time, amplitude, and shear_correction must be finite and positive")
    steps = int(round(final_time / dt))
    if steps < 1 or not np.isclose(steps * dt, final_time, rtol=1e-10, atol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")

    rod, mass, state, coordinate, shape, frequency = _build_cantilever(
        node_count,
        length=length,
        radius=radius,
        density=density,
        young_modulus=young_modulus,
        poisson_ratio=poisson_ratio,
        amplitude=amplitude,
        shear_correction=shear_correction,
    )
    initial_modal_amplitude = _modal_amplitude(state.positions, shape, coordinate)
    initial_tip_displacement = float(state.positions[-1, 0])
    initial_shape_residual = state.positions[:, 0] - initial_modal_amplitude * shape
    initial_shape_rms_error = float(np.sqrt(np.mean(initial_shape_residual**2)))
    initial_elastic = rod.elastic_energy(state.positions, state.rotations)
    initial_energy = _mechanical_energy(rod, state, mass)
    history = [{
        "time": 0.0,
        "modal_amplitude": initial_modal_amplitude,
        "analytic_modal_amplitude": initial_modal_amplitude,
        "tip_displacement": initial_tip_displacement,
        "analytic_tip_displacement": initial_tip_displacement,
        "absolute_nonlinear_residual": 0.0,
    }]
    max_residual = 0.0
    max_relative_residual = 0.0
    maximum_newton_iterations = 0
    total_line_search_trials = 0
    for step_index in range(steps):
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
                f"cantilever step {step_index} failed: {result.diagnostics.status}"
            )
        state = result.state
        diagnostics = result.diagnostics
        max_residual = max(max_residual, diagnostics.final_residual)
        max_relative_residual = max(max_relative_residual, diagnostics.final_relative_residual)
        maximum_newton_iterations = max(maximum_newton_iterations, diagnostics.iterations)
        total_line_search_trials += diagnostics.line_search_trials
        cosine = math.cos(frequency * state.time)
        history.append({
            "time": state.time,
            "modal_amplitude": _modal_amplitude(state.positions, shape, coordinate),
            "analytic_modal_amplitude": initial_modal_amplitude * cosine,
            "tip_displacement": float(state.positions[-1, 0]),
            "analytic_tip_displacement": initial_tip_displacement * cosine,
            "absolute_nonlinear_residual": diagnostics.final_residual,
        })

    modal_delta = np.asarray([
        row["modal_amplitude"] - row["analytic_modal_amplitude"] for row in history
    ])
    tip_delta = np.asarray([
        row["tip_displacement"] - row["analytic_tip_displacement"] for row in history
    ])
    final_energy = _mechanical_energy(rod, state, mass)
    energy_scale = max(abs(initial_energy), np.finfo(np.float64).tiny)
    return {
        "node_count": node_count,
        "element_count": node_count - 1,
        "dt": dt,
        "steps_requested": steps,
        "steps_completed": len(history) - 1,
        "failure_count": 0,
        "final_time": state.time,
        "fixed_nodes": [0],
        "external_generalized_loads": False,
        "damping": "none",
        "inertia_mode": "configuration_dependent",
        "elastic_hessian_mode": "exact",
        "newton_relative_tolerance": relative_tolerance,
        "newton_absolute_tolerance": absolute_tolerance,
        "maximum_newton_iterations": maximum_newton_iterations,
        "total_line_search_trials": total_line_search_trials,
        "maximum_absolute_residual": max_residual,
        "maximum_relative_residual": max_relative_residual,
        "initial_mechanical_energy": initial_energy,
        "initial_shear_stretch_energy": float(initial_elastic["shear_stretch"]),
        "initial_bend_twist_energy": float(initial_elastic["bend_twist"]),
        "initial_shape_residual_rms_m": initial_shape_rms_error,
        "final_mechanical_energy": final_energy,
        "relative_mechanical_energy_change": (final_energy - initial_energy) / energy_scale,
        "euler_bernoulli_reference_frequency_rad_per_s": frequency,
        "requested_mode_amplitude_m": amplitude,
        "initial_tip_displacement_m": initial_tip_displacement,
        "initial_modal_amplitude_m": initial_modal_amplitude,
        "modal_rms_error_m": float(np.sqrt(np.mean(modal_delta**2))),
        "modal_max_abs_error_m": float(np.max(np.abs(modal_delta))),
        "tip_rms_error_m": float(np.sqrt(np.mean(tip_delta**2))),
        "tip_max_abs_error_m": float(np.max(np.abs(tip_delta))),
        "final_modal_amplitude_m": history[-1]["modal_amplitude"],
        "final_analytic_modal_amplitude_m": history[-1]["analytic_modal_amplitude"],
        "history": history,
    }


def run_study(
    node_counts: tuple[int, ...] = (5, 9, 17),
    dts: tuple[float, ...] = (0.02, 0.01),
    final_time: float = 0.5,
    **parameters,
) -> dict[str, object]:
    ordered_nodes = tuple(sorted(set(int(value) for value in node_counts)))
    ordered_dts = tuple(sorted(set(float(value) for value in dts), reverse=True))
    if len(ordered_nodes) < 3 or ordered_nodes[0] < 3:
        raise ValueError("node_counts must contain at least three distinct values >= 3")
    if len(ordered_dts) < 2 or any(value <= 0.0 or not np.isfinite(value) for value in ordered_dts):
        raise ValueError("at least two finite, positive time steps are required")
    ratio = ordered_dts[0] / ordered_dts[1]
    integer_ratio = int(round(ratio))
    if integer_ratio < 2 or not np.isclose(ratio, integer_ratio, rtol=0.0, atol=1e-12):
        raise ValueError("the coarser time step must be an integer multiple of the finer step")
    cases = [
        run_case(node_count, dt, final_time, **parameters)
        for node_count in ordered_nodes
        for dt in ordered_dts
    ]
    by_key = {(case["node_count"], case["dt"]): case for case in cases}

    spatial_errors = []
    finest_nodes = ordered_nodes[-1]
    for dt in ordered_dts:
        reference = by_key[(finest_nodes, dt)]
        reference_history = reference["history"]
        for node_count in ordered_nodes[:-1]:
            candidate = by_key[(node_count, dt)]
            delta = np.asarray([
                left["modal_amplitude"] - right["modal_amplitude"]
                for left, right in zip(candidate["history"], reference_history, strict=True)
            ])
            spatial_errors.append({
                "candidate_nodes": node_count,
                "reference_nodes": finest_nodes,
                "dt": dt,
                "reference_kind": "finest_spatial_resolution_of_same_discrete_model",
                "modal_rms_difference_m": float(np.sqrt(np.mean(delta**2))),
                "modal_max_abs_difference_m": float(np.max(np.abs(delta))),
            })

    temporal_errors = []
    coarse_dt, fine_dt = ordered_dts
    for node_count in ordered_nodes:
        coarse = by_key[(node_count, coarse_dt)]["history"]
        fine = by_key[(node_count, fine_dt)]["history"]
        delta = np.asarray([
            coarse[index]["modal_amplitude"] - fine[index * integer_ratio]["modal_amplitude"]
            for index in range(len(coarse))
        ])
        temporal_errors.append({
            "node_count": node_count,
            "candidate_dt": coarse_dt,
            "reference_dt": fine_dt,
            "reference_kind": "smaller_timestep_of_same_discrete_model",
            "modal_rms_difference_m": float(np.sqrt(np.mean(delta**2))),
            "modal_max_abs_difference_m": float(np.max(np.abs(delta))),
        })
    return {
        "reference_model": "linear Euler-Bernoulli/Kirchhoff cantilever first bending mode",
        "discrete_model": "shearable nodal Cosserat rod with configuration-dependent sectional inertia",
        "scope": (
            "small-amplitude clamped-free cantilever transient; analytic Kirchhoff slender-beam limit, "
            "not a nonlinear DER code-to-code comparison"
        ),
        "parameters": {
            "length_m": parameters.get("length", 1.0),
            "radius_m": parameters.get("radius", 0.02),
            "density_kg_per_m3": parameters.get("density", 1000.0),
            "young_modulus_pa": parameters.get("young_modulus", 1.0e6),
            "poisson_ratio": parameters.get("poisson_ratio", 0.3),
            "shear_correction": parameters.get("shear_correction", 1.0),
            "requested_continuum_mode_amplitude_m": parameters.get("amplitude", 1.0e-3),
            "node_counts": list(ordered_nodes),
            "time_steps_s": list(ordered_dts),
            "final_time_s": final_time,
        },
        "spatial_reference": "finest computed node count at the same timestep",
        "temporal_reference": "smaller timestep at the same node count",
        "spatial_refinement_errors": spatial_errors,
        "temporal_refinement_errors": temporal_errors,
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare a nodal Cosserat cantilever transient with the analytic Kirchhoff mode."
    )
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
        "failure_count": sum(case["failure_count"] for case in payload["cases"]),
        "maximum_absolute_residual": max(case["maximum_absolute_residual"] for case in payload["cases"]),
        "maximum_modal_rms_error_m": max(case["modal_rms_error_m"] for case in payload["cases"]),
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
