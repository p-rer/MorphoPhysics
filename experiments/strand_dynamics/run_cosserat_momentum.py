from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    RodMassProperties,
    circular_section_properties,
    implicit_euler_step,
    lumped_mass_properties,
)
from experiments.strand_dynamics.cosserat_momentum import (
    momentum_snapshot,
    relative_momentum_drift,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp, so3_log


GEOMETRIES = ("straight", "curved", "twisted")
DAMPING_MODES = {
    "conservative": (0.0, 0.0),
    "rayleigh_damped": (0.5, 0.0002),
}


def _director_frames(positions: np.ndarray) -> np.ndarray:
    """Construct a discrete parallel-transport-like frame along a polyline."""
    edges = np.diff(positions, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths <= 1e-12):
        raise ValueError("centerline edges must have positive length")
    edge_tangents = edges / lengths[:, None]
    tangents = np.empty_like(positions)
    tangents[0] = edge_tangents[0]
    tangents[-1] = edge_tangents[-1]
    for index in range(1, len(positions) - 1):
        tangent = edge_tangents[index - 1] + edge_tangents[index]
        norm = float(np.linalg.norm(tangent))
        if norm <= 1e-10:
            raise ValueError("centerline has an antiparallel tangent transition")
        tangents[index] = tangent / norm

    frames = np.empty((len(positions), 3, 3), dtype=np.float64)
    for index, tangent in enumerate(tangents):
        if index == 0:
            reference = np.eye(3)[int(np.argmin(np.abs(tangent)))]
            director_one = reference - np.dot(reference, tangent) * tangent
        else:
            previous = frames[index - 1, :, 0]
            director_one = previous - np.dot(previous, tangent) * tangent
            if np.linalg.norm(director_one) <= 1e-10:
                reference = np.eye(3)[int(np.argmin(np.abs(tangent)))]
                director_one = reference - np.dot(reference, tangent) * tangent
        director_one /= np.linalg.norm(director_one)
        director_two = np.cross(tangent, director_one)
        frames[index] = np.column_stack((director_one, director_two, tangent))
    return frames


def build_free_case(
    node_count: int,
    geometry: str,
) -> tuple[DiscreteCosseratRod, RodMassProperties, RodDynamicState]:
    if node_count < 3:
        raise ValueError("node_count must be at least three")
    if geometry not in GEOMETRIES:
        raise ValueError(f"geometry must be one of {GEOMETRIES}")

    parameter = np.linspace(0.0, 1.0, node_count)
    length = 0.7
    if geometry == "curved":
        positions = np.column_stack((
            0.055 * (1.0 - np.cos(np.pi * parameter)),
            0.035 * np.sin(2.0 * np.pi * parameter),
            length * parameter,
        ))
    else:
        positions = np.column_stack((
            np.zeros(node_count),
            np.zeros(node_count),
            length * parameter,
        ))

    rotations = _director_frames(positions)
    if geometry == "twisted":
        rotations = np.stack([
            rotations[index] @ so3_exp(np.array((0.0, 0.0, 0.85 * parameter[index])))
            for index in range(node_count)
        ])

    shear_stiffness = np.diag((12.0, 16.0, 24.0))
    curvature_stiffness = np.diag((0.45, 0.72, 0.25))
    rod = DiscreteCosseratRod(
        positions,
        rotations,
        shear_stiffness=shear_stiffness,
        curvature_stiffness=curvature_stiffness,
    )

    radius = 0.008
    density = 950.0
    area, moments = circular_section_properties(radius)
    mass = lumped_mass_properties(
        rod,
        density=density,
        cross_section_area=area,
        second_moments=moments,
    )

    center = np.einsum("n,ni->i", mass.masses, positions) / np.sum(mass.masses)
    translation_velocity = np.array((0.025, -0.012, 0.018))
    angular_velocity = np.array((0.37, -0.21, 0.29))
    linear_velocities = translation_velocity[None, :] + np.cross(
        np.broadcast_to(angular_velocity, positions.shape),
        positions - center[None, :],
    )
    angular_velocities = np.broadcast_to(
        angular_velocity, (node_count, 3)
    ).copy()
    state = RodDynamicState(
        positions.copy(),
        rotations.copy(),
        linear_velocities,
        angular_velocities,
        0.0,
    )
    return rod, mass, state


def run_case(
    node_count: int,
    geometry: str,
    dt: float,
    final_time: float,
    damping_mode: str,
) -> dict[str, object]:
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if not np.isfinite(final_time) or final_time <= 0.0:
        raise ValueError("final_time must be finite and positive")
    if damping_mode not in DAMPING_MODES:
        raise ValueError(f"damping_mode must be one of {tuple(DAMPING_MODES)}")
    steps = int(round(final_time / dt))
    if steps < 1 or not np.isclose(steps * dt, final_time, rtol=1e-8, atol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")

    mass_damping, stiffness_damping = DAMPING_MODES[damping_mode]
    rod, mass, state = build_free_case(node_count, geometry)
    center = np.einsum("n,ni->i", mass.masses, state.positions) / np.sum(mass.masses)
    origin = center.copy()
    initial = momentum_snapshot(state, mass, origin=origin)
    maximum_linear_drift = 0.0
    maximum_angular_drift = 0.0
    maximum_absolute_nonlinear_residual = 0.0
    maximum_relative_nonlinear_residual = 0.0
    maximum_linear_residual = 0.0
    maximum_iterations = 0
    initial_mechanical_energy = None
    final_mechanical_energy = None
    cumulative_damping_dissipation = 0.0
    cumulative_external_work = 0.0
    cumulative_mechanical_energy_change = 0.0
    options = ImplicitEulerOptions(
        max_iterations=35,
        relative_tolerance=2e-9,
        absolute_tolerance=1e-13,
        mass_damping=mass_damping,
        stiffness_damping=stiffness_damping,
    )

    history = []
    for step_index in range(steps):
        result = implicit_euler_step(
            rod,
            state,
            mass,
            dt,
            options=options,
        )
        if not result.success:
            raise RuntimeError(
                f"{geometry}/{damping_mode} free-rod step {step_index} failed: "
                f"{result.diagnostics.status}"
            )
        diagnostics = result.diagnostics
        if initial_mechanical_energy is None:
            initial_mechanical_energy = (
                diagnostics.kinetic_energy_before + diagnostics.elastic_energy_before
            )
        final_mechanical_energy = (
            diagnostics.kinetic_energy_after + diagnostics.elastic_energy_after
        )
        cumulative_mechanical_energy_change += diagnostics.mechanical_energy_change
        cumulative_damping_dissipation += diagnostics.damping_dissipation_estimate
        cumulative_external_work += diagnostics.external_work_estimate
        state = result.state

        snapshot = momentum_snapshot(state, mass, origin=origin)
        linear_drift, angular_drift = relative_momentum_drift(initial, snapshot)
        maximum_linear_drift = max(maximum_linear_drift, linear_drift)
        maximum_angular_drift = max(maximum_angular_drift, angular_drift)
        maximum_absolute_nonlinear_residual = max(
            maximum_absolute_nonlinear_residual,
            diagnostics.final_residual,
        )
        maximum_relative_nonlinear_residual = max(
            maximum_relative_nonlinear_residual,
            diagnostics.final_relative_residual,
        )
        maximum_linear_residual = max(
            maximum_linear_residual,
            diagnostics.maximum_linear_relative_residual,
        )
        maximum_iterations = max(maximum_iterations, diagnostics.iterations)
        history.append({
            "step": step_index + 1,
            "time": state.time,
            "relative_linear_momentum_drift": linear_drift,
            "relative_angular_momentum_drift": angular_drift,
            "absolute_nonlinear_residual": diagnostics.final_residual,
            "relative_nonlinear_residual": diagnostics.final_relative_residual,
            "relative_linear_residual": diagnostics.maximum_linear_relative_residual,
            "mechanical_energy_change": diagnostics.mechanical_energy_change,
            "damping_dissipation_estimate": diagnostics.damping_dissipation_estimate,
            "external_work_estimate": diagnostics.external_work_estimate,
        })

    if initial_mechanical_energy is None or final_mechanical_energy is None:
        raise RuntimeError("momentum study completed without a time step")
    final = momentum_snapshot(state, mass, origin=origin)
    final_linear_drift, final_angular_drift = relative_momentum_drift(initial, final)
    mechanical_energy_change = final_mechanical_energy - initial_mechanical_energy
    energy_scale = max(abs(initial_mechanical_energy), np.finfo(np.float64).tiny)
    return {
        "geometry": geometry,
        "nodes": node_count,
        "dt": dt,
        "steps": steps,
        "final_time": state.time,
        "damping_mode": damping_mode,
        "fixed_nodes": [],
        "external_generalized_loads": False,
        "rayleigh_damping": {
            "mass_per_second": mass_damping,
            "stiffness_seconds": stiffness_damping,
        },
        "initial_linear_momentum": initial.linear.tolist(),
        "final_linear_momentum": final.linear.tolist(),
        "initial_angular_momentum_about_initial_com": initial.angular.tolist(),
        "final_angular_momentum_about_initial_com": final.angular.tolist(),
        "final_relative_linear_momentum_drift": final_linear_drift,
        "final_relative_angular_momentum_drift": final_angular_drift,
        "maximum_relative_linear_momentum_drift": maximum_linear_drift,
        "maximum_relative_angular_momentum_drift": maximum_angular_drift,
        "initial_mechanical_energy": initial_mechanical_energy,
        "final_mechanical_energy": final_mechanical_energy,
        "mechanical_energy_change": mechanical_energy_change,
        "relative_mechanical_energy_drift": mechanical_energy_change / energy_scale,
        "cumulative_mechanical_energy_change": cumulative_mechanical_energy_change,
        "cumulative_damping_dissipation_estimate": cumulative_damping_dissipation,
        "cumulative_external_work_estimate": cumulative_external_work,
        "maximum_absolute_nonlinear_residual": maximum_absolute_nonlinear_residual,
        "maximum_relative_nonlinear_residual": maximum_relative_nonlinear_residual,
        "maximum_relative_linear_residual": maximum_linear_residual,
        "maximum_newton_iterations": maximum_iterations,
        "final_state": {
            "material_coordinate": np.linspace(0.0, 1.0, node_count).tolist(),
            "positions": state.positions.tolist(),
            "rotations": state.rotations.tolist(),
            "linear_velocities": state.linear_velocities.tolist(),
            "angular_velocities": state.angular_velocities.tolist(),
        },
        "history": history,
    }


def _interpolate_reference_state(
    reference_state: dict[str, object],
    material_coordinates: np.ndarray,
) -> dict[str, np.ndarray]:
    reference_coordinates = np.asarray(
        reference_state["material_coordinate"], dtype=np.float64
    )
    reference_positions = np.asarray(reference_state["positions"], dtype=np.float64)
    reference_rotations = np.asarray(reference_state["rotations"], dtype=np.float64)
    reference_linear = np.asarray(
        reference_state["linear_velocities"], dtype=np.float64
    )
    reference_angular = np.asarray(
        reference_state["angular_velocities"], dtype=np.float64
    )
    if (
        reference_coordinates.ndim != 1
        or len(reference_coordinates) < 2
        or np.any(np.diff(reference_coordinates) <= 0.0)
    ):
        raise ValueError("reference material coordinates must be strictly increasing")
    if material_coordinates.ndim != 1 or np.any(
        (material_coordinates < reference_coordinates[0])
        | (material_coordinates > reference_coordinates[-1])
    ):
        raise ValueError("comparison coordinates must lie inside the reference domain")

    positions = np.column_stack([
        np.interp(material_coordinates, reference_coordinates, reference_positions[:, axis])
        for axis in range(3)
    ])
    linear = np.column_stack([
        np.interp(material_coordinates, reference_coordinates, reference_linear[:, axis])
        for axis in range(3)
    ])
    angular = np.column_stack([
        np.interp(material_coordinates, reference_coordinates, reference_angular[:, axis])
        for axis in range(3)
    ])

    rotations = np.empty((len(material_coordinates), 3, 3), dtype=np.float64)
    for output_index, coordinate in enumerate(material_coordinates):
        right = int(np.searchsorted(reference_coordinates, coordinate, side="right"))
        if right == 0:
            rotations[output_index] = reference_rotations[0]
            continue
        if right >= len(reference_coordinates):
            rotations[output_index] = reference_rotations[-1]
            continue
        left = right - 1
        width = reference_coordinates[right] - reference_coordinates[left]
        fraction = float((coordinate - reference_coordinates[left]) / width)
        relative = reference_rotations[left].T @ reference_rotations[right]
        rotations[output_index] = (
            reference_rotations[left] @ so3_exp(fraction * so3_log(relative))
        )
    return {
        "positions": positions,
        "rotations": rotations,
        "linear_velocities": linear,
        "angular_velocities": angular,
    }


def _refinement_error(
    candidate_case: dict[str, object],
    reference_case: dict[str, object],
) -> dict[str, float]:
    candidate_state = candidate_case["final_state"]
    reference_state = reference_case["final_state"]
    coordinates = np.asarray(
        candidate_state["material_coordinate"], dtype=np.float64
    )
    reference = _interpolate_reference_state(reference_state, coordinates)

    position_delta = (
        np.asarray(candidate_state["positions"], dtype=np.float64)
        - reference["positions"]
    )
    reference_length = max(
        float(np.sum(np.linalg.norm(np.diff(reference["positions"], axis=0), axis=1))),
        np.finfo(np.float64).tiny,
    )
    position_norms = np.linalg.norm(position_delta, axis=1)

    candidate_rotations = np.asarray(candidate_state["rotations"], dtype=np.float64)
    orientation_errors = np.array([
        np.linalg.norm(so3_log(reference["rotations"][index].T @ candidate_rotations[index]))
        for index in range(len(coordinates))
    ])

    linear_delta = (
        np.asarray(candidate_state["linear_velocities"], dtype=np.float64)
        - reference["linear_velocities"]
    )
    angular_delta = (
        np.asarray(candidate_state["angular_velocities"], dtype=np.float64)
        - reference["angular_velocities"]
    )
    linear_scale = max(
        float(np.sqrt(np.mean(np.sum(reference["linear_velocities"] ** 2, axis=1)))),
        np.finfo(np.float64).tiny,
    )
    angular_scale = max(
        float(np.sqrt(np.mean(np.sum(reference["angular_velocities"] ** 2, axis=1)))),
        np.finfo(np.float64).tiny,
    )
    return {
        "position_rms_relative_to_reference_length": float(
            np.sqrt(np.mean(position_norms**2)) / reference_length
        ),
        "position_max_relative_to_reference_length": float(
            np.max(position_norms) / reference_length
        ),
        "orientation_rms_radians": float(np.sqrt(np.mean(orientation_errors**2))),
        "orientation_max_radians": float(np.max(orientation_errors)),
        "linear_velocity_rms_relative": float(
            np.sqrt(np.mean(np.sum(linear_delta**2, axis=1))) / linear_scale
        ),
        "angular_velocity_rms_relative": float(
            np.sqrt(np.mean(np.sum(angular_delta**2, axis=1))) / angular_scale
        ),
    }


def run_study(
    node_counts: tuple[int, ...] = (5, 9, 17),
    dts: tuple[float, ...] = (0.0005, 0.00025),
    final_time: float = 0.001,
) -> dict[str, object]:
    ordered_nodes = tuple(sorted(set(int(value) for value in node_counts)))
    if len(ordered_nodes) < 3 or ordered_nodes[0] < 3:
        raise ValueError("at least three distinct node counts >= 3 are required")
    ordered_dts = tuple(sorted(set(float(value) for value in dts), reverse=True))
    if len(ordered_dts) < 2:
        raise ValueError("at least two distinct time steps are required")
    if any(not np.isfinite(value) or value <= 0.0 for value in ordered_dts):
        raise ValueError("all time steps must be finite and positive")
    if not np.isfinite(final_time) or final_time <= 0.0:
        raise ValueError("final_time must be finite and positive")

    cases = [
        run_case(node_count, geometry, dt, final_time, damping_mode)
        for node_count in ordered_nodes
        for geometry in GEOMETRIES
        for damping_mode in DAMPING_MODES
        for dt in ordered_dts
    ]
    by_key = {
        (case["nodes"], case["geometry"], case["damping_mode"], case["dt"]): case
        for case in cases
    }
    finest_nodes = ordered_nodes[-1]
    finest_dt = ordered_dts[-1]
    spatial_errors = []
    for node_count in ordered_nodes[:-1]:
        for geometry in GEOMETRIES:
            for damping_mode in DAMPING_MODES:
                for dt in ordered_dts:
                    candidate = by_key[(node_count, geometry, damping_mode, dt)]
                    reference = by_key[(finest_nodes, geometry, damping_mode, dt)]
                    spatial_errors.append({
                        "geometry": geometry,
                        "damping_mode": damping_mode,
                        "dt": dt,
                        "candidate_nodes": node_count,
                        "reference_nodes": finest_nodes,
                        "reference_kind": "finest_spatial_resolution_of_same_discrete_model",
                        **_refinement_error(candidate, reference),
                    })

    temporal_errors = []
    for node_count in ordered_nodes:
        for geometry in GEOMETRIES:
            for damping_mode in DAMPING_MODES:
                candidate = by_key[(node_count, geometry, damping_mode, ordered_dts[0])]
                reference = by_key[(node_count, geometry, damping_mode, finest_dt)]
                temporal_errors.append({
                    "geometry": geometry,
                    "damping_mode": damping_mode,
                    "nodes": node_count,
                    "candidate_dt": ordered_dts[0],
                    "reference_dt": finest_dt,
                    "reference_kind": "smallest_timestep_of_same_discrete_model",
                    **_refinement_error(candidate, reference),
                })
    refinement_error_names = (
        "position_rms_relative_to_reference_length",
        "position_max_relative_to_reference_length",
        "orientation_rms_radians",
        "orientation_max_radians",
        "linear_velocity_rms_relative",
        "angular_velocity_rms_relative",
    )
    if not all(
        np.isfinite(entry[name])
        for entry in spatial_errors + temporal_errors
        for name in refinement_error_names
    ):
        raise FloatingPointError("refinement comparison produced a non-finite error")

    return {
        "model": "local_nodal_shearable_cosserat_rod",
        "integrator": "implicit_euler_with_frozen_step_inertia_and_no_gyroscopic_term",
        "purpose": "free_rod_energy_and_momentum_diagnostics",
        "angular_velocity_frame": "world",
        "angular_momentum": "orbital_about_fixed_initial_com_plus_spatial_sectional_spin",
        "linear_momentum_expected_to_be_conserved_in_unforced_conservative_cases": True,
        "angular_momentum_is_expected_to_be_exactly_conserved_by_this_approximate_step": False,
        "energy_reference": "initial_mechanical_energy_of_same_discrete_case",
        "absolute_nonlinear_tolerance": 1e-13,
        "relative_nonlinear_tolerance": 2e-9,
        "spatial_refinement_is_provided_by_node_counts": list(ordered_nodes),
        "time_refinement_is_provided_by_dts": list(ordered_dts),
        "spatial_reference": "finest_node_count_at_same_geometry_damping_and_timestep",
        "temporal_reference": "smallest_timestep_at_same_geometry_damping_and_node_count",
        "refinement_metrics": [
            "position_rms_relative_to_reference_length",
            "position_max_relative_to_reference_length",
            "orientation_rms_radians",
            "orientation_max_radians",
            "linear_velocity_rms_relative",
            "angular_velocity_rms_relative",
        ],
        "spatial_refinement_errors": spatial_errors,
        "temporal_refinement_errors": temporal_errors,
        "damping_modes": {
            name: {"mass_per_second": values[0], "stiffness_seconds": values[1]}
            for name, values in DAMPING_MODES.items()
        },
        "final_time": final_time,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Measure energy and momentum drift for conservative and Rayleigh-damped "
            "free Cosserat rods at multiple spatial and temporal resolutions."
        )
    )
    parser.add_argument("--nodes", type=int, nargs="+", default=[5, 9, 17])
    parser.add_argument("--dts", type=float, nargs="+", default=[0.0005, 0.00025])
    parser.add_argument("--final-time", type=float, default=0.001)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build/cosserat-momentum.json"),
    )
    args = parser.parse_args()
    payload = run_study(tuple(args.nodes), tuple(args.dts), args.final_time)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
