from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .strand import XPBDStrand


LENGTH = 1.0
FINAL_TIME = 0.5
REFERENCE_NODES = 16
REFERENCE_STRETCH_COMPLIANCE = 1e-8
REFERENCE_BEND_COMPLIANCE = 1e-3


def continuum_scaled_compliances(node_count: int, length: float = LENGTH) -> tuple[float, float]:
    if node_count < 3 or not np.isfinite(length) or length <= 0.0:
        raise ValueError("node_count must be at least 3 and length must be positive")
    spacing = length / (node_count - 1)
    reference_spacing = length / (REFERENCE_NODES - 1)
    ratio = spacing / reference_spacing
    return (
        REFERENCE_STRETCH_COMPLIANCE * ratio,
        REFERENCE_BEND_COMPLIANCE * ratio**3,
    )


def lumped_nodal_masses(node_count: int, length: float = LENGTH) -> np.ndarray:
    if node_count < 3 or not np.isfinite(length) or length <= 0.0:
        raise ValueError("node_count must be at least 3 and length must be positive")
    spacing = length / (node_count - 1)
    masses = np.full(node_count, spacing, dtype=np.float64)
    masses[0] *= 0.5
    masses[-1] *= 0.5
    return masses


def _build_strand(
    node_count: int,
    dt: float,
    substeps: int,
    stretch_compliance: float,
    bend_compliance: float,
    length: float = LENGTH,
    initial_lateral_velocity: float = 0.6,
) -> XPBDStrand:
    positions = np.zeros((node_count, 3), dtype=np.float64)
    positions[:, 1] = -np.linspace(0.0, length, node_count)
    nodal_masses = lumped_nodal_masses(node_count, length)
    inverse_masses = 1.0 / nodal_masses
    inverse_masses[0] = 0.0
    velocities = np.zeros_like(positions)
    velocities[:, 0] = np.linspace(0.0, initial_lateral_velocity, node_count)
    return XPBDStrand(
        positions,
        inverse_masses,
        initial_velocities=velocities,
        initial_dt=dt / substeps,
        stretch_compliance=stretch_compliance,
        bend_compliance=bend_compliance,
        damping=0.2,
    )


def run_case(
    node_count: int,
    dt: float,
    substeps: int,
    iterations: int,
    final_time: float,
    stretch_compliance: float,
    bend_compliance: float,
    initial_lateral_velocity: float = 0.6,
) -> tuple[dict[str, float | int], np.ndarray]:
    if node_count < 3 or substeps < 1 or iterations < 1:
        raise ValueError("node_count, substeps, and iterations are outside their valid ranges")
    if not all(np.isfinite(value) and value > 0.0 for value in (
        dt, final_time, stretch_compliance, bend_compliance
    )):
        raise ValueError("time and compliance parameters must be finite and positive")
    if not np.isfinite(initial_lateral_velocity) or initial_lateral_velocity < 0.0:
        raise ValueError("initial_lateral_velocity must be finite and non-negative")
    frame_count = int(round(final_time / dt))
    if frame_count < 1 or not np.isclose(frame_count * dt, final_time, rtol=1e-12, atol=1e-14):
        raise ValueError("final_time must be an integer multiple of dt")

    strand = _build_strand(
        node_count, dt, substeps, stretch_compliance, bend_compliance,
        initial_lateral_velocity=initial_lateral_velocity,
    )
    trajectory = np.empty((frame_count + 1, 3), dtype=np.float64)
    trajectory[0] = strand.positions[-1]
    start = time.perf_counter()
    for frame in range(frame_count):
        strand.step(dt, substeps=substeps, iterations=iterations)
        trajectory[frame + 1] = strand.positions[-1]
    elapsed = time.perf_counter() - start

    stretch_residual = (
        np.linalg.norm(strand.positions[1:] - strand.positions[:-1], axis=1)
        - strand._stretch_rest
    )
    bend_residual = (
        strand.positions[:-2] - 2.0 * strand.positions[1:-1]
        + strand.positions[2:] - strand._bend_rest
    )
    errors = strand.constraint_errors()
    metrics: dict[str, float | int] = {
        "nodes": node_count,
        "total_lumped_mass": float(np.sum(lumped_nodal_masses(node_count))),
        "movable_lumped_mass": float(np.sum(lumped_nodal_masses(node_count)[1:])),
        "dt": dt,
        "substeps": substeps,
        "iterations": iterations,
        "initial_lateral_velocity": initial_lateral_velocity,
        "frames": frame_count,
        "simulated_time": frame_count * dt,
        "simulation_seconds": elapsed,
        "milliseconds_per_frame": 1000.0 * elapsed / frame_count,
        "milliseconds_per_simulated_second": 1000.0 * elapsed / final_time,
        "max_stretch_error": errors["max_stretch_error"],
        "max_bend_error": errors["max_bend_error"],
        "stretch_constraint_energy": float(
            np.dot(stretch_residual, stretch_residual) / (2.0 * stretch_compliance)
        ),
        "bend_constraint_energy": float(
            np.sum(bend_residual * bend_residual) / (2.0 * bend_compliance)
        ),
        "tip_x": float(trajectory[-1, 0]),
        "tip_y": float(trajectory[-1, 1]),
        "tip_z": float(trajectory[-1, 2]),
    }
    if not np.all(np.isfinite(trajectory)) or not all(
        np.isfinite(value) for value in metrics.values() if isinstance(value, float)
    ):
        raise FloatingPointError("XPBD study produced non-finite state or metrics")
    return metrics, trajectory


def _trajectory_error(
    trajectory: np.ndarray,
    reference: np.ndarray,
    dt: float,
    reference_dt: float,
) -> tuple[float, float]:
    times = np.arange(len(trajectory), dtype=np.float64) * dt
    reference_times = np.arange(len(reference), dtype=np.float64) * reference_dt
    interpolated = np.column_stack([
        np.interp(times, reference_times, reference[:, axis])
        for axis in range(3)
    ])
    differences = np.linalg.norm(trajectory - interpolated, axis=1)
    return float(np.sqrt(np.mean(differences**2))), float(np.max(differences))


def _attach_reference_error(
    metrics: dict[str, float | int],
    trajectory: np.ndarray,
    reference: np.ndarray,
    dt: float,
    reference_dt: float,
) -> dict[str, float | int]:
    rms, maximum = _trajectory_error(trajectory, reference, dt, reference_dt)
    return {
        **metrics,
        "rms_tip_trajectory_error": rms,
        "max_tip_trajectory_error": maximum,
    }


def run_study() -> dict[str, object]:
    mesh_dt, mesh_substeps, mesh_iterations = 1.0 / 60.0, 4, 12
    mesh_reference_compliances = continuum_scaled_compliances(64)
    mesh_reference_metrics, mesh_reference = run_case(
        64, mesh_dt, mesh_substeps, mesh_iterations, FINAL_TIME,
        *mesh_reference_compliances,
    )
    mesh_results = []
    for nodes in (8, 16, 32, 64):
        scaled = continuum_scaled_compliances(nodes)
        for policy, compliances in (
            ("fixed_reference_compliance", (
                REFERENCE_STRETCH_COMPLIANCE, REFERENCE_BEND_COMPLIANCE
            )),
            ("continuum_scaled", scaled),
        ):
            metrics, trajectory = run_case(
                nodes, mesh_dt, mesh_substeps, mesh_iterations, FINAL_TIME,
                *compliances,
            )
            mesh_results.append({
                "compliance_policy": policy,
                **_attach_reference_error(
                    metrics, trajectory, mesh_reference, mesh_dt, mesh_dt
                ),
            })

    temporal_nodes = 32
    temporal_compliances = continuum_scaled_compliances(temporal_nodes)
    temporal_reference_dt = 1.0 / 240.0
    temporal_reference_metrics, temporal_reference = run_case(
        temporal_nodes, temporal_reference_dt, 1, 12, FINAL_TIME,
        *temporal_compliances,
    )
    timestep_results = []
    for dt in (1.0 / 120.0, 1.0 / 60.0, 1.0 / 30.0):
        metrics, trajectory = run_case(
            temporal_nodes, dt, 1, 12, FINAL_TIME, *temporal_compliances
        )
        timestep_results.append(_attach_reference_error(
            metrics, trajectory, temporal_reference, dt, temporal_reference_dt
        ))

    substep_reference_metrics, substep_reference = run_case(
        temporal_nodes, 1.0 / 60.0, 8, 12, FINAL_TIME, *temporal_compliances
    )
    substep_results = []
    for substeps in (1, 2, 4, 8):
        metrics, trajectory = run_case(
            temporal_nodes, 1.0 / 60.0, substeps, 12, FINAL_TIME,
            *temporal_compliances,
        )
        substep_results.append(_attach_reference_error(
            metrics, trajectory, substep_reference, 1.0 / 60.0, 1.0 / 60.0
        ))

    iteration_reference_metrics, iteration_reference = run_case(
        temporal_nodes, 1.0 / 60.0, 4, 24, FINAL_TIME, *temporal_compliances
    )
    iteration_results = []
    for iterations in (4, 8, 16, 24):
        metrics, trajectory = run_case(
            temporal_nodes, 1.0 / 60.0, 4, iterations, FINAL_TIME,
            *temporal_compliances,
        )
        iteration_results.append(_attach_reference_error(
            metrics, trajectory, iteration_reference, 1.0 / 60.0, 1.0 / 60.0
        ))

    compliance_reference_metrics, compliance_reference = run_case(
        temporal_nodes, 1.0 / 60.0, 4, 12, FINAL_TIME, *temporal_compliances
    )
    velocity_reference_metrics, velocity_reference = run_case(
        temporal_nodes, 1.0 / 60.0, 4, 12, FINAL_TIME,
        *temporal_compliances, initial_lateral_velocity=0.6,
    )
    velocity_results = []
    for velocity in (0.0, 0.3, 0.6, 1.2):
        metrics, trajectory = run_case(
            temporal_nodes, 1.0 / 60.0, 4, 12, FINAL_TIME,
            *temporal_compliances, initial_lateral_velocity=velocity,
        )
        velocity_results.append(_attach_reference_error(
            metrics, trajectory, velocity_reference, 1.0 / 60.0, 1.0 / 60.0
        ))

    compliance_results = []
    base_stretch, base_bend = temporal_compliances
    for parameter, factor in (
        ("stretch", 0.5), ("stretch", 2.0),
        ("bend", 0.5), ("bend", 2.0),
    ):
        stretch = base_stretch * factor if parameter == "stretch" else base_stretch
        bend = base_bend * factor if parameter == "bend" else base_bend
        metrics, trajectory = run_case(
            temporal_nodes, 1.0 / 60.0, 4, 12, FINAL_TIME, stretch, bend
        )
        compliance_results.append({
            "parameter": parameter,
            "factor": factor,
            **_attach_reference_error(
                metrics, trajectory, compliance_reference, 1.0 / 60.0, 1.0 / 60.0
            ),
        })

    return {
        "model": "XPBD point-mass strand with distance stretch and vector second-difference bend constraints",
        "length": LENGTH,
        "final_time": FINAL_TIME,
        "compliance_reference_nodes": REFERENCE_NODES,
        "reference_compliances": {
            "stretch": REFERENCE_STRETCH_COMPLIANCE,
            "bend": REFERENCE_BEND_COMPLIANCE,
        },
        "derived_compliance_scaling": {
            "stretch": "alpha_s(h) = alpha_s(h_ref) * h / h_ref",
            "bend": "alpha_b(h) = alpha_b(h_ref) * (h / h_ref)^3",
        },
        "mesh_reference": mesh_reference_metrics,
        "mesh_resolution": mesh_results,
        "temporal_reference": temporal_reference_metrics,
        "timestep_sensitivity": timestep_results,
        "substep_reference": substep_reference_metrics,
        "substep_sensitivity": substep_results,
        "iteration_reference": iteration_reference_metrics,
        "iteration_sensitivity": iteration_results,
        "compliance_reference": compliance_reference_metrics,
        "compliance_sensitivity": compliance_results,
        "initial_velocity_reference": velocity_reference_metrics,
        "initial_velocity_sensitivity": velocity_results,
        "interpretation": (
            "Trajectory errors use the stated discrete reference, not an exact continuum solution. "
            "The h and h^3 compliance laws follow the discrete energy scaling of the distance and "
            "second-difference constraints; measured dynamic agreement remains an experimental result."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run XPBD strand resolution and compliance calibration study.")
    parser.add_argument("--output", type=Path, default=Path("build/xpbd-resolution-study.json"))
    args = parser.parse_args()
    result = run_study()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "mesh_cases": len(result["mesh_resolution"]),
        "timestep_cases": len(result["timestep_sensitivity"]),
        "substep_cases": len(result["substep_sensitivity"]),
        "iteration_cases": len(result["iteration_sensitivity"]),
        "compliance_cases": len(result["compliance_sensitivity"]),
        "initial_velocity_cases": len(result["initial_velocity_sensitivity"]),
    }, indent=2))


if __name__ == "__main__":
    main()
