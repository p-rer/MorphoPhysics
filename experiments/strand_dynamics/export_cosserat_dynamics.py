from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    RodMassProperties,
    assemble_implicit_euler_newton_system,
    implicit_euler_step,
    circular_section_properties,
    lumped_mass_properties,
    lumped_mass_properties_variable_density,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp
from experiments.strand_dynamics.run_cosserat_dynamics import _build_case


def build_dynamic_system(node_count: int, dt: float, seed: int) -> dict[str, np.ndarray | int | float]:
    if node_count < 2:
        raise ValueError("node_count must be at least two")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    rng = np.random.default_rng(seed)
    parameter = np.linspace(0.0, 1.0, node_count)
    rest_positions = np.column_stack((
        0.04 * np.cos(0.8 * np.pi * parameter),
        0.03 * np.sin(0.8 * np.pi * parameter),
        0.7 * parameter,
    ))
    rest_rotations = np.broadcast_to(np.eye(3), (node_count, 3, 3)).copy()
    radius = 0.008
    density = 950.0
    young = 8.0e5
    poisson = 0.32
    shear_modulus = young / (2.0 * (1.0 + poisson))
    area, moments = circular_section_properties(radius)
    shear = np.diag((
        0.85 * shear_modulus * area,
        0.85 * shear_modulus * area,
        young * area,
    ))
    curvature = np.diag((
        young * moments[0],
        young * moments[1],
        shear_modulus * sum(moments),
    ))
    rod = DiscreteCosseratRod(
        rest_positions, rest_rotations,
        shear_stiffness=shear, curvature_stiffness=curvature,
    )
    mass = lumped_mass_properties(
        rod, density=density, cross_section_area=area,
        second_moments=moments,
    )
    positions = rest_positions + rng.normal(scale=8e-4, size=rest_positions.shape)
    rotations = np.stack([
        so3_exp(rng.normal(scale=0.018, size=3)) @ rest_rotations[index]
        for index in range(node_count)
    ])
    linear_velocity = rng.normal(scale=0.015, size=rest_positions.shape)
    angular_velocity = rng.normal(scale=0.02, size=rest_positions.shape)
    linear_velocity[0] = 0.0
    angular_velocity[0] = 0.0
    state = RodDynamicState(
        positions, rotations, linear_velocity, angular_velocity, 0.0
    )
    options = ImplicitEulerOptions(
        mass_damping=0.04,
        stiffness_damping=0.0015,
        relative_tolerance=1e-10,
        fixed_nodes=(0,),
    )
    gravity = np.array((0.0, -9.81, 0.0))
    external_force = np.zeros((node_count, 6), dtype=np.float64)
    external_force[:, :3] = mass.masses[:, None] * gravity
    increment = np.zeros((node_count, 6), dtype=np.float64)
    system = assemble_implicit_euler_newton_system(
        rod, state, mass, dt,
        external_force=external_force,
        options=options,
        increment=increment,
    )
    diagonal = np.asarray(system["diagonal"], dtype=np.float64)
    lower = np.asarray(system["lower"], dtype=np.float64)
    rhs = np.asarray(system["rhs"], dtype=np.float64).reshape(-1)
    block_count = len(diagonal)
    dense = np.zeros((6 * block_count, 6 * block_count), dtype=np.float64)
    for index in range(block_count):
        current = slice(6 * index, 6 * (index + 1))
        dense[current, current] = diagonal[index]
        if index + 1 < block_count:
            following = slice(6 * (index + 1), 6 * (index + 2))
            dense[following, current] = lower[index]
            dense[current, following] = lower[index].T
    try:
        np.linalg.cholesky(dense)
        reference = np.linalg.solve(dense, rhs)
    except np.linalg.LinAlgError as error:
        raise AssertionError("implicit Cosserat Newton matrix is not SPD") from error
    residual = dense @ reference - rhs
    relative_residual = float(
        np.linalg.norm(residual) / max(np.linalg.norm(rhs), 1e-30)
    )
    if not np.isfinite(relative_residual) or relative_residual > 2e-11:
        raise AssertionError("dense implicit Newton reference residual exceeded tolerance")
    return {
        "block_size": 6,
        "block_count": block_count,
        "diagonal_blocks": diagonal,
        "lower_blocks": lower,
        "rhs": rhs,
        "reference_solution": reference,
        "relative_residual": relative_residual,
        "residual_scale": float(system["scale"]),
        "dt": dt,
        "node_count": node_count,
        "seed": seed,
        "max_iterations": options.max_iterations,
        "max_line_search_iterations": options.max_line_search_iterations,
        "relative_tolerance": options.relative_tolerance,
        "absolute_tolerance": options.absolute_tolerance,
        "armijo": options.armijo,
        "backtracking": options.backtracking,
        "mass_damping": options.mass_damping,
        "stiffness_damping": options.stiffness_damping,
        "rotation_chart_limit": options.rotation_chart_limit,
        "rotation_length_scale": -1.0,
        "fixed_nodes": np.asarray(options.fixed_nodes, dtype=np.int64),
        "rest_positions": rod.rest_positions,
        "rest_rotations": rod.rest_rotations,
        "rest_lengths": rod.rest_lengths,
        "rest_shear": rod.rest_shear,
        "rest_relative_rotations": rod.rest_relative_rotations,
        "shear_stiffness": rod.shear_stiffness,
        "curvature_stiffness": rod.curvature_stiffness,
        "masses": mass.masses,
        "body_rotational_inertia": mass.body_rotational_inertia,
        "positions": state.positions,
        "rotations": state.rotations,
        "linear_velocities": state.linear_velocities,
        "angular_velocities": state.angular_velocities,
        "external_force": external_force,
        "increment": increment,
    }


def build_coupled_variable_density_system(
    node_count: int = 9,
    dt: float = 1.0 / 240.0,
    seed: int = 1741,
    *,
    winding: float = 0.8,
    twist_rate: float = 0.35,
    density_gradient: float = 0.35,
) -> dict[str, np.ndarray | int | float]:
    if node_count < 3:
        raise ValueError("node_count must be at least three")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if not np.isfinite(winding) or winding < 0.0:
        raise ValueError("winding must be finite and non-negative")
    if not np.isfinite(twist_rate):
        raise ValueError("twist_rate must be finite")
    if not np.isfinite(density_gradient) or abs(density_gradient) >= 1.0:
        raise ValueError("density_gradient must be finite with absolute value below one")

    rng = np.random.default_rng(seed)
    parameter = np.linspace(0.0, 1.0, node_count)
    angle = winding * np.pi * parameter
    radius = 0.04
    length = 0.7
    rest_positions = np.column_stack((
        radius * np.cos(angle),
        radius * np.sin(angle),
        length * parameter,
    ))

    tangent = np.column_stack((
        -radius * winding * np.pi * np.sin(angle),
        radius * winding * np.pi * np.cos(angle),
        np.full(node_count, length),
    ))
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    director_one = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(node_count)))
    director_two = np.cross(tangent, director_one)
    parallel_frames = np.stack((director_one, director_two, tangent), axis=2)
    rest_rotations = np.stack([
        parallel_frames[index] @ so3_exp(np.array((0.0, 0.0, twist_rate * parameter[index])))
        for index in range(node_count)
    ])

    young = 8.0e5
    poisson = 0.32
    density = 950.0
    shear_modulus = young / (2.0 * (1.0 + poisson))
    area, moments = circular_section_properties(radius=0.008)
    shear_diagonal = np.array((
        0.85 * shear_modulus * area,
        0.85 * shear_modulus * area,
        young * area,
    ))
    curvature_diagonal = np.array((
        young * moments[0],
        young * moments[1],
        shear_modulus * sum(moments),
    ))
    shear_correlation = np.array((
        (1.0, 0.06, -0.025),
        (0.06, 1.0, 0.04),
        (-0.025, 0.04, 1.0),
    ))
    curvature_correlation = np.array((
        (1.0, 0.05, 0.02),
        (0.05, 1.0, -0.035),
        (0.02, -0.035, 1.0),
    ))
    shear_scale = np.sqrt(shear_diagonal)
    curvature_scale = np.sqrt(curvature_diagonal)
    shear_stiffness = (
        shear_scale[:, None] * shear_correlation * shear_scale[None, :]
    )
    curvature_stiffness = (
        curvature_scale[:, None] * curvature_correlation * curvature_scale[None, :]
    )
    rod = DiscreteCosseratRod(
        rest_positions,
        rest_rotations,
        shear_stiffness=shear_stiffness,
        curvature_stiffness=curvature_stiffness,
    )

    density_nodes = density * (1.0 + density_gradient * (2.0 * parameter - 1.0))
    mass = lumped_mass_properties_variable_density(
        rod,
        nodal_density=density_nodes,
        cross_section_area=area,
        second_moments=moments,
    )
    positions = rest_positions + rng.normal(scale=2.0e-4, size=rest_positions.shape)
    positions[0] = rest_positions[0]
    rotations = np.stack([
        so3_exp(rng.normal(scale=0.008, size=3)) @ rest_rotations[index]
        for index in range(node_count)
    ])
    rotations[0] = rest_rotations[0]
    linear_velocity = rng.normal(scale=0.006, size=rest_positions.shape)
    angular_velocity = rng.normal(scale=0.01, size=rest_positions.shape)
    linear_velocity[0] = 0.0
    angular_velocity[0] = 0.0
    state = RodDynamicState(
        positions, rotations, linear_velocity, angular_velocity, 0.0
    )
    options = ImplicitEulerOptions(
        mass_damping=0.04,
        stiffness_damping=0.0015,
        relative_tolerance=1e-10,
        fixed_nodes=(0,),
    )
    external_force = np.zeros((node_count, 6), dtype=np.float64)
    external_force[:, :3] = mass.masses[:, None] * np.array((0.0, -9.81, 0.0))
    increment = np.zeros((node_count, 6), dtype=np.float64)
    system = assemble_implicit_euler_newton_system(
        rod, state, mass, dt,
        external_force=external_force,
        options=options,
        increment=increment,
    )
    diagonal = np.asarray(system["diagonal"], dtype=np.float64)
    lower = np.asarray(system["lower"], dtype=np.float64)
    rhs = np.asarray(system["rhs"], dtype=np.float64).reshape(-1)
    block_count = len(diagonal)
    dense = np.zeros((6 * block_count, 6 * block_count), dtype=np.float64)
    for index in range(block_count):
        current = slice(6 * index, 6 * (index + 1))
        dense[current, current] = diagonal[index]
        if index + 1 < block_count:
            following = slice(6 * (index + 1), 6 * (index + 2))
            dense[following, current] = lower[index]
            dense[current, following] = lower[index].T
    try:
        np.linalg.cholesky(dense)
        reference = np.linalg.solve(dense, rhs)
    except np.linalg.LinAlgError as error:
        raise AssertionError("coupled variable-density Newton matrix is not SPD") from error
    residual = dense @ reference - rhs
    relative_residual = float(
        np.linalg.norm(residual) / max(np.linalg.norm(rhs), 1e-30)
    )
    if not np.isfinite(relative_residual) or relative_residual > 2e-11:
        raise AssertionError("coupled variable-density dense reference residual exceeded tolerance")
    return {
        "block_size": 6,
        "block_count": block_count,
        "diagonal_blocks": diagonal,
        "lower_blocks": lower,
        "rhs": rhs,
        "reference_solution": reference,
        "relative_residual": relative_residual,
        "dt": dt,
        "node_count": node_count,
        "seed": seed,
        "max_iterations": options.max_iterations,
        "max_line_search_iterations": options.max_line_search_iterations,
        "relative_tolerance": options.relative_tolerance,
        "absolute_tolerance": options.absolute_tolerance,
        "armijo": options.armijo,
        "backtracking": options.backtracking,
        "mass_damping": options.mass_damping,
        "stiffness_damping": options.stiffness_damping,
        "rotation_chart_limit": options.rotation_chart_limit,
        "rotation_length_scale": -1.0,
        "fixed_nodes": np.asarray(options.fixed_nodes, dtype=np.int64),
        "rest_positions": rod.rest_positions,
        "rest_rotations": rod.rest_rotations,
        "rest_lengths": rod.rest_lengths,
        "rest_shear": rod.rest_shear,
        "rest_relative_rotations": rod.rest_relative_rotations,
        "shear_stiffness": rod.shear_stiffness,
        "curvature_stiffness": rod.curvature_stiffness,
        "masses": mass.masses,
        "body_rotational_inertia": mass.body_rotational_inertia,
        "positions": state.positions,
        "rotations": state.rotations,
        "linear_velocities": state.linear_velocities,
        "angular_velocities": state.angular_velocities,
        "external_force": external_force,
        "increment": increment,
    }


def build_interior_fixed_node_system() -> dict[str, np.ndarray | int | float]:
    system = build_coupled_variable_density_system(
        node_count=9,
        dt=1.0 / 300.0,
        seed=1747,
        winding=0.65,
        twist_rate=-0.8,
        density_gradient=0.3,
    )
    fixed_node = int(system["node_count"]) // 2
    system["linear_velocities"][fixed_node] = 0.0
    system["angular_velocities"][fixed_node] = 0.0
    fixed_nodes = (0, fixed_node)
    system["fixed_nodes"] = np.asarray(fixed_nodes, dtype=np.int64)

    rod = DiscreteCosseratRod(
        np.asarray(system["rest_positions"]),
        np.asarray(system["rest_rotations"]),
        shear_stiffness=np.asarray(system["shear_stiffness"]),
        curvature_stiffness=np.asarray(system["curvature_stiffness"]),
    )
    mass = RodMassProperties(
        np.asarray(system["masses"]),
        np.asarray(system["body_rotational_inertia"]),
    )
    state = RodDynamicState(
        np.asarray(system["positions"]),
        np.asarray(system["rotations"]),
        np.asarray(system["linear_velocities"]),
        np.asarray(system["angular_velocities"]),
        0.0,
    )
    options = ImplicitEulerOptions(
        max_iterations=int(system["max_iterations"]),
        max_line_search_iterations=int(system["max_line_search_iterations"]),
        relative_tolerance=float(system["relative_tolerance"]),
        absolute_tolerance=float(system["absolute_tolerance"]),
        armijo=float(system["armijo"]),
        backtracking=float(system["backtracking"]),
        mass_damping=float(system["mass_damping"]),
        stiffness_damping=float(system["stiffness_damping"]),
        rotation_chart_limit=float(system["rotation_chart_limit"]),
        fixed_nodes=fixed_nodes,
    )
    assembled = assemble_implicit_euler_newton_system(
        rod,
        state,
        mass,
        float(system["dt"]),
        external_force=np.asarray(system["external_force"]),
        options=options,
        increment=np.zeros((len(state.positions), 6), dtype=np.float64),
    )
    diagonal = np.asarray(assembled["diagonal"], dtype=np.float64)
    lower = np.asarray(assembled["lower"], dtype=np.float64)
    rhs = np.asarray(assembled["rhs"], dtype=np.float64).reshape(-1)
    block_count = len(diagonal)
    dense = np.zeros((6 * block_count, 6 * block_count), dtype=np.float64)
    for index in range(block_count):
        current = slice(6 * index, 6 * (index + 1))
        dense[current, current] = diagonal[index]
        if index + 1 < block_count:
            following = slice(6 * (index + 1), 6 * (index + 2))
            dense[following, current] = lower[index]
            dense[current, following] = lower[index].T
    try:
        np.linalg.cholesky(dense)
        reference = np.linalg.solve(dense, rhs)
    except np.linalg.LinAlgError as error:
        raise AssertionError("interior-fixed-node Newton matrix is not SPD") from error
    residual = dense @ reference - rhs
    relative_residual = float(
        np.linalg.norm(residual) / max(np.linalg.norm(rhs), 1e-30)
    )
    if not np.isfinite(relative_residual) or relative_residual > 2e-11:
        raise AssertionError("interior-fixed-node dense reference residual exceeded tolerance")

    free_nodes = np.asarray(assembled["free_nodes"], dtype=np.int64)
    split = int(np.flatnonzero(free_nodes > fixed_node)[0])
    if np.any(lower[split - 1] != 0.0):
        raise AssertionError("interior fixed node did not disconnect the reduced path")
    if np.array_equal(state.positions[fixed_node], rod.rest_positions[fixed_node]):
        raise AssertionError("interior fixed-node fixture must anchor a deformed configuration")
    system.update({
        "block_size": 6,
        "block_count": block_count,
        "diagonal_blocks": diagonal,
        "lower_blocks": lower,
        "rhs": rhs,
        "reference_solution": reference,
        "relative_residual": relative_residual,
        "residual_scale": float(assembled["scale"]),
        "fixed_nodes": np.asarray(fixed_nodes, dtype=np.int64),
    })
    return system


def build_foundation_reference_system() -> dict[str, np.ndarray | int | float]:
    node_count = 33
    dt = 1.0 / 240.0
    rod, mass, state = _build_case(node_count)
    options = ImplicitEulerOptions(
        max_iterations=35,
        relative_tolerance=2e-9,
        absolute_tolerance=1e-14,
        mass_damping=0.03,
        stiffness_damping=0.001,
        fixed_nodes=(0,),
    )
    gravity = np.array((0.0, -9.81, 0.0))
    external_force = np.zeros((node_count, 6), dtype=np.float64)
    external_force[:, :3] = mass.masses[:, None] * gravity
    increment = np.zeros((node_count, 6), dtype=np.float64)
    newton_system = assemble_implicit_euler_newton_system(
        rod, state, mass, dt,
        external_force=external_force,
        options=options,
        increment=increment,
    )
    diagonal = np.asarray(newton_system["diagonal"], dtype=np.float64)
    lower = np.asarray(newton_system["lower"], dtype=np.float64)
    rhs = np.asarray(newton_system["rhs"], dtype=np.float64).reshape(-1)
    block_count = len(diagonal)
    dense = np.zeros((6 * block_count, 6 * block_count), dtype=np.float64)
    for index in range(block_count):
        current = slice(6 * index, 6 * (index + 1))
        dense[current, current] = diagonal[index]
        if index + 1 < block_count:
            following = slice(6 * (index + 1), 6 * (index + 2))
            dense[following, current] = lower[index]
            dense[current, following] = lower[index].T
    try:
        np.linalg.cholesky(dense)
        reference_solution = np.linalg.solve(dense, rhs)
    except np.linalg.LinAlgError as error:
        raise AssertionError("foundation reference Newton matrix is not SPD") from error
    dense_residual = dense @ reference_solution - rhs
    relative_residual = float(
        np.linalg.norm(dense_residual) / max(np.linalg.norm(rhs), 1e-30)
    )
    if not np.isfinite(relative_residual) or relative_residual > 2e-11:
        raise AssertionError("foundation reference dense solve residual exceeded tolerance")
    return {
        "block_size": 6,
        "block_count": block_count,
        "diagonal_blocks": diagonal,
        "lower_blocks": lower,
        "rhs": rhs,
        "reference_solution": reference_solution,
        "relative_residual": relative_residual,
        "node_count": node_count,
        "dt": dt,
        "max_iterations": options.max_iterations,
        "max_line_search_iterations": options.max_line_search_iterations,
        "relative_tolerance": options.relative_tolerance,
        "absolute_tolerance": options.absolute_tolerance,
        "armijo": options.armijo,
        "backtracking": options.backtracking,
        "mass_damping": options.mass_damping,
        "stiffness_damping": options.stiffness_damping,
        "rotation_chart_limit": options.rotation_chart_limit,
        "rotation_length_scale": -1.0,
        "fixed_nodes": np.asarray(options.fixed_nodes, dtype=np.int64),
        "rest_positions": rod.rest_positions,
        "rest_rotations": rod.rest_rotations,
        "rest_lengths": rod.rest_lengths,
        "rest_shear": rod.rest_shear,
        "rest_relative_rotations": rod.rest_relative_rotations,
        "shear_stiffness": rod.shear_stiffness,
        "curvature_stiffness": rod.curvature_stiffness,
        "masses": mass.masses,
        "body_rotational_inertia": mass.body_rotational_inertia,
        "positions": state.positions,
        "rotations": state.rotations,
        "linear_velocities": state.linear_velocities,
        "angular_velocities": state.angular_velocities,
        "external_force": external_force,
        "increment": increment,
    }


def write_system(path: Path, system: dict[str, np.ndarray | int | float]) -> None:
    diagonal = np.asarray(system["diagonal_blocks"], dtype=np.float64)
    lower = np.asarray(system["lower_blocks"], dtype=np.float64)
    rhs = np.asarray(system["rhs"], dtype=np.float64)
    reference = np.asarray(system["reference_solution"], dtype=np.float64)
    block_size = int(system["block_size"])
    block_count = int(system["block_count"])
    with path.open("w", encoding="utf-8") as stream:
        stream.write("MORPHO_COSSERAT_BLOCK_SYSTEM 1\n")
        stream.write(f"{block_size} {block_count}\n")
        for block in diagonal:
            stream.write(" ".join(f"{value:.17e}" for value in block.reshape(-1)) + "\n")
        for block in lower:
            stream.write(" ".join(f"{value:.17e}" for value in block.reshape(-1)) + "\n")
        stream.write(" ".join(f"{value:.17e}" for value in rhs) + "\n")
        stream.write(" ".join(f"{value:.17e}" for value in reference) + "\n")


def write_native_input(path: Path, system: dict[str, np.ndarray | int | float]) -> None:
    node_count = int(system["node_count"])
    fixed_nodes = np.asarray(system["fixed_nodes"], dtype=np.int64)
    arrays = (
        "rest_positions",
        "rest_rotations",
        "rest_lengths",
        "rest_shear",
        "rest_relative_rotations",
        "shear_stiffness",
        "curvature_stiffness",
        "masses",
        "body_rotational_inertia",
        "positions",
        "rotations",
        "linear_velocities",
        "angular_velocities",
        "external_force",
        "increment",
    )
    with path.open("w", encoding="utf-8") as stream:
        stream.write("MORPHO_COSSERAT_NATIVE_INPUT 1\n")
        stream.write(
            f"{node_count} {float(system['dt']):.17e} "
            f"{int(system['max_iterations'])} {int(system['max_line_search_iterations'])} "
            f"{float(system['relative_tolerance']):.17e} "
            f"{float(system['absolute_tolerance']):.17e} "
            f"{float(system['armijo']):.17e} {float(system['backtracking']):.17e} "
            f"{float(system['mass_damping']):.17e} "
            f"{float(system['stiffness_damping']):.17e} "
            f"{float(system['rotation_chart_limit']):.17e} "
            f"{float(system['rotation_length_scale']):.17e}\n"
        )
        stream.write(f"{len(fixed_nodes)}\n")
        stream.write(" ".join(str(int(value)) for value in fixed_nodes) + "\n")
        for name in arrays:
            values = np.asarray(system[name], dtype=np.float64).reshape(-1)
            stream.write(" ".join(f"{value:.17e}" for value in values) + "\n")


def write_trajectory(
    path: Path,
    system: dict[str, np.ndarray | int | float],
    step_count: int = 3,
) -> None:
    rod = DiscreteCosseratRod(
        np.asarray(system["rest_positions"]),
        np.asarray(system["rest_rotations"]),
        shear_stiffness=np.asarray(system["shear_stiffness"]),
        curvature_stiffness=np.asarray(system["curvature_stiffness"]),
    )
    mass = RodMassProperties(
        np.asarray(system["masses"]),
        np.asarray(system["body_rotational_inertia"]),
    )
    state = RodDynamicState(
        np.asarray(system["positions"]).copy(),
        np.asarray(system["rotations"]).copy(),
        np.asarray(system["linear_velocities"]).copy(),
        np.asarray(system["angular_velocities"]).copy(),
        0.0,
    )
    options = ImplicitEulerOptions(
        mass_damping=float(system["mass_damping"]),
        stiffness_damping=float(system["stiffness_damping"]),
        max_iterations=int(system["max_iterations"]),
        max_line_search_iterations=int(system["max_line_search_iterations"]),
        relative_tolerance=float(system["relative_tolerance"]),
        absolute_tolerance=float(system["absolute_tolerance"]),
        armijo=float(system["armijo"]),
        backtracking=float(system["backtracking"]),
        rotation_chart_limit=float(system["rotation_chart_limit"]),
        fixed_nodes=tuple(int(value) for value in np.asarray(system["fixed_nodes"])),
    )
    force = np.asarray(system["external_force"], dtype=np.float64)
    results = []
    fixed_nodes = np.asarray(system["fixed_nodes"], dtype=np.int64)
    fixed_positions = state.positions[fixed_nodes].copy()
    fixed_rotations = state.rotations[fixed_nodes].copy()
    for _ in range(step_count):
        result = implicit_euler_step(
            rod, state, mass, float(system["dt"]),
            external_force=force, options=options,
        )
        if not result.success:
            raise AssertionError(
                f"Python trajectory reference failed: {result.diagnostics.status}"
            )
        if (
            not np.array_equal(result.state.positions[fixed_nodes], fixed_positions)
            or not np.array_equal(result.state.rotations[fixed_nodes], fixed_rotations)
            or np.any(result.state.linear_velocities[fixed_nodes] != 0.0)
            or np.any(result.state.angular_velocities[fixed_nodes] != 0.0)
        ):
            raise AssertionError("Python trajectory changed a fixed node")
        state = result.state
        results.append(result)
    with path.open("w", encoding="utf-8") as stream:
        stream.write("MORPHO_COSSERAT_TRAJECTORY 1\n")
        stream.write(f"{step_count}\n")
        for result in results:
            current = result.state
            diagnostics = result.diagnostics
            for array in (
                current.positions, current.rotations, current.linear_velocities,
                current.angular_velocities,
            ):
                values = np.asarray(array, dtype=np.float64).reshape(-1)
                stream.write(" ".join(f"{value:.17e}" for value in values) + "\n")
            stream.write(f"{current.time:.17e}\n")
            stream.write(
                f"{diagnostics.iterations} {diagnostics.initial_residual:.17e} "
                f"{diagnostics.final_residual:.17e} "
                f"{diagnostics.final_relative_residual:.17e} "
                f"{diagnostics.maximum_linear_relative_residual:.17e} "
                f"{diagnostics.line_search_trials} "
                f"{diagnostics.elastic_energy_before:.17e} "
                f"{diagnostics.elastic_energy_after:.17e} "
                f"{diagnostics.kinetic_energy_before:.17e} "
                f"{diagnostics.kinetic_energy_after:.17e} "
                f"{diagnostics.damping_dissipation_estimate:.17e} "
                f"{diagnostics.external_work_estimate:.17e} "
                f"{diagnostics.mechanical_energy_change:.17e}\n"
            )


def build_chart_failure_system() -> dict[str, np.ndarray | int | float]:
    system = build_dynamic_system(5, 0.004, 1742)
    rest_positions = np.asarray(system["rest_positions"], dtype=np.float64)
    rest_rotations = np.asarray(system["rest_rotations"], dtype=np.float64)
    positions = rest_positions.copy()
    rotations = rest_rotations.copy()
    linear_velocities = np.zeros_like(positions)
    angular_velocities = np.zeros_like(positions)
    angular_velocities[1, 0] = 100.0
    external_force = np.zeros((len(positions), 6), dtype=np.float64)
    increment = np.zeros((len(positions), 6), dtype=np.float64)

    rod = DiscreteCosseratRod(
        rest_positions,
        rest_rotations,
        shear_stiffness=np.asarray(system["shear_stiffness"]),
        curvature_stiffness=np.asarray(system["curvature_stiffness"]),
    )
    mass = RodMassProperties(
        np.asarray(system["masses"]),
        np.asarray(system["body_rotational_inertia"]),
    )
    state = RodDynamicState(
        positions, rotations, linear_velocities, angular_velocities, 0.0
    )
    options = ImplicitEulerOptions(
        max_line_search_iterations=1,
        mass_damping=float(system["mass_damping"]),
        stiffness_damping=float(system["stiffness_damping"]),
        rotation_chart_limit=1e-4,
        fixed_nodes=(0,),
    )
    newton_system = assemble_implicit_euler_newton_system(
        rod, state, mass, 0.004,
        external_force=external_force,
        options=options,
        increment=increment,
    )
    diagonal = np.asarray(newton_system["diagonal"], dtype=np.float64)
    lower = np.asarray(newton_system["lower"], dtype=np.float64)
    rhs = np.asarray(newton_system["rhs"], dtype=np.float64).reshape(-1)
    block_count = len(diagonal)
    dense = np.zeros((6 * block_count, 6 * block_count), dtype=np.float64)
    for index in range(block_count):
        current = slice(6 * index, 6 * (index + 1))
        dense[current, current] = diagonal[index]
        if index + 1 < block_count:
            following = slice(6 * (index + 1), 6 * (index + 2))
            dense[following, current] = lower[index]
            dense[current, following] = lower[index].T
    try:
        np.linalg.cholesky(dense)
        reference = np.linalg.solve(dense, rhs)
    except np.linalg.LinAlgError as error:
        raise AssertionError("chart-failure Newton matrix is not SPD") from error
    residual = dense @ reference - rhs
    relative_residual = float(
        np.linalg.norm(residual) / max(np.linalg.norm(rhs), 1e-30)
    )
    if not np.isfinite(relative_residual) or relative_residual > 2e-11:
        raise AssertionError("chart-failure Newton reference residual exceeded tolerance")

    system.update({
        "block_size": 6,
        "block_count": block_count,
        "diagonal_blocks": diagonal,
        "lower_blocks": lower,
        "rhs": rhs,
        "reference_solution": reference,
        "relative_residual": relative_residual,
        "dt": 0.004,
        "node_count": len(positions),
        "max_iterations": options.max_iterations,
        "max_line_search_iterations": options.max_line_search_iterations,
        "relative_tolerance": options.relative_tolerance,
        "absolute_tolerance": options.absolute_tolerance,
        "armijo": options.armijo,
        "backtracking": options.backtracking,
        "rotation_chart_limit": options.rotation_chart_limit,
        "rotation_length_scale": -1.0,
        "fixed_nodes": np.asarray(options.fixed_nodes, dtype=np.int64),
        "positions": positions,
        "rotations": rotations,
        "linear_velocities": linear_velocities,
        "angular_velocities": angular_velocities,
        "external_force": external_force,
        "increment": increment,
    })
    return system


def build_iteration_limit_failure_system() -> dict[str, np.ndarray | int | float]:
    system = build_dynamic_system(5, 0.004, 1746)
    system["max_iterations"] = 0
    residual_norm = float(np.linalg.norm(np.asarray(system["rhs"], dtype=np.float64)))
    tolerance = (
        float(system["absolute_tolerance"])
        + float(system["relative_tolerance"]) * float(system["residual_scale"])
    )
    if not np.isfinite(residual_norm) or residual_norm <= tolerance:
        raise AssertionError(
            "iteration-limit fixture must start outside the nonlinear convergence tolerance"
        )
    return system


def write_failure_reference(
    path: Path,
    system: dict[str, np.ndarray | int | float],
    *,
    expected_status: str = "line_search_failed",
) -> None:
    rod = DiscreteCosseratRod(
        np.asarray(system["rest_positions"]),
        np.asarray(system["rest_rotations"]),
        shear_stiffness=np.asarray(system["shear_stiffness"]),
        curvature_stiffness=np.asarray(system["curvature_stiffness"]),
    )
    mass = RodMassProperties(
        np.asarray(system["masses"]),
        np.asarray(system["body_rotational_inertia"]),
    )
    state = RodDynamicState(
        np.asarray(system["positions"]).copy(),
        np.asarray(system["rotations"]).copy(),
        np.asarray(system["linear_velocities"]).copy(),
        np.asarray(system["angular_velocities"]).copy(),
        0.0,
    )
    options = ImplicitEulerOptions(
        max_iterations=int(system["max_iterations"]),
        max_line_search_iterations=int(system["max_line_search_iterations"]),
        relative_tolerance=float(system["relative_tolerance"]),
        absolute_tolerance=float(system["absolute_tolerance"]),
        armijo=float(system["armijo"]),
        backtracking=float(system["backtracking"]),
        mass_damping=float(system["mass_damping"]),
        stiffness_damping=float(system["stiffness_damping"]),
        rotation_chart_limit=float(system["rotation_chart_limit"]),
        fixed_nodes=tuple(int(value) for value in np.asarray(system["fixed_nodes"])),
    )
    result = implicit_euler_step(
        rod,
        state,
        mass,
        float(system["dt"]),
        external_force=np.asarray(system["external_force"], dtype=np.float64),
        options=options,
    )
    if result.success or result.diagnostics.status != expected_status:
        raise AssertionError(
            f"Python failure fixture expected {expected_status}, "
            f"received {result.diagnostics.status}"
        )
    if (
        not np.array_equal(result.state.positions, state.positions)
        or not np.array_equal(result.state.rotations, state.rotations)
        or not np.array_equal(result.state.linear_velocities, state.linear_velocities)
        or not np.array_equal(result.state.angular_velocities, state.angular_velocities)
        or result.state.time != state.time
    ):
        raise AssertionError("Python failed step did not preserve the complete state")
    with path.open("w", encoding="utf-8") as stream:
        stream.write("MORPHO_COSSERAT_FAILURE 1\n")
        stream.write(f"{result.diagnostics.status}\n")


def export_systems(
    node_counts: list[int], dts: list[float], seeds: list[int], output_dir: Path
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for node_count in node_counts:
        for dt in dts:
            for seed in seeds:
                system = build_dynamic_system(node_count, dt, seed)
                path = output_dir / f"cosserat_dynamic_n{node_count}_dt{dt:.8g}_seed{seed}.txt"
                write_system(path, system)
                write_native_input(path.with_suffix(".native"), system)
                trajectory_case = (
                    (node_count == 3 and seed == 1729 and np.isclose(dt, 0.0083333333))
                    or (node_count == 5 and seed == 1730 and np.isclose(dt, 0.0083333333))
                    or (node_count == 8 and seed == 1729 and np.isclose(dt, 0.0166666667))
                )
                if trajectory_case:
                    write_trajectory(path.with_suffix(".trajectory"), system)
                paths.append(path)

    coupled_system = build_coupled_variable_density_system()
    coupled_path = output_dir / "cosserat_coupled_variable_density_n9_dt1_240_seed1741.txt"
    write_system(coupled_path, coupled_system)
    write_native_input(coupled_path.with_suffix(".native"), coupled_system)
    write_trajectory(coupled_path.with_suffix(".trajectory"), coupled_system, step_count=4)
    paths.append(coupled_path)

    high_curvature_system = build_coupled_variable_density_system(
        node_count=7,
        dt=1.0 / 300.0,
        seed=1743,
        winding=1.2,
        twist_rate=-0.55,
        density_gradient=-0.45,
    )
    high_curvature_path = output_dir / "cosserat_coupled_high_curvature_n7_dt1_300_seed1743.txt"
    write_system(high_curvature_path, high_curvature_system)
    write_native_input(high_curvature_path.with_suffix(".native"), high_curvature_system)
    write_trajectory(
        high_curvature_path.with_suffix(".trajectory"),
        high_curvature_system,
        step_count=4,
    )
    paths.append(high_curvature_path)

    straight_system = build_coupled_variable_density_system(
        node_count=7,
        dt=1.0 / 300.0,
        seed=1744,
        winding=0.0,
        twist_rate=0.0,
        density_gradient=0.0,
    )
    straight_path = output_dir / "cosserat_coupled_straight_n7_dt1_300_seed1744.txt"
    write_system(straight_path, straight_system)
    write_native_input(straight_path.with_suffix(".native"), straight_system)
    write_trajectory(straight_path.with_suffix(".trajectory"), straight_system, step_count=4)
    paths.append(straight_path)

    twisted_system = build_coupled_variable_density_system(
        node_count=8,
        dt=1.0 / 360.0,
        seed=1745,
        winding=0.25,
        twist_rate=1.1,
        density_gradient=0.45,
    )
    twisted_path = output_dir / "cosserat_coupled_twisted_rest_n8_dt1_360_seed1745.txt"
    write_system(twisted_path, twisted_system)
    write_native_input(twisted_path.with_suffix(".native"), twisted_system)
    write_trajectory(twisted_path.with_suffix(".trajectory"), twisted_system, step_count=4)
    paths.append(twisted_path)

    interior_fixed_system = build_interior_fixed_node_system()
    interior_fixed_path = output_dir / "cosserat_interior_fixed_node_n9_dt1_300_seed1747.txt"
    write_system(interior_fixed_path, interior_fixed_system)
    write_native_input(interior_fixed_path.with_suffix(".native"), interior_fixed_system)
    write_trajectory(
        interior_fixed_path.with_suffix(".trajectory"),
        interior_fixed_system,
        step_count=4,
    )
    paths.append(interior_fixed_path)

    failure_system = build_chart_failure_system()
    failure_path = output_dir / "cosserat_chart_failure_n5_dt0_004_seed1742.txt"
    write_system(failure_path, failure_system)
    write_native_input(failure_path.with_suffix(".native"), failure_system)
    write_failure_reference(failure_path.with_suffix(".failure"), failure_system)
    paths.append(failure_path)

    iteration_limit_system = build_iteration_limit_failure_system()
    iteration_limit_path = output_dir / "cosserat_iteration_limit_n5_dt0_004_seed1746.txt"
    write_system(iteration_limit_path, iteration_limit_system)
    write_native_input(iteration_limit_path.with_suffix(".native"), iteration_limit_system)
    write_failure_reference(
        iteration_limit_path.with_suffix(".failure"),
        iteration_limit_system,
        expected_status="nonlinear_iteration_limit",
    )
    paths.append(iteration_limit_path)

    reference_system = build_foundation_reference_system()
    reference_path = output_dir / "cosserat_foundation_n33_dt1_240.txt"
    write_system(reference_path, reference_system)
    write_native_input(reference_path.with_suffix(".native"), reference_system)
    write_trajectory(reference_path.with_suffix(".trajectory"), reference_system, step_count=8)
    paths.append(reference_path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export implicit Cosserat Newton systems for native C++ LDLT verification."
    )
    parser.add_argument("--nodes", type=int, nargs="+", default=[3, 5, 8])
    parser.add_argument("--dts", type=float, nargs="+", default=[1.0 / 120.0, 1.0 / 60.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729, 1730])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = export_systems(args.nodes, args.dts, args.seeds, args.output_dir)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
