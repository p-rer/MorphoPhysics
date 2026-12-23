from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from decimal import Decimal, localcontext

import numpy as np

from experiments.strand_dynamics.cosserat_analytic import (
    analytic_energy_gradient,
    gauss_newton_element_hessians,
)
from experiments.strand_dynamics.cosserat_objective_reference import (
    DECIMAL_REFERENCE_PRECISION,
    decimal_block_objective_reference,
)
from experiments.strand_dynamics.cosserat_rod import (
    DiscreteCosseratRod,
    _skew,
    so3_exp,
)


@dataclass(frozen=True)
class RodMassProperties:
    masses: np.ndarray
    body_rotational_inertia: np.ndarray

    def validated(self, node_count: int) -> "RodMassProperties":
        masses = np.asarray(self.masses, dtype=np.float64)
        inertia = np.asarray(self.body_rotational_inertia, dtype=np.float64)
        if masses.shape != (node_count,) or not np.all(np.isfinite(masses)):
            raise ValueError("masses must be finite and have one value per node")
        if np.any(masses <= 0.0):
            raise ValueError("all nodal masses must be strictly positive")
        if inertia.shape != (node_count, 3, 3) or not np.all(np.isfinite(inertia)):
            raise ValueError("body_rotational_inertia must have shape (n, 3, 3) and be finite")
        for index, matrix in enumerate(inertia):
            if not np.allclose(matrix, matrix.T, atol=1e-12, rtol=1e-12):
                raise ValueError(f"rotational inertia at node {index} must be symmetric")
            try:
                np.linalg.cholesky(matrix)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    f"rotational inertia at node {index} must be positive definite"
                ) from error
        return RodMassProperties(masses.copy(), inertia.copy())


@dataclass(frozen=True)
class RodDynamicState:
    positions: np.ndarray
    rotations: np.ndarray
    linear_velocities: np.ndarray
    angular_velocities: np.ndarray
    time: float = 0.0

    def copy(self) -> "RodDynamicState":
        return RodDynamicState(
            np.asarray(self.positions, dtype=np.float64).copy(),
            np.asarray(self.rotations, dtype=np.float64).copy(),
            np.asarray(self.linear_velocities, dtype=np.float64).copy(),
            np.asarray(self.angular_velocities, dtype=np.float64).copy(),
            float(self.time),
        )


@dataclass(frozen=True)
class ImplicitEulerOptions:
    max_iterations: int = 30
    relative_tolerance: float = 1e-9
    absolute_tolerance: float = 1e-11
    armijo: float = 1e-4
    backtracking: float = 0.5
    max_line_search_iterations: int = 24
    mass_damping: float = 0.0
    stiffness_damping: float = 0.0
    rotation_chart_limit: float = math.pi - 1e-5
    rotation_length_scale: float | None = None
    fixed_nodes: tuple[int, ...] = ()

    def validate(self) -> None:
        if self.max_iterations < 0 or self.max_line_search_iterations < 1:
            raise ValueError("iteration limits must be non-negative (line search at least one)")
        if any(not isinstance(node, int) or isinstance(node, bool) or node < 0
               for node in self.fixed_nodes):
            raise ValueError("fixed_nodes must contain non-negative integer indices")
        if len(set(self.fixed_nodes)) != len(self.fixed_nodes):
            raise ValueError("fixed_nodes must not contain duplicate indices")
        scalars = (
            self.relative_tolerance,
            self.absolute_tolerance,
            self.armijo,
            self.backtracking,
            self.mass_damping,
            self.stiffness_damping,
            self.rotation_chart_limit,
        )
        if not all(np.isfinite(value) for value in scalars):
            raise ValueError("solver options must be finite")
        if self.relative_tolerance < 0.0 or self.absolute_tolerance < 0.0:
            raise ValueError("residual tolerances must be non-negative")
        if not 0.0 < self.armijo < 0.5:
            raise ValueError("armijo must lie in (0, 0.5)")
        if not 0.0 < self.backtracking < 1.0:
            raise ValueError("backtracking must lie in (0, 1)")
        if self.mass_damping < 0.0 or self.stiffness_damping < 0.0:
            raise ValueError("Rayleigh damping coefficients must be non-negative")
        if not 0.0 < self.rotation_chart_limit < math.pi:
            raise ValueError("rotation_chart_limit must lie in (0, pi)")
        if self.rotation_length_scale is not None and (
            not np.isfinite(self.rotation_length_scale) or self.rotation_length_scale <= 0.0
        ):
            raise ValueError("rotation_length_scale must be finite and positive when supplied")


@dataclass(frozen=True)
class BlockSolveResult:
    solution: np.ndarray
    relative_residual: float


@dataclass(frozen=True)
class StepDiagnostics:
    status: str
    iterations: int
    initial_residual: float
    final_residual: float
    final_relative_residual: float
    maximum_linear_relative_residual: float
    line_search_trials: int
    elastic_energy_before: float
    elastic_energy_after: float
    kinetic_energy_before: float
    kinetic_energy_after: float
    damping_dissipation_estimate: float
    external_work_estimate: float
    mechanical_energy_change: float
    iteration_history: tuple[dict[str, float | int | str | bool | None], ...] = ()


@dataclass(frozen=True)
class RodStepResult:
    success: bool
    state: RodDynamicState
    diagnostics: StepDiagnostics


def lumped_mass_properties(
    rod: DiscreteCosseratRod,
    *,
    density: float,
    cross_section_area: float,
    second_moments: tuple[float, float],
) -> RodMassProperties:
    """Lump line mass and sectional rotary inertia with nodal dual lengths.

    second_moments contains the two principal area moments I1 and I2 (m^4).
    The polar area moment is I1 + I2. This is a one-dimensional Cosserat
    quadrature model; it does not include cross-section warping or shear
    correction beyond the supplied constitutive shear stiffness.
    """
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("density must be finite and positive")
    if not np.isfinite(cross_section_area) or cross_section_area <= 0.0:
        raise ValueError("cross_section_area must be finite and positive")
    moments = np.asarray(second_moments, dtype=np.float64)
    if moments.shape != (2,) or not np.all(np.isfinite(moments)) or np.any(moments <= 0.0):
        raise ValueError("second_moments must contain two finite positive area moments")

    lengths = np.asarray(rod.rest_lengths, dtype=np.float64)
    dual_lengths = np.zeros(len(rod.rest_positions), dtype=np.float64)
    dual_lengths[:-1] += 0.5 * lengths
    dual_lengths[1:] += 0.5 * lengths
    masses = density * cross_section_area * dual_lengths
    sectional = density * np.array((moments[0], moments[1], moments.sum()))
    inertia = np.zeros((len(dual_lengths), 3, 3), dtype=np.float64)
    for node, dual_length in enumerate(dual_lengths):
        inertia[node] = np.diag(sectional * dual_length)
    return RodMassProperties(masses, inertia).validated(len(dual_lengths))


def lumped_mass_properties_variable_density(
    rod: DiscreteCosseratRod,
    *,
    nodal_density: np.ndarray,
    cross_section_area: float,
    second_moments: tuple[float, float],
) -> RodMassProperties:
    """Row-sum lumped mass and sectional inertia for linearly interpolated density.

    Density is linearly interpolated between adjacent nodes. Each element's
    nodal contributions integrate rho(s) times the linear shape functions,
    preserving the element's exact mass for a linear density field.
    """
    density_values = np.asarray(nodal_density, dtype=np.float64)
    node_count = len(rod.rest_positions)
    if density_values.shape != (node_count,) or not np.all(np.isfinite(density_values)):
        raise ValueError("nodal_density must be finite with one value per rod node")
    if np.any(density_values <= 0.0):
        raise ValueError("nodal_density must be strictly positive")
    if not np.isfinite(cross_section_area) or cross_section_area <= 0.0:
        raise ValueError("cross_section_area must be finite and positive")
    moments = np.asarray(second_moments, dtype=np.float64)
    if moments.shape != (2,) or not np.all(np.isfinite(moments)) or np.any(moments <= 0.0):
        raise ValueError("second_moments must contain two finite positive area moments")

    sectional_moments = np.array((moments[0], moments[1], moments.sum()))
    masses = np.zeros(node_count, dtype=np.float64)
    inertia = np.zeros((node_count, 3, 3), dtype=np.float64)
    for edge, length in enumerate(rod.rest_lengths):
        rho_left = density_values[edge]
        rho_right = density_values[edge + 1]
        left_weight = length * (rho_left / 3.0 + rho_right / 6.0)
        right_weight = length * (rho_left / 6.0 + rho_right / 3.0)
        masses[edge] += cross_section_area * left_weight
        masses[edge + 1] += cross_section_area * right_weight
        inertia[edge] += np.diag(sectional_moments * left_weight)
        inertia[edge + 1] += np.diag(sectional_moments * right_weight)
    return RodMassProperties(masses, inertia).validated(node_count)


def circular_section_properties(radius: float) -> tuple[float, tuple[float, float]]:
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius must be finite and positive")
    area = math.pi * radius**2
    moment = math.pi * radius**4 / 4.0
    return area, (moment, moment)


def so3_left_jacobian(rotation_vector: np.ndarray) -> np.ndarray:
    """Map a coordinate increment dphi to the left-trivialized rotation increment."""
    phi = np.asarray(rotation_vector, dtype=np.float64)
    if phi.shape != (3,) or not np.all(np.isfinite(phi)):
        raise ValueError("rotation_vector must be a finite 3D vector")
    angle = float(np.linalg.norm(phi))
    cross = _skew(phi)
    angle_squared = angle * angle
    if angle < 1e-3:
        first = 0.5 - angle_squared / 24.0 + angle_squared**2 / 720.0
        second = 1.0 / 6.0 - angle_squared / 120.0 + angle_squared**2 / 5040.0
    else:
        first = (1.0 - math.cos(angle)) / angle_squared
        second = (angle - math.sin(angle)) / (angle**3)
    return np.eye(3) + first * cross + second * (cross @ cross)


def _validate_state(rod: DiscreteCosseratRod, state: RodDynamicState) -> RodDynamicState:
    result = state.copy()
    count = len(rod.rest_positions)
    if result.positions.shape != (count, 3) or not np.all(np.isfinite(result.positions)):
        raise ValueError("state positions must be finite and match the rod node count")
    if result.linear_velocities.shape != (count, 3) or not np.all(np.isfinite(result.linear_velocities)):
        raise ValueError("linear velocities must be finite and match the rod node count")
    if result.angular_velocities.shape != (count, 3) or not np.all(np.isfinite(result.angular_velocities)):
        raise ValueError("angular velocities must be finite and match the rod node count")
    if not np.isfinite(result.time):
        raise ValueError("state time must be finite")
    rod.segment_strains(result.positions, result.rotations)
    return result


def _configuration_from_increment(
    rod: DiscreteCosseratRod,
    state: RodDynamicState,
    increment: np.ndarray,
    chart_limit: float,
) -> tuple[np.ndarray, np.ndarray]:
    delta = np.asarray(increment, dtype=np.float64)
    count = len(rod.rest_positions)
    if delta.shape != (count, 6) or not np.all(np.isfinite(delta)):
        raise ValueError("increment must be finite with shape (node_count, 6)")
    angles = np.linalg.norm(delta[:, 3:], axis=1)
    if np.any(angles >= chart_limit):
        raise ValueError("rotation increment approaches the SO(3) chart boundary")
    positions = state.positions + delta[:, :3]
    rotations = np.stack([
        so3_exp(delta[index, 3:]) @ state.rotations[index]
        for index in range(count)
    ])
    rod.segment_strains(positions, rotations)
    return positions, rotations


def _chart_maps(increment: np.ndarray) -> np.ndarray:
    count = len(increment)
    maps = np.broadcast_to(np.eye(6), (count, 6, 6)).copy()
    for node in range(count):
        maps[node, 3:, 3:] = so3_left_jacobian(increment[node, 3:])
    return maps


def _assemble_gauss_newton_bands(
    rod: DiscreteCosseratRod,
    positions: np.ndarray,
    rotations: np.ndarray,
    increment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble chart-coordinate gradient and 6x6 path-Hessian bands."""
    count = len(rod.rest_positions)
    gradient_world = analytic_energy_gradient(rod, positions, rotations)
    element_hessians = gauss_newton_element_hessians(rod, positions, rotations)
    maps = _chart_maps(increment)
    diagonal = np.zeros((count, 6, 6), dtype=np.float64)
    lower = np.zeros((count - 1, 6, 6), dtype=np.float64)
    gradient = np.einsum("nji,nj->ni", maps, gradient_world)
    for edge, element in enumerate(element_hessians):
        left = maps[edge]
        right = maps[edge + 1]
        diagonal[edge] += left.T @ element[:6, :6] @ left
        lower[edge] += right.T @ element[6:, :6] @ left
        diagonal[edge + 1] += right.T @ element[6:, 6:] @ right
    return diagonal, lower, gradient


def block_tridiagonal_matvec(
    diagonal: np.ndarray,
    lower: np.ndarray,
    vector: np.ndarray,
) -> np.ndarray:
    diag = np.asarray(diagonal, dtype=np.float64)
    off = np.asarray(lower, dtype=np.float64)
    values = np.asarray(vector, dtype=np.float64)
    if diag.ndim != 3 or diag.shape[1] != diag.shape[2] or diag.shape[0] < 1:
        raise ValueError("diagonal must have shape (n, b, b), n >= 1")
    count, block_size, _ = diag.shape
    if off.shape != (count - 1, block_size, block_size):
        raise ValueError("lower blocks have an incompatible shape")
    if values.shape not in ((count, block_size), (count * block_size,)):
        raise ValueError("vector has an incompatible shape")
    if not np.all(np.isfinite(diag)) or not np.all(np.isfinite(off)) or not np.all(np.isfinite(values)):
        raise ValueError("block matrix and vector must be finite")
    shaped = values.reshape(count, block_size)
    result = np.einsum("nij,nj->ni", diag, shaped)
    if count > 1:
        result[1:] += np.einsum("nij,nj->ni", off, shaped[:-1])
        result[:-1] += np.einsum("nji,nj->ni", off, shaped[1:])
    return result.reshape(values.shape)


def _block_tridiagonal_spectral_condition(
    diagonal: np.ndarray,
    lower: np.ndarray,
) -> tuple[float, float, float | None]:
    diag = np.asarray(diagonal, dtype=np.float64)
    off = np.asarray(lower, dtype=np.float64)
    if diag.ndim != 3 or diag.shape[1] != diag.shape[2] or diag.shape[0] < 1:
        raise ValueError("diagonal must have shape (n, b, b), n >= 1")
    count, block_size, _ = diag.shape
    if off.shape != (count - 1, block_size, block_size):
        raise ValueError("lower blocks have an incompatible shape")
    if not np.all(np.isfinite(diag)) or not np.all(np.isfinite(off)):
        raise ValueError("block matrix must be finite")

    dense = np.zeros((count * block_size, count * block_size), dtype=np.float64)
    for index in range(count):
        block = slice(index * block_size, (index + 1) * block_size)
        dense[block, block] = diag[index]
        if index + 1 < count:
            adjacent = slice((index + 1) * block_size, (index + 2) * block_size)
            dense[adjacent, block] = off[index]
            dense[block, adjacent] = off[index].T
    matrix_scale = max(float(np.linalg.norm(dense, ord=np.inf)), np.finfo(np.float64).tiny)
    asymmetry = float(np.linalg.norm(dense - dense.T, ord=np.inf))
    if asymmetry > 1e-10 * matrix_scale:
        raise ValueError("block-tridiagonal matrix is not symmetric")
    eigenvalues = np.linalg.eigvalsh(dense)
    if not np.all(np.isfinite(eigenvalues)):
        raise FloatingPointError("non-finite block-system eigenvalue")
    minimum = float(eigenvalues[0])
    maximum = float(eigenvalues[-1])
    condition = maximum / minimum if minimum > 0.0 else None
    return minimum, maximum, condition


def solve_block_tridiagonal_spd(
    diagonal: np.ndarray,
    lower: np.ndarray,
    rhs: np.ndarray,
    *,
    symmetry_tolerance: float = 1e-10,
) -> BlockSolveResult:
    """No-pivot block LDLT using Cholesky Schur blocks; no diagonal shifts."""
    diag = np.asarray(diagonal, dtype=np.float64)
    off = np.asarray(lower, dtype=np.float64)
    right_hand_side = np.asarray(rhs, dtype=np.float64)
    if diag.ndim != 3 or diag.shape[1] != diag.shape[2] or diag.shape[0] < 1:
        raise ValueError("diagonal must have shape (n, b, b), n >= 1")
    count, block_size, _ = diag.shape
    if off.shape != (count - 1, block_size, block_size):
        raise ValueError("lower blocks have an incompatible shape")
    if right_hand_side.shape not in ((count, block_size), (count * block_size,)):
        raise ValueError("rhs has an incompatible shape")
    if not np.isfinite(symmetry_tolerance) or symmetry_tolerance < 0.0:
        raise ValueError("symmetry_tolerance must be finite and non-negative")
    if not np.all(np.isfinite(diag)) or not np.all(np.isfinite(off)) or not np.all(np.isfinite(right_hand_side)):
        raise ValueError("block system must be finite")
    for block in diag:
        scale = max(1.0, float(np.max(np.abs(block))))
        if float(np.max(np.abs(block - block.T))) > symmetry_tolerance * scale:
            raise ValueError("diagonal blocks must be symmetric")

    rhs_shape = right_hand_side.shape
    rhs_blocks = right_hand_side.reshape(count, block_size)
    symmetric_diagonal = 0.5 * (
        diag + np.swapaxes(diag, 1, 2)
    )
    schur = np.empty_like(diag)
    cholesky = np.empty_like(diag)
    multipliers = np.empty_like(off)
    schur[0] = symmetric_diagonal[0]
    try:
        cholesky[0] = np.linalg.cholesky(schur[0])
        for index in range(count - 1):
            # With S = C C^T, W = C^{-1} L^T gives
            # L S^{-1} L^T = W^T W. The Gram form preserves the
            # mathematical symmetry without subtracting two independently
            # rounded products from a nearly singular Schur block.
            whitened_lower = np.linalg.solve(
                cholesky[index], off[index].T
            )
            inverse_action = np.linalg.solve(
                cholesky[index].T, whitened_lower
            )
            multipliers[index] = inverse_action.T
            gram = whitened_lower.T @ whitened_lower
            symmetric_gram = 0.5 * (gram + gram.T)
            next_schur = symmetric_diagonal[index + 1] - symmetric_gram
            scale = max(1.0, float(np.max(np.abs(next_schur))))
            if float(np.max(np.abs(next_schur - next_schur.T))) > symmetry_tolerance * scale:
                raise ValueError("Schur complement lost symmetry beyond tolerance")
            if not np.all(np.isfinite(next_schur)):
                raise FloatingPointError("Schur complement became non-finite")
            schur[index + 1] = next_schur
            cholesky[index + 1] = np.linalg.cholesky(schur[index + 1])
    except np.linalg.LinAlgError as error:
        raise np.linalg.LinAlgError("block LDLT encountered a non-positive Schur pivot") from error

    forward = np.empty_like(rhs_blocks)
    for index in range(count):
        value = rhs_blocks[index].copy()
        if index > 0:
            value -= multipliers[index - 1] @ forward[index - 1]
        forward[index] = value

    diagonal_solution = np.empty_like(rhs_blocks)
    for index in range(count):
        intermediate = np.linalg.solve(cholesky[index], forward[index])
        diagonal_solution[index] = np.linalg.solve(cholesky[index].T, intermediate)

    solution = diagonal_solution.copy()
    for index in range(count - 2, -1, -1):
        solution[index] -= multipliers[index].T @ solution[index + 1]
    if not np.all(np.isfinite(solution)):
        raise FloatingPointError("block LDLT solution became non-finite")

    residual = block_tridiagonal_matvec(diag, off, solution) - rhs_blocks
    denominator = max(float(np.linalg.norm(rhs_blocks)), np.finfo(np.float64).tiny)
    relative_residual = float(np.linalg.norm(residual) / denominator)
    if not np.isfinite(relative_residual):
        raise FloatingPointError("block LDLT true residual became non-finite")
    return BlockSolveResult(solution.reshape(rhs_shape), relative_residual)


def _mass_blocks(
    state: RodDynamicState,
    mass_properties: RodMassProperties,
) -> np.ndarray:
    count = len(mass_properties.masses)
    result = np.zeros((count, 6, 6), dtype=np.float64)
    identity = np.eye(3)
    for node in range(count):
        rotation = state.rotations[node]
        result[node, :3, :3] = mass_properties.masses[node] * identity
        result[node, 3:, 3:] = (
            rotation
            @ mass_properties.body_rotational_inertia[node]
            @ rotation.T
        )
    return result


def _kinetic_energy(
    state: RodDynamicState,
    mass_properties: RodMassProperties,
) -> float:
    rotational = np.einsum(
        "ni,nij,nj->n",
        state.angular_velocities,
        np.stack([
            state.rotations[i] @ mass_properties.body_rotational_inertia[i] @ state.rotations[i].T
            for i in range(len(state.positions))
        ]),
        state.angular_velocities,
    )
    translational = mass_properties.masses * np.einsum(
        "ni,ni->n", state.linear_velocities, state.linear_velocities
    )
    return 0.5 * float(np.sum(translational + rotational))


def _prepare_step_terms(
    rod: DiscreteCosseratRod,
    state: RodDynamicState,
    mass_properties: RodMassProperties,
    dt: float,
    external_force: np.ndarray,
    options: ImplicitEulerOptions,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = len(state.positions)
    mass_diagonal = _mass_blocks(state, mass_properties)
    zero_increment = np.zeros((count, 6), dtype=np.float64)
    reference_positions, reference_rotations = _configuration_from_increment(
        rod, state, zero_increment, options.rotation_chart_limit
    )
    stiffness_diagonal, stiffness_lower, _ = _assemble_gauss_newton_bands(
        rod, reference_positions, reference_rotations, zero_increment
    )
    system_diagonal = (
        (1.0 + dt * options.mass_damping) * mass_diagonal
        + dt * options.stiffness_damping * stiffness_diagonal
    )
    system_lower = dt * options.stiffness_damping * stiffness_lower
    velocity = np.column_stack((state.linear_velocities, state.angular_velocities))
    inertia_momentum = np.einsum("nij,nj->ni", mass_diagonal, dt * velocity)
    rhs_base = inertia_momentum + dt**2 * external_force
    damping_diagonal = (
        options.mass_damping * mass_diagonal
        + options.stiffness_damping * stiffness_diagonal
    )
    damping_lower = options.stiffness_damping * stiffness_lower
    return (
        mass_diagonal,
        system_diagonal,
        system_lower,
        rhs_base,
        damping_diagonal,
        damping_lower,
    )



def _generalized_coordinate_scale(
    rod: DiscreteCosseratRod,
    options: ImplicitEulerOptions,
) -> np.ndarray:
    """Scale rotation coordinates by a characteristic length for unit consistency.

    If no scale is supplied, the total rest length is used. The returned vector
    P maps scaled Newton coordinates z to physical increments delta = P z.
    """
    length = (
        float(options.rotation_length_scale)
        if options.rotation_length_scale is not None
        else float(np.sum(rod.rest_lengths))
    )
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError("rotation coordinate scale must be finite and positive")
    return np.array((1.0, 1.0, 1.0, 1.0 / length, 1.0 / length, 1.0 / length))


def _free_node_indices(options: ImplicitEulerOptions, node_count: int) -> np.ndarray:
    if any(node >= node_count for node in options.fixed_nodes):
        raise ValueError("fixed node index exceeds the rod node count")
    fixed = set(options.fixed_nodes)
    free = np.asarray(
        [node for node in range(node_count) if node not in fixed],
        dtype=np.int64,
    )
    if len(free) == 0:
        raise ValueError("at least one rod node must remain unconstrained")
    return free


def _restrict_path_bands(
    diagonal: np.ndarray,
    lower: np.ndarray,
    free_nodes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a principal path submatrix, retaining zero links across fixed nodes."""
    reduced_diagonal = np.asarray(diagonal, dtype=np.float64)[free_nodes].copy()
    block_size = reduced_diagonal.shape[1]
    reduced_lower = np.zeros(
        (max(0, len(free_nodes) - 1), block_size, block_size),
        dtype=np.float64,
    )
    for index in range(len(free_nodes) - 1):
        left = int(free_nodes[index])
        right = int(free_nodes[index + 1])
        if right == left + 1:
            reduced_lower[index] = lower[left]
    return reduced_diagonal, reduced_lower


def _objective_component_absolute_sums(
    diagonal: np.ndarray,
    lower: np.ndarray,
    increment: np.ndarray,
    rhs_base: np.ndarray,
    dt: float,
    shear_energy_terms: np.ndarray,
    curvature_energy_terms: np.ndarray,
) -> tuple[float, float, float, float]:
    """Return absolute component sums before cancellation in the block matvec."""
    blocks = np.asarray(diagonal, dtype=np.float64)
    off_diagonal = np.asarray(lower, dtype=np.float64)
    delta = np.asarray(increment, dtype=np.float64)
    rhs = np.asarray(rhs_base, dtype=np.float64)
    shear = np.asarray(shear_energy_terms, dtype=np.float64).reshape(-1)
    curvature = np.asarray(curvature_energy_terms, dtype=np.float64).reshape(-1)
    node_count, block_size, _ = blocks.shape

    inertial_rows = []
    for node in range(node_count):
        for row in range(block_size):
            products = [
                abs(float(blocks[node, row, column]))
                * abs(float(delta[node, column]))
                for column in range(block_size)
            ]
            if node > 0:
                products.extend(
                    abs(float(off_diagonal[node - 1, row, column]))
                    * abs(float(delta[node - 1, column]))
                    for column in range(block_size)
                )
            if node + 1 < node_count:
                products.extend(
                    abs(float(off_diagonal[node, column, row]))
                    * abs(float(delta[node + 1, column]))
                    for column in range(block_size)
                )
            inertial_rows.append(
                0.5 * abs(float(delta[node, row])) * math.fsum(products)
            )
    inertial_abs_sum = math.fsum(inertial_rows)
    rhs_abs_sum = math.fsum(
        abs(float(delta[node, component]) * float(rhs[node, component]))
        for node in range(node_count)
        for component in range(block_size)
    )
    elastic_abs_sum = (dt * dt) * math.fsum(
        abs(float(value)) for value in (*shear, *curvature)
    )
    total = math.fsum((inertial_abs_sum, rhs_abs_sum, elastic_abs_sum))
    # The positive-product envelope itself is evaluated in binary64. Inflate
    # it slightly before applying the operation-count gamma estimate.
    if total > 0.0:
        total = math.nextafter(
            total * (1.0 + 2.0 * np.finfo(np.float64).eps),
            math.inf,
        )
    return total, inertial_abs_sum, rhs_abs_sum, elastic_abs_sum


def _objective_evaluation_operation_count(
    node_count: int,
    block_size: int,
    shear_term_count: int,
    curvature_term_count: int,
    element_energy_operation_allowance: int,
) -> tuple[int, int, int, int]:
    """Count block-matvec, dot-product, energy-sum, and combination operations."""
    diagonal_matvec_ops = (
        node_count * block_size * (2 * block_size - 1)
    )
    off_diagonal_matvec_ops = (
        2 * max(node_count - 1, 0) * block_size * (3 * block_size - 1)
    )
    matvec_ops = diagonal_matvec_ops + off_diagonal_matvec_ops
    degree_count = node_count * block_size
    dot_product_ops = 2 * max(2 * degree_count - 1, 0)
    energy_sum_ops = (
        max(shear_term_count - 1, 0)
        + max(curvature_term_count - 1, 0)
        + int(shear_term_count > 0 and curvature_term_count > 0)
    )
    objective_combination_ops = 5
    total = (
        matvec_ops
        + dot_product_ops
        + energy_sum_ops
        + objective_combination_ops
        + element_energy_operation_allowance
    )
    return total, matvec_ops, dot_product_ops, energy_sum_ops


def _assemble_newton_system(
    rod: DiscreteCosseratRod,
    state: RodDynamicState,
    increment: np.ndarray,
    dt: float,
    system_diagonal: np.ndarray,
    system_lower: np.ndarray,
    rhs_base: np.ndarray,
    options: ImplicitEulerOptions,
    free_nodes: np.ndarray,
    *,
    include_decimal_objective_reference: bool = False,
) -> dict[str, np.ndarray | float | int | str | None]:
    fixed_nodes = np.setdiff1d(np.arange(len(state.positions)), free_nodes, assume_unique=True)
    if fixed_nodes.size and not np.allclose(increment[fixed_nodes], 0.0, atol=1e-14, rtol=0.0):
        raise ValueError("fixed-node increments must be zero")
    positions, rotations = _configuration_from_increment(
        rod, state, increment, options.rotation_chart_limit
    )
    stiffness_diagonal, stiffness_lower, gradient = _assemble_gauss_newton_bands(
        rod, positions, rotations, increment
    )
    full_diagonal = system_diagonal + dt**2 * stiffness_diagonal
    full_lower = system_lower + dt**2 * stiffness_lower
    diagonal, lower = _restrict_path_bands(
        full_diagonal, full_lower, free_nodes
    )
    reduced_system_diagonal, reduced_system_lower = _restrict_path_bands(
        system_diagonal, system_lower, free_nodes
    )
    reduced_increment = increment[free_nodes]
    reduced_rhs_base = rhs_base[free_nodes]
    reduced_gradient = gradient[free_nodes]
    inertial_product = block_tridiagonal_matvec(
        reduced_system_diagonal, reduced_system_lower, reduced_increment
    )
    residual_physical = inertial_product - reduced_rhs_base + dt**2 * reduced_gradient
    coordinate_scale = _generalized_coordinate_scale(rod, options)
    residual = residual_physical * coordinate_scale[None, :]
    scaled_rhs_base = reduced_rhs_base * coordinate_scale[None, :]
    scaled_gradient = reduced_gradient * coordinate_scale[None, :]
    scaled_inertial_product = inertial_product * coordinate_scale[None, :]
    diagonal = diagonal * coordinate_scale[None, :, None] * coordinate_scale[None, None, :]
    lower = lower * coordinate_scale[None, :, None] * coordinate_scale[None, None, :]
    segment_energy_terms = rod.segment_energies(positions, rotations)
    shear_energy_terms = np.asarray(segment_energy_terms["shear_stretch"])
    curvature_energy_terms = np.asarray(segment_energy_terms["bend_twist"])
    energy = rod.elastic_energy(positions, rotations)["total"]
    # Preserve the solver's established accumulation order: the fsum values
    # below are diagnostics only and must not perturb merit-function decisions.
    inertial_products = reduced_increment * inertial_product
    rhs_products = reduced_increment * reduced_rhs_base
    inertial_objective_term = 0.5 * float(np.sum(inertial_products))
    rhs_objective_term = -float(np.sum(rhs_products))
    elastic_objective_term = dt**2 * energy
    objective = (
        inertial_objective_term + rhs_objective_term + elastic_objective_term
    )
    # Independent accurate-summation reference for the already evaluated
    # scalar terms. This isolates accumulation error; it does not estimate
    # errors inside the element-energy, matrix-vector, or product evaluations.
    inertial_objective_fsum = 0.5 * math.fsum(
        float(value) for value in inertial_products.ravel()
    )
    rhs_objective_fsum = -math.fsum(
        float(value) for value in rhs_products.ravel()
    )
    elastic_energy_fsum = math.fsum(
        [*(float(value) for value in shear_energy_terms),
         *(float(value) for value in curvature_energy_terms)]
    )
    objective_fsum_reference = math.fsum((
        inertial_objective_fsum,
        rhs_objective_fsum,
        dt**2 * elastic_energy_fsum,
    ))
    objective_accumulation_abs_error = abs(
        objective - objective_fsum_reference
    )
    (
        objective_component_abs_sum,
        objective_inertial_component_abs_sum,
        objective_rhs_component_abs_sum,
        objective_elastic_component_abs_sum,
    ) = _objective_component_absolute_sums(
        reduced_system_diagonal,
        reduced_system_lower,
        reduced_increment,
        reduced_rhs_base,
        dt,
        shear_energy_terms,
        curvature_energy_terms,
    )
    # Retain the prior empirical allowance for per-segment constitutive energy
    # evaluation; the Decimal oracle does not independently reevaluate it.
    element_energy_operation_allowance = 128 * len(rod.rest_lengths)
    (
        objective_operation_count,
        objective_matvec_operation_count,
        objective_dot_operation_count,
        objective_energy_sum_operation_count,
    ) = _objective_evaluation_operation_count(
        len(reduced_increment),
        reduced_increment.shape[1],
        len(shear_energy_terms),
        len(curvature_energy_terms),
        element_energy_operation_allowance,
    )
    objective_operation_error = objective_operation_count * np.finfo(np.float64).eps
    objective_roundoff_estimate = (
        objective_operation_error / (1.0 - objective_operation_error)
        * objective_component_abs_sum
        if objective_operation_error < 1.0 else math.inf
    )
    inertial_component_norm = float(np.linalg.norm(scaled_inertial_product))
    rhs_component_norm = float(np.linalg.norm(scaled_rhs_base))
    elastic_component_norm = dt**2 * float(np.linalg.norm(scaled_gradient))
    residual_component_sum_norm = (
        inertial_component_norm + rhs_component_norm + elastic_component_norm
    )
    residual_norm = float(np.linalg.norm(residual))
    residual_cancellation_ratio = residual_norm / max(
        residual_component_sum_norm, np.finfo(np.float64).tiny
    )
    scale = max(
        rhs_component_norm,
        elastic_component_norm,
        inertial_component_norm,
        np.finfo(np.float64).tiny,
    )
    result: dict[str, np.ndarray | float | int | str | None] = {
        "diagonal": diagonal,
        "lower": lower,
        "rhs": -residual,
        "residual": residual,
        "free_nodes": free_nodes,
        "coordinate_scale": coordinate_scale,
        "objective": objective,
        "energy": energy,
        "objective_fsum_reference": objective_fsum_reference,
        "objective_accumulation_abs_error": objective_accumulation_abs_error,
        "objective_component_abs_sum": objective_component_abs_sum,
        "objective_inertial_component_abs_sum": objective_inertial_component_abs_sum,
        "objective_rhs_component_abs_sum": objective_rhs_component_abs_sum,
        "objective_elastic_component_abs_sum": objective_elastic_component_abs_sum,
        "objective_operation_count": objective_operation_count,
        "objective_matvec_operation_count": objective_matvec_operation_count,
        "objective_dot_operation_count": objective_dot_operation_count,
        "objective_energy_sum_operation_count": objective_energy_sum_operation_count,
        "objective_element_energy_operation_allowance": element_energy_operation_allowance,
        "objective_roundoff_estimate": objective_roundoff_estimate,
        "scale": scale,
        "relative_residual": residual_norm / scale,
        "inertial_component_norm": inertial_component_norm,
        "rhs_component_norm": rhs_component_norm,
        "elastic_component_norm": elastic_component_norm,
        "residual_component_sum_norm": residual_component_sum_norm,
        "residual_cancellation_ratio": residual_cancellation_ratio,
    }
    if include_decimal_objective_reference:
        reference = decimal_block_objective_reference(
            reduced_system_diagonal,
            reduced_system_lower,
            reduced_increment,
            reduced_rhs_base,
            dt,
            shear_energy_terms,
            curvature_energy_terms,
        )
        with localcontext() as context:
            context.prec = DECIMAL_REFERENCE_PRECISION
            objective_error = abs(
                Decimal.from_float(objective) - reference["objective"]
            )
            fsum_error = abs(
                Decimal.from_float(objective_fsum_reference)
                - reference["objective"]
            )
        objective_error_float = float(objective_error)
        fsum_error_float = float(fsum_error)
        result.update({
            "objective_decimal_reference": str(reference["objective"]),
            "objective_decimal_inertial_term": str(reference["inertial_term"]),
            "objective_decimal_rhs_term": str(reference["rhs_term"]),
            "objective_decimal_elastic_term": str(reference["elastic_term"]),
            "objective_decimal_abs_error": objective_error_float,
            "objective_fsum_decimal_abs_error": fsum_error_float,
            "objective_decimal_error_over_estimate": (
                objective_error_float / objective_roundoff_estimate
                if objective_roundoff_estimate > 0.0 else None
            ),
            "objective_fsum_decimal_error_over_estimate": (
                fsum_error_float / objective_roundoff_estimate
                if objective_roundoff_estimate > 0.0 else None
            ),
            "objective_decimal_reference_precision": DECIMAL_REFERENCE_PRECISION,
        })
    return result

def assemble_implicit_euler_newton_system(
    rod: DiscreteCosseratRod,
    state: RodDynamicState,
    mass_properties: RodMassProperties,
    dt: float,
    *,
    external_force: np.ndarray | None = None,
    gravity: np.ndarray | None = None,
    options: ImplicitEulerOptions | None = None,
    increment: np.ndarray | None = None,
    include_decimal_objective_reference: bool = False,
) -> dict[str, np.ndarray | float | int | str | None]:
    """Assemble one nonlinear Newton system; intended for reference/export tests.

    The optional Decimal reference independently recomputes the block-banded
    quadratic arithmetic from the assembled binary64 coefficients. It is a
    diagnostic oracle, not part of the nonlinear solver's production path.
    """
    solver_options = ImplicitEulerOptions() if options is None else options
    solver_options.validate()
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    current = _validate_state(rod, state)
    masses = mass_properties.validated(len(current.positions))
    force = np.zeros((len(current.positions), 6), dtype=np.float64)
    if external_force is not None:
        supplied = np.asarray(external_force, dtype=np.float64)
        if supplied.shape != force.shape or not np.all(np.isfinite(supplied)):
            raise ValueError("external_force must be finite with shape (node_count, 6)")
        force += supplied
    if gravity is not None:
        acceleration = np.asarray(gravity, dtype=np.float64)
        if acceleration.shape != (3,) or not np.all(np.isfinite(acceleration)):
            raise ValueError("gravity must be a finite 3D vector")
        force[:, :3] += masses.masses[:, None] * acceleration
    free_nodes = _free_node_indices(solver_options, len(current.positions))
    if solver_options.fixed_nodes:
        fixed = np.asarray(solver_options.fixed_nodes, dtype=np.int64)
        fixed_velocity = np.column_stack((
            current.linear_velocities[fixed], current.angular_velocities[fixed]
        ))
        if not np.allclose(fixed_velocity, 0.0, atol=1e-12, rtol=0.0):
            raise ValueError("fixed-node velocities must be zero")
    terms = _prepare_step_terms(
        rod, current, masses, dt, force, solver_options
    )
    delta = (
        np.zeros((len(current.positions), 6), dtype=np.float64)
        if increment is None
        else np.asarray(increment, dtype=np.float64)
    )
    return _assemble_newton_system(
        rod, current, delta, dt, terms[1], terms[2], terms[3],
        solver_options, free_nodes,
        include_decimal_objective_reference=include_decimal_objective_reference,
    )


def implicit_euler_step(
    rod: DiscreteCosseratRod,
    state: RodDynamicState,
    mass_properties: RodMassProperties,
    dt: float,
    *,
    external_force: np.ndarray | None = None,
    gravity: np.ndarray | None = None,
    options: ImplicitEulerOptions | None = None,
    include_decimal_objective_reference: bool = False,
) -> RodStepResult:
    """One transactional backward-Euler step with SO(3) increments and GN Newton.

    The optional Decimal objective diagnostics are intended for research
    validation and do not alter solver acceptance or state updates.
    """
    solver_options = ImplicitEulerOptions() if options is None else options
    solver_options.validate()
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    current = _validate_state(rod, state)
    masses = mass_properties.validated(len(current.positions))
    count = len(current.positions)
    force = np.zeros((count, 6), dtype=np.float64)
    if external_force is not None:
        supplied = np.asarray(external_force, dtype=np.float64)
        if supplied.shape != force.shape or not np.all(np.isfinite(supplied)):
            raise ValueError("external_force must be finite with shape (node_count, 6)")
        force += supplied
    if gravity is not None:
        acceleration = np.asarray(gravity, dtype=np.float64)
        if acceleration.shape != (3,) or not np.all(np.isfinite(acceleration)):
            raise ValueError("gravity must be a finite 3D vector")
        force[:, :3] += masses.masses[:, None] * acceleration

    free_nodes = _free_node_indices(solver_options, count)
    if solver_options.fixed_nodes:
        fixed = np.asarray(solver_options.fixed_nodes, dtype=np.int64)
        fixed_velocity = np.column_stack((
            current.linear_velocities[fixed], current.angular_velocities[fixed]
        ))
        if not np.allclose(fixed_velocity, 0.0, atol=1e-12, rtol=0.0):
            raise ValueError("fixed-node velocities must be zero")

    before_energy = rod.elastic_energy(current.positions, current.rotations)["total"]
    before_kinetic = _kinetic_energy(current, masses)
    terms = _prepare_step_terms(rod, current, masses, dt, force, solver_options)
    mass_diagonal, system_diagonal, system_lower, rhs_base, damping_diagonal, damping_lower = terms
    increment = np.zeros((count, 6), dtype=np.float64)
    initial_residual = math.nan
    final_residual = math.nan
    final_relative = math.nan
    maximum_linear_residual = 0.0
    line_search_trials = 0
    iteration_history: list[dict[str, float | int | str | bool | None]] = []
    iterations = 0
    status = "nonlinear_iteration_limit"

    for iteration in range(solver_options.max_iterations + 1):
        try:
            system = _assemble_newton_system(
                rod, current, increment, dt, system_diagonal, system_lower,
                rhs_base, solver_options, free_nodes,
                include_decimal_objective_reference=include_decimal_objective_reference,
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            status = f"assembly_failed: {error}"
            break

        residual = np.asarray(system["residual"])
        residual_norm = float(np.linalg.norm(residual))
        scale = float(system["scale"])
        tolerance = solver_options.absolute_tolerance + solver_options.relative_tolerance * scale
        if math.isnan(initial_residual):
            initial_residual = residual_norm
        final_residual = residual_norm
        final_relative = float(system["relative_residual"])
        if residual_norm <= tolerance:
            iteration_history.append({
                "iteration": iteration,
                "status": "converged",
                "residual_norm": residual_norm,
                "relative_residual": final_relative,
                "residual_scale": scale,
                "tolerance": tolerance,
                "objective_decimal_abs_error": system.get("objective_decimal_abs_error"),
                "objective_decimal_error_over_estimate": system.get(
                    "objective_decimal_error_over_estimate"
                ),
                "objective_fsum_decimal_abs_error": system.get(
                    "objective_fsum_decimal_abs_error"
                ),
                "objective_fsum_decimal_error_over_estimate": system.get(
                    "objective_fsum_decimal_error_over_estimate"
                ),
                "objective_component_abs_sum": system["objective_component_abs_sum"],
                "objective_inertial_component_abs_sum": system[
                    "objective_inertial_component_abs_sum"
                ],
                "objective_rhs_component_abs_sum": system[
                    "objective_rhs_component_abs_sum"
                ],
                "objective_elastic_component_abs_sum": system[
                    "objective_elastic_component_abs_sum"
                ],
                "objective_operation_count": system["objective_operation_count"],
                "objective_matvec_operation_count": system[
                    "objective_matvec_operation_count"
                ],
                "objective_dot_operation_count": system["objective_dot_operation_count"],
                "objective_energy_sum_operation_count": system[
                    "objective_energy_sum_operation_count"
                ],
                "objective_element_energy_operation_allowance": system[
                    "objective_element_energy_operation_allowance"
                ],
            })
            status = "converged"
            iterations = iteration
            break
        if iteration == solver_options.max_iterations:
            iteration_history.append({
                "iteration": iteration,
                "status": "nonlinear_iteration_limit",
                "residual_norm": residual_norm,
                "relative_residual": final_relative,
                "residual_scale": scale,
                "tolerance": tolerance,
                "objective_decimal_abs_error": system.get("objective_decimal_abs_error"),
                "objective_decimal_error_over_estimate": system.get(
                    "objective_decimal_error_over_estimate"
                ),
                "objective_fsum_decimal_abs_error": system.get(
                    "objective_fsum_decimal_abs_error"
                ),
                "objective_fsum_decimal_error_over_estimate": system.get(
                    "objective_fsum_decimal_error_over_estimate"
                ),
                "objective_component_abs_sum": system["objective_component_abs_sum"],
                "objective_inertial_component_abs_sum": system[
                    "objective_inertial_component_abs_sum"
                ],
                "objective_rhs_component_abs_sum": system[
                    "objective_rhs_component_abs_sum"
                ],
                "objective_elastic_component_abs_sum": system[
                    "objective_elastic_component_abs_sum"
                ],
                "objective_operation_count": system["objective_operation_count"],
                "objective_matvec_operation_count": system[
                    "objective_matvec_operation_count"
                ],
                "objective_dot_operation_count": system["objective_dot_operation_count"],
                "objective_energy_sum_operation_count": system[
                    "objective_energy_sum_operation_count"
                ],
                "objective_element_energy_operation_allowance": system[
                    "objective_element_energy_operation_allowance"
                ],
            })
            status = "nonlinear_iteration_limit"
            iterations = iteration
            break

        try:
            linear = solve_block_tridiagonal_spd(
                np.asarray(system["diagonal"]),
                np.asarray(system["lower"]),
                np.asarray(system["rhs"]),
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            iteration_history.append({
                "iteration": iteration,
                "status": "linear_solve_failed",
                "residual_norm": residual_norm,
                "relative_residual": final_relative,
                "residual_scale": scale,
                "tolerance": tolerance,
                "objective_decimal_abs_error": system.get("objective_decimal_abs_error"),
                "objective_decimal_error_over_estimate": system.get(
                    "objective_decimal_error_over_estimate"
                ),
                "objective_fsum_decimal_abs_error": system.get(
                    "objective_fsum_decimal_abs_error"
                ),
                "objective_fsum_decimal_error_over_estimate": system.get(
                    "objective_fsum_decimal_error_over_estimate"
                ),
                "objective_component_abs_sum": system["objective_component_abs_sum"],
                "objective_inertial_component_abs_sum": system[
                    "objective_inertial_component_abs_sum"
                ],
                "objective_rhs_component_abs_sum": system[
                    "objective_rhs_component_abs_sum"
                ],
                "objective_elastic_component_abs_sum": system[
                    "objective_elastic_component_abs_sum"
                ],
                "objective_operation_count": system["objective_operation_count"],
                "objective_matvec_operation_count": system[
                    "objective_matvec_operation_count"
                ],
                "objective_dot_operation_count": system["objective_dot_operation_count"],
                "objective_energy_sum_operation_count": system[
                    "objective_energy_sum_operation_count"
                ],
                "objective_element_energy_operation_allowance": system[
                    "objective_element_energy_operation_allowance"
                ],
            })
            status = f"linear_solve_failed: {error}"
            iterations = iteration
            break
        maximum_linear_residual = max(maximum_linear_residual, linear.relative_residual)
        if linear.relative_residual > 5e-9:
            iteration_history.append({
                "iteration": iteration,
                "status": "linear_true_residual_failed",
                "residual_norm": residual_norm,
                "relative_residual": final_relative,
                "linear_relative_residual": linear.relative_residual,
                "residual_scale": scale,
                "tolerance": tolerance,
                "objective_decimal_abs_error": system.get("objective_decimal_abs_error"),
                "objective_decimal_error_over_estimate": system.get(
                    "objective_decimal_error_over_estimate"
                ),
                "objective_fsum_decimal_abs_error": system.get(
                    "objective_fsum_decimal_abs_error"
                ),
                "objective_fsum_decimal_error_over_estimate": system.get(
                    "objective_fsum_decimal_error_over_estimate"
                ),
                "objective_component_abs_sum": system["objective_component_abs_sum"],
                "objective_inertial_component_abs_sum": system[
                    "objective_inertial_component_abs_sum"
                ],
                "objective_rhs_component_abs_sum": system[
                    "objective_rhs_component_abs_sum"
                ],
                "objective_elastic_component_abs_sum": system[
                    "objective_elastic_component_abs_sum"
                ],
                "objective_operation_count": system["objective_operation_count"],
                "objective_matvec_operation_count": system[
                    "objective_matvec_operation_count"
                ],
                "objective_dot_operation_count": system["objective_dot_operation_count"],
                "objective_energy_sum_operation_count": system[
                    "objective_energy_sum_operation_count"
                ],
                "objective_element_energy_operation_allowance": system[
                    "objective_element_energy_operation_allowance"
                ],
            })
            status = "linear_true_residual_failed"
            iterations = iteration
            break
        direction = np.zeros_like(increment)
        scaled_direction = np.asarray(linear.solution).reshape(len(free_nodes), 6)
        coordinate_scale = np.asarray(system["coordinate_scale"])
        direction[free_nodes] = scaled_direction * coordinate_scale[None, :]
        directional_derivative = float(np.sum(residual * scaled_direction))
        if not np.isfinite(directional_derivative) or directional_derivative >= 0.0:
            iteration_history.append({
                "iteration": iteration,
                "status": "non_descent_newton_direction",
                "residual_norm": residual_norm,
                "relative_residual": final_relative,
                "linear_relative_residual": linear.relative_residual,
                "directional_derivative": directional_derivative,
                "residual_scale": scale,
                "tolerance": tolerance,
                "objective_decimal_abs_error": system.get("objective_decimal_abs_error"),
                "objective_decimal_error_over_estimate": system.get(
                    "objective_decimal_error_over_estimate"
                ),
                "objective_fsum_decimal_abs_error": system.get(
                    "objective_fsum_decimal_abs_error"
                ),
                "objective_fsum_decimal_error_over_estimate": system.get(
                    "objective_fsum_decimal_error_over_estimate"
                ),
                "objective_component_abs_sum": system["objective_component_abs_sum"],
                "objective_inertial_component_abs_sum": system[
                    "objective_inertial_component_abs_sum"
                ],
                "objective_rhs_component_abs_sum": system[
                    "objective_rhs_component_abs_sum"
                ],
                "objective_elastic_component_abs_sum": system[
                    "objective_elastic_component_abs_sum"
                ],
                "objective_operation_count": system["objective_operation_count"],
                "objective_matvec_operation_count": system[
                    "objective_matvec_operation_count"
                ],
                "objective_dot_operation_count": system["objective_dot_operation_count"],
                "objective_energy_sum_operation_count": system[
                    "objective_energy_sum_operation_count"
                ],
                "objective_element_energy_operation_allowance": system[
                    "objective_element_energy_operation_allowance"
                ],
            })
            status = "non_descent_newton_direction"
            iterations = iteration
            break

        accepted = False
        step_length = 1.0
        objective_before = float(system["objective"])
        objective_ulp = math.ulp(abs(objective_before))
        last_candidate_objective: float | None = None
        last_armijo_bound = math.nan
        last_step_length = 0.0
        line_search_trials_this_iteration = 0
        full_step_objective: float | None = None
        full_step_residual_norm: float | None = None
        full_step_relative_residual: float | None = None
        candidate_residual_norm_for_history: float | None = None
        candidate_relative_residual_for_history: float | None = None
        candidate_objective_error_bound: float | None = None
        residual_merit_bound: float | None = None
        acceptance_mode: str | None = None
        roundoff_fallback_used = False
        for _ in range(solver_options.max_line_search_iterations):
            candidate_system: dict[str, np.ndarray | float | int | str | None] | None = None
            line_search_trials += 1
            line_search_trials_this_iteration += 1
            last_step_length = step_length
            candidate = increment + step_length * direction
            try:
                candidate_positions, candidate_rotations = _configuration_from_increment(
                    rod, current, candidate, solver_options.rotation_chart_limit
                )
                candidate_energy = rod.elastic_energy(
                    candidate_positions, candidate_rotations
                )["total"]
                candidate_inertial = block_tridiagonal_matvec(
                    system_diagonal, system_lower, candidate
                )
                candidate_objective = (
                    0.5 * float(np.sum(candidate * candidate_inertial))
                    - float(np.sum(candidate * rhs_base))
                    + dt**2 * candidate_energy
                )
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                candidate_objective = math.inf
            armijo_bound = objective_before + (
                solver_options.armijo * step_length * directional_derivative
            )
            last_candidate_objective = (
                float(candidate_objective) if np.isfinite(candidate_objective) else None
            )
            if line_search_trials_this_iteration == 1:
                full_step_objective = last_candidate_objective
            last_armijo_bound = armijo_bound
            predicted_reduction = -step_length * directional_derivative
            roundoff_limited = (
                predicted_reduction
                < float(system["objective_roundoff_estimate"])
            )
            if roundoff_limited:
                # The residual-merit bound is scaled by this step length, so the
                # same roundoff fallback criterion applies to backtracked steps.
                try:
                    candidate_system = _assemble_newton_system(
                        rod, current, candidate, dt, system_diagonal, system_lower,
                        rhs_base, solver_options, free_nodes,
                        include_decimal_objective_reference=include_decimal_objective_reference,
                    )
                    candidate_objective = float(candidate_system["objective"])
                    last_candidate_objective = candidate_objective
                    objective_difference = objective_before - candidate_objective
                    candidate_residual_norm = float(
                        np.linalg.norm(np.asarray(candidate_system["residual"]))
                    )
                    candidate_relative_residual = float(
                        candidate_system["relative_residual"]
                    )
                    candidate_objective_error_bound = (
                        float(system["objective_roundoff_estimate"])
                        + float(candidate_system["objective_roundoff_estimate"])
                    )
                    residual_merit_bound = (
                        1.0 - solver_options.armijo * step_length
                    ) * residual_norm
                    if line_search_trials_this_iteration == 1:
                        full_step_objective = candidate_objective
                        full_step_residual_norm = candidate_residual_norm
                        full_step_relative_residual = candidate_relative_residual
                    candidate_residual_norm_for_history = candidate_residual_norm
                    candidate_relative_residual_for_history = candidate_relative_residual
                    armijo_required_reduction = (
                        solver_options.armijo * predicted_reduction
                    )
                    reliable_objective_reduction = (
                        objective_difference - candidate_objective_error_bound
                    )
                    if reliable_objective_reduction >= armijo_required_reduction:
                        increment = candidate
                        accepted = True
                        acceptance_mode = "objective_armijo_above_roundoff"
                        break
                    if (
                        abs(objective_difference) <= candidate_objective_error_bound
                        and candidate_residual_norm <= residual_merit_bound
                    ):
                        increment = candidate
                        accepted = True
                        acceptance_mode = "residual_merit_roundoff"
                        roundoff_fallback_used = True
                        break
                    acceptance_mode = "roundoff_residual_merit_rejected"
                    break
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    acceptance_mode = "roundoff_candidate_assembly_failed"
                    break
            if np.isfinite(candidate_objective) and candidate_objective <= armijo_bound:
                increment = candidate
                accepted = True
                acceptance_mode = "objective_armijo"
                break
            step_length *= solver_options.backtracking

        predicted_reduction = -last_step_length * directional_derivative
        actual_reduction = (
            objective_before - last_candidate_objective
            if last_candidate_objective is not None else None
        )
        full_step_actual_reduction = (
            objective_before - full_step_objective
            if full_step_objective is not None else None
        )
        if not accepted and full_step_residual_norm is None:
            try:
                full_step_system = _assemble_newton_system(
                    rod, current, increment + direction, dt,
                    system_diagonal, system_lower, rhs_base,
                    solver_options, free_nodes,
                )
                full_step_residual_norm = float(
                    np.linalg.norm(np.asarray(full_step_system["residual"]))
                )
                full_step_relative_residual = float(
                    full_step_system["relative_residual"]
                )
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                pass
        full_step_residual_reduction_ratio = (
            (residual_norm - full_step_residual_norm) / residual_norm
            if full_step_residual_norm is not None and residual_norm > 0.0 else None
        )
        spectral_diagnostics: dict[str, float | None] = {
            "gauss_newton_min_eigenvalue": None,
            "gauss_newton_max_eigenvalue": None,
            "gauss_newton_condition_number": None,
        }
        if not accepted or roundoff_fallback_used:
            try:
                minimum_eigenvalue, maximum_eigenvalue, condition_number = (
                    _block_tridiagonal_spectral_condition(
                        np.asarray(system["diagonal"]),
                        np.asarray(system["lower"]),
                    )
                )
                spectral_diagnostics = {
                    "gauss_newton_min_eigenvalue": minimum_eigenvalue,
                    "gauss_newton_max_eigenvalue": maximum_eigenvalue,
                    "gauss_newton_condition_number": condition_number,
                }
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                pass
        iteration_history.append({
            "iteration": iteration,
            "status": "accepted" if accepted else "line_search_failed",
            "residual_norm": residual_norm,
            "relative_residual": final_relative,
            "residual_scale": scale,
            "tolerance": tolerance,
            "linear_relative_residual": linear.relative_residual,
            "directional_derivative": directional_derivative,
            "direction_norm": float(np.linalg.norm(direction)),
            "step_length": last_step_length,
            "step_norm": float(np.linalg.norm(last_step_length * direction)),
            "line_search_trials": line_search_trials_this_iteration,
            "objective_before": objective_before,
            "candidate_objective": last_candidate_objective,
            "armijo_bound": last_armijo_bound,
            "actual_reduction": actual_reduction,
            "predicted_reduction": predicted_reduction,
            "objective_ulp": objective_ulp,
            "objective_roundoff_estimate": float(system["objective_roundoff_estimate"]),
            "objective_component_abs_sum": float(system["objective_component_abs_sum"]),
            "objective_inertial_component_abs_sum": float(
                system["objective_inertial_component_abs_sum"]
            ),
            "objective_rhs_component_abs_sum": float(
                system["objective_rhs_component_abs_sum"]
            ),
            "objective_elastic_component_abs_sum": float(
                system["objective_elastic_component_abs_sum"]
            ),
            "objective_operation_count": int(system["objective_operation_count"]),
            "objective_matvec_operation_count": int(
                system["objective_matvec_operation_count"]
            ),
            "objective_dot_operation_count": int(system["objective_dot_operation_count"]),
            "objective_energy_sum_operation_count": int(
                system["objective_energy_sum_operation_count"]
            ),
            "objective_element_energy_operation_allowance": int(
                system["objective_element_energy_operation_allowance"]
            ),
            "objective_fsum_reference": float(system["objective_fsum_reference"]),
            "objective_accumulation_abs_error": float(
                system["objective_accumulation_abs_error"]
            ),
            "objective_accumulation_error_over_estimate": (
                float(system["objective_accumulation_abs_error"])
                / float(system["objective_roundoff_estimate"])
                if float(system["objective_roundoff_estimate"]) > 0.0 else None
            ),
            "objective_decimal_reference": system.get("objective_decimal_reference"),
            "objective_decimal_abs_error": system.get("objective_decimal_abs_error"),
            "objective_decimal_error_over_estimate": system.get(
                "objective_decimal_error_over_estimate"
            ),
            "objective_fsum_decimal_abs_error": system.get(
                "objective_fsum_decimal_abs_error"
            ),
            "objective_fsum_decimal_error_over_estimate": system.get(
                "objective_fsum_decimal_error_over_estimate"
            ),
            "candidate_objective_roundoff_estimate": (
                candidate_system.get("objective_roundoff_estimate")
                if candidate_system is not None else None
            ),
            "candidate_objective_component_abs_sum": (
                candidate_system.get("objective_component_abs_sum")
                if candidate_system is not None else None
            ),
            "candidate_objective_operation_count": (
                candidate_system.get("objective_operation_count")
                if candidate_system is not None else None
            ),
            "candidate_objective_decimal_reference": (
                candidate_system.get("objective_decimal_reference")
                if candidate_system is not None else None
            ),
            "candidate_objective_decimal_abs_error": (
                candidate_system.get("objective_decimal_abs_error")
                if candidate_system is not None else None
            ),
            "candidate_objective_decimal_error_over_estimate": (
                candidate_system.get("objective_decimal_error_over_estimate")
                if candidate_system is not None else None
            ),
            "candidate_objective_fsum_decimal_abs_error": (
                candidate_system.get("objective_fsum_decimal_abs_error")
                if candidate_system is not None else None
            ),
            "candidate_objective_fsum_decimal_error_over_estimate": (
                candidate_system.get("objective_fsum_decimal_error_over_estimate")
                if candidate_system is not None else None
            ),
            "predicted_reduction_over_objective_roundoff_estimate": (
                predicted_reduction / float(system["objective_roundoff_estimate"])
                if float(system["objective_roundoff_estimate"]) > 0.0 else None
            ),
            "candidate_objective_error_bound": candidate_objective_error_bound,
            "residual_merit_bound": residual_merit_bound,
            "candidate_residual_norm": candidate_residual_norm_for_history,
            "candidate_relative_residual": candidate_relative_residual_for_history,
            "acceptance_mode": acceptance_mode,
            "roundoff_fallback_used": roundoff_fallback_used,
            "predicted_reduction_over_ulp": (
                predicted_reduction / objective_ulp if objective_ulp > 0.0 else None
            ),
            "inertial_component_norm": float(system["inertial_component_norm"]),
            "rhs_component_norm": float(system["rhs_component_norm"]),
            "elastic_component_norm": float(system["elastic_component_norm"]),
            "residual_component_sum_norm": float(system["residual_component_sum_norm"]),
            "residual_cancellation_ratio": float(system["residual_cancellation_ratio"]),
            "full_step_objective": full_step_objective,
            "full_step_actual_reduction": full_step_actual_reduction,
            "full_step_actual_reduction_over_ulp": (
                full_step_actual_reduction / objective_ulp
                if full_step_actual_reduction is not None and objective_ulp > 0.0
                else None
            ),
            "full_step_residual_norm": full_step_residual_norm,
            "full_step_relative_residual": full_step_relative_residual,
            "full_step_residual_reduction_ratio": full_step_residual_reduction_ratio,
            **spectral_diagnostics,
        })
        if not accepted:
            status = "line_search_failed"
            iterations = iteration
            break

    if status != "converged":
        if math.isnan(initial_residual):
            initial_residual = math.inf
        if math.isnan(final_residual):
            final_residual = math.inf
        if math.isnan(final_relative):
            final_relative = math.inf
        diagnostics = StepDiagnostics(
            status, iterations, initial_residual, final_residual, final_relative,
            maximum_linear_residual, line_search_trials, before_energy, before_energy,
            before_kinetic, before_kinetic, 0.0, 0.0, 0.0,
            tuple(iteration_history),
        )
        return RodStepResult(False, current, diagnostics)

    try:
        positions, rotations = _configuration_from_increment(
            rod, current, increment, solver_options.rotation_chart_limit
        )
        new_velocity = increment / dt
        if not np.all(np.isfinite(new_velocity)):
            raise FloatingPointError("updated velocity became non-finite")
        updated = RodDynamicState(
            positions,
            rotations,
            new_velocity[:, :3].copy(),
            new_velocity[:, 3:].copy(),
            current.time + dt,
        )
        after_energy = rod.elastic_energy(positions, rotations)["total"]
        after_kinetic = _kinetic_energy(updated, masses)
        velocity = new_velocity
        damping_action = (
            block_tridiagonal_matvec(damping_diagonal, damping_lower, velocity)
        )
        damping_dissipation = dt * float(np.sum(velocity * damping_action))
        external_work = float(np.sum(force * increment))
        if (
            not np.isfinite(after_energy)
            or not np.isfinite(after_kinetic)
            or not np.isfinite(damping_dissipation)
            or damping_dissipation < -1e-10
            or not np.isfinite(external_work)
        ):
            raise FloatingPointError("non-finite or non-dissipative step diagnostic")
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        diagnostics = StepDiagnostics(
            f"commit_failed: {error}", iterations, initial_residual, final_residual,
            final_relative, maximum_linear_residual, line_search_trials,
            before_energy, before_energy, before_kinetic, before_kinetic,
            0.0, 0.0, 0.0, tuple(iteration_history),
        )
        return RodStepResult(False, current, diagnostics)

    mechanical_change = (after_energy + after_kinetic) - (before_energy + before_kinetic)
    diagnostics = StepDiagnostics(
        "converged", iterations, initial_residual, final_residual, final_relative,
        maximum_linear_residual, line_search_trials, before_energy, after_energy,
        before_kinetic, after_kinetic, max(0.0, damping_dissipation),
        external_work, mechanical_change, tuple(iteration_history),
    )
    return RodStepResult(True, updated, diagnostics)


def implicit_euler_batch(
    rods: Sequence[DiscreteCosseratRod],
    states: Sequence[RodDynamicState],
    mass_properties: Sequence[RodMassProperties],
    dt: float,
    *,
    gravity: np.ndarray | None = None,
    external_forces: Sequence[np.ndarray | None] | None = None,
    options: ImplicitEulerOptions | Sequence[ImplicitEulerOptions] | None = None,
) -> tuple[RodStepResult, ...]:
    """Advance independent rods with per-strand failure isolation.

    This is a deterministic sequential Python reference for independent strand
    systems. It does not introduce inter-strand contact or claim parallel
    execution. A failed numerical solve is returned for that strand while
    other strands are still advanced; malformed batch inputs raise an error.
    """
    rod_items = tuple(rods)
    state_items = tuple(states)
    mass_items = tuple(mass_properties)
    count = len(rod_items)
    if len(state_items) != count or len(mass_items) != count:
        raise ValueError("rods, states, and mass_properties must have equal lengths")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if count == 0:
        return ()

    if external_forces is None:
        force_items: tuple[np.ndarray | None, ...] = (None,) * count
    else:
        force_items = tuple(external_forces)
        if len(force_items) != count:
            raise ValueError("external_forces must have one entry per rod")

    if options is None or isinstance(options, ImplicitEulerOptions):
        option_items = (options,) * count
    else:
        option_items = tuple(options)
        if len(option_items) != count:
            raise ValueError("options must have one entry per rod when supplied as a sequence")
        if any(not isinstance(item, ImplicitEulerOptions) for item in option_items):
            raise TypeError("each per-rod option must be an ImplicitEulerOptions instance")

    if gravity is not None:
        acceleration = np.asarray(gravity, dtype=np.float64)
        if acceleration.shape != (3,) or not np.all(np.isfinite(acceleration)):
            raise ValueError("gravity must be a finite 3D vector")
        gravity = acceleration.copy()

    results = []
    for rod, state, mass, force, rod_options in zip(
        rod_items, state_items, mass_items, force_items, option_items
    ):
        results.append(
            implicit_euler_step(
                rod,
                state,
                mass,
                dt,
                gravity=gravity,
                external_force=force,
                options=rod_options,
            )
        )
    return tuple(results)
