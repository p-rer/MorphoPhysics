from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    RodMassProperties,
    RodDynamicState,
)
from experiments.strand_dynamics.cosserat_exact_hessian import assemble_exact_hessian
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod


@dataclass(frozen=True)
class DiscreteRodMode:
    angular_frequency: float
    eigenvalue: float
    generalized_mode: np.ndarray
    mass_norm: float
    relative_eigen_residual: float
    eigenvalue_cluster_size: int


def _generalized_mass_matrix(mass: RodMassProperties, rotations: np.ndarray) -> np.ndarray:
    count = len(mass.masses)
    result = np.zeros((6 * count, 6 * count), dtype=np.float64)
    for node in range(count):
        block = slice(6 * node, 6 * node + 6)
        result[block.start:block.start + 3, block.start:block.start + 3] = (
            mass.masses[node] * np.eye(3)
        )
        inertia = (
            rotations[node]
            @ mass.body_rotational_inertia[node]
            @ rotations[node].T
        )
        result[block.start + 3:block.stop, block.start + 3:block.stop] = inertia
    return result


def first_bending_mode(
    rod: DiscreteCosseratRod,
    mass: RodMassProperties,
    state: RodDynamicState,
    *,
    fixed_nodes: tuple[int, ...] = (0,),
    relative_cluster_tolerance: float = 2e-7,
) -> DiscreteRodMode:
    """Compute the lowest transverse mode of the linearized discrete rod.

    The stiffness is the exact Hessian of the discrete elastic energy at the
    supplied equilibrium. The mass matrix is the consistent block-diagonal
    translational/sectional-inertia matrix used by the dynamics reference.
    Rotational coordinates are world-frame left-trivialized increments.
    """
    count = len(rod.rest_positions)
    if state.positions.shape != (count, 3) or state.rotations.shape != (count, 3, 3):
        raise ValueError("state configuration must match the rod")
    if not np.allclose(state.positions, rod.rest_positions, rtol=0.0, atol=1e-12):
        raise ValueError("linear modes require the rod rest positions")
    if not np.allclose(state.rotations, rod.rest_rotations, rtol=0.0, atol=1e-12):
        raise ValueError("linear modes require the rod rest rotations")
    if not np.isfinite(relative_cluster_tolerance) or relative_cluster_tolerance < 0.0:
        raise ValueError("relative_cluster_tolerance must be finite and non-negative")
    fixed = tuple(sorted(set(int(node) for node in fixed_nodes)))
    if not fixed or any(node < 0 or node >= count for node in fixed):
        raise ValueError("fixed_nodes must contain valid constrained node indices")

    validated_mass = mass.validated(count)
    stiffness = assemble_exact_hessian(rod, state.positions, state.rotations)
    mass_matrix = _generalized_mass_matrix(validated_mass, state.rotations)
    free_dofs = np.asarray(
        [dof for dof in range(6 * count) if dof // 6 not in fixed],
        dtype=np.int64,
    )
    reduced_stiffness = stiffness[np.ix_(free_dofs, free_dofs)]
    reduced_mass = mass_matrix[np.ix_(free_dofs, free_dofs)]
    scale = max(1.0, float(np.linalg.norm(reduced_stiffness, ord=np.inf)))
    asymmetry = float(np.linalg.norm(reduced_stiffness - reduced_stiffness.T, ord=np.inf))
    if asymmetry > 5e-10 * scale:
        raise FloatingPointError("reduced tangent stiffness is not symmetric")
    reduced_stiffness = 0.5 * (reduced_stiffness + reduced_stiffness.T)

    try:
        lower_mass = np.linalg.cholesky(reduced_mass)
    except np.linalg.LinAlgError as error:
        raise ValueError("reduced mass matrix must be positive definite") from error
    left_whitened = np.linalg.solve(lower_mass, reduced_stiffness)
    whitened = np.linalg.solve(lower_mass, left_whitened.T).T
    whitened = 0.5 * (whitened + whitened.T)
    eigenvalues, eigenvectors = np.linalg.eigh(whitened)
    if not np.all(np.isfinite(eigenvalues)) or not np.all(np.isfinite(eigenvectors)):
        raise FloatingPointError("generalized eigensolve produced non-finite values")
    spectral_scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    if eigenvalues[0] <= 1e-12 * spectral_scale:
        raise ValueError("the constrained tangent stiffness is not positive definite")

    # A circular cantilever has a two-dimensional first-bending eigenspace.
    # Select the member with maximal projection onto the world-x tip translation.
    first_value = float(eigenvalues[0])
    cluster = np.flatnonzero(
        np.abs(eigenvalues - first_value)
        <= relative_cluster_tolerance * max(abs(first_value), 1e-30)
    )
    tip_x_full = np.zeros(6 * count, dtype=np.float64)
    tip_x_full[6 * (count - 1)] = 1.0
    tip_x_reduced = tip_x_full[free_dofs]
    whitened_target = np.linalg.solve(lower_mass, tip_x_reduced)
    subspace = eigenvectors[:, cluster]
    projected = subspace @ (subspace.T @ whitened_target)
    generalized_reduced = np.linalg.solve(lower_mass.T, projected)
    tip_value = float(np.dot(tip_x_reduced, generalized_reduced))
    if abs(tip_value) <= 1e-14:
        raise ValueError("first bending eigenspace has no resolvable world-x tip motion")
    generalized_reduced /= tip_value

    eigenvalue = float(generalized_reduced @ reduced_stiffness @ generalized_reduced) / float(
        generalized_reduced @ reduced_mass @ generalized_reduced
    )
    residual = reduced_stiffness @ generalized_reduced - eigenvalue * (
        reduced_mass @ generalized_reduced
    )
    denominator = max(
        float(np.linalg.norm(reduced_stiffness @ generalized_reduced)),
        abs(eigenvalue) * float(np.linalg.norm(reduced_mass @ generalized_reduced)),
        np.finfo(np.float64).tiny,
    )
    relative_residual = float(np.linalg.norm(residual) / denominator)
    full_mode = np.zeros(6 * count, dtype=np.float64)
    full_mode[free_dofs] = generalized_reduced
    mass_norm = float(np.sqrt(full_mode @ mass_matrix @ full_mode))
    if not np.isfinite(eigenvalue) or eigenvalue <= 0.0:
        raise FloatingPointError("selected bending eigenvalue is not finite and positive")
    if not np.isfinite(relative_residual) or relative_residual > 5e-8:
        raise FloatingPointError("selected bending mode failed its generalized eigen residual")
    return DiscreteRodMode(
        angular_frequency=float(np.sqrt(eigenvalue)),
        eigenvalue=eigenvalue,
        generalized_mode=full_mode.reshape(count, 6),
        mass_norm=mass_norm,
        relative_eigen_residual=relative_residual,
        eigenvalue_cluster_size=int(len(cluster)),
    )
