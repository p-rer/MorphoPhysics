from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.strand_dynamics.cosserat_contact import (
    segment_contact_energy,
    segment_contact_gauss_newton_hessian,
    segment_contact_gradient,
)
from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    RodMassProperties,
    assemble_implicit_euler_newton_system,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod


@dataclass(frozen=True)
class SegmentContact:
    first_nodes: tuple[int, int]
    second_nodes: tuple[int, int]
    effective_radius: float
    penalty_stiffness: float


def _dense_from_path_bands(
    diagonal: np.ndarray,
    lower: np.ndarray,
) -> np.ndarray:
    blocks = np.asarray(diagonal, dtype=np.float64)
    links = np.asarray(lower, dtype=np.float64)
    if blocks.ndim != 3 or blocks.shape[1:] != (6, 6) or len(blocks) < 1:
        raise ValueError("diagonal must have shape (free_node_count, 6, 6)")
    if links.shape != (len(blocks) - 1, 6, 6):
        raise ValueError("lower must have shape (free_node_count - 1, 6, 6)")
    result = np.zeros((6 * len(blocks), 6 * len(blocks)), dtype=np.float64)
    for node in range(len(blocks)):
        current = slice(6 * node, 6 * (node + 1))
        result[current, current] = blocks[node]
        if node + 1 < len(blocks):
            following = slice(6 * (node + 1), 6 * (node + 2))
            result[following, current] = links[node]
            result[current, following] = links[node].T
    return result


def assemble_contact_augmented_newton_system(
    rod: DiscreteCosseratRod,
    state: RodDynamicState,
    mass_properties: RodMassProperties,
    dt: float,
    contacts: tuple[SegmentContact, ...],
    *,
    external_force: np.ndarray | None = None,
    gravity: np.ndarray | None = None,
    options: ImplicitEulerOptions | None = None,
    increment: np.ndarray | None = None,
) -> dict[str, np.ndarray | float | tuple[SegmentContact, ...]]:
    """Assemble a dense reference Newton system with segment-contact GN terms.

    This augments the existing contact-free implicit-Euler residual and path
    Hessian. It is an assembly/linear-solve oracle, not a full contact time step.
    """
    contact_items = tuple(contacts)
    base = assemble_implicit_euler_newton_system(
        rod,
        state,
        mass_properties,
        dt,
        external_force=external_force,
        gravity=gravity,
        options=options,
        increment=increment,
    )
    node_count = len(state.positions)
    delta = (
        np.zeros((node_count, 6), dtype=np.float64)
        if increment is None
        else np.asarray(increment, dtype=np.float64)
    )
    if delta.shape != (node_count, 6) or not np.all(np.isfinite(delta)):
        raise ValueError("increment must be finite with shape (node_count, 6)")
    positions = np.asarray(state.positions, dtype=np.float64) + delta[:, :3]

    contact_energy = 0.0
    contact_gradient = np.zeros((node_count, 3), dtype=np.float64)
    contact_hessian = np.zeros((3 * node_count, 3 * node_count), dtype=np.float64)
    for contact in contact_items:
        arguments = dict(
            effective_radius=contact.effective_radius,
            penalty_stiffness=contact.penalty_stiffness,
        )
        contact_energy += segment_contact_energy(
            positions, contact.first_nodes, contact.second_nodes, **arguments
        )
        contact_gradient += segment_contact_gradient(
            positions, contact.first_nodes, contact.second_nodes, **arguments
        )
        contact_hessian += segment_contact_gauss_newton_hessian(
            positions, contact.first_nodes, contact.second_nodes, **arguments
        )

    free_nodes = np.asarray(base["free_nodes"], dtype=np.int64)
    coordinate_scale = np.asarray(base["coordinate_scale"], dtype=np.float64)
    dense = _dense_from_path_bands(base["diagonal"], base["lower"])
    full_contact_hessian = np.zeros((6 * node_count, 6 * node_count), dtype=np.float64)
    position_dofs = np.array(
        [6 * node + axis for node in range(node_count) for axis in range(3)],
        dtype=np.int64,
    )
    full_contact_hessian[np.ix_(position_dofs, position_dofs)] = contact_hessian
    free_dofs = np.array(
        [6 * node + dof for node in free_nodes for dof in range(6)],
        dtype=np.int64,
    )
    reduced_contact_hessian = full_contact_hessian[np.ix_(free_dofs, free_dofs)]
    scale_vector = np.tile(coordinate_scale, len(free_nodes))
    dense += dt**2 * (
        reduced_contact_hessian * scale_vector[:, None] * scale_vector[None, :]
    )

    contact_gradient_generalized = np.zeros((node_count, 6), dtype=np.float64)
    contact_gradient_generalized[:, :3] = contact_gradient
    reduced_gradient = contact_gradient_generalized[free_nodes]
    scaled_gradient = reduced_gradient * coordinate_scale[None, :]
    residual = np.asarray(base["residual"]).reshape(len(free_nodes), 6).copy()
    residual += dt**2 * scaled_gradient
    rhs = -residual.reshape(-1)
    objective = float(base["objective"]) + dt**2 * contact_energy
    scale = max(
        float(base["scale"]),
        dt**2 * float(np.linalg.norm(scaled_gradient)),
        np.finfo(np.float64).tiny,
    )
    if (
        not np.all(np.isfinite(dense))
        or not np.all(np.isfinite(residual))
        or not np.isfinite(objective)
        or not np.isfinite(scale)
    ):
        raise FloatingPointError("contact-augmented Newton system became non-finite")
    symmetry_error = float(np.max(np.abs(dense - dense.T)))
    symmetry_scale = max(1.0, float(np.max(np.abs(dense))))
    if symmetry_error > 1e-10 * symmetry_scale:
        raise ValueError("contact-augmented Newton matrix lost symmetry")

    return {
        "matrix": dense,
        "rhs": rhs,
        "residual": residual,
        "free_nodes": free_nodes,
        "coordinate_scale": coordinate_scale,
        "objective": objective,
        "contact_energy": contact_energy,
        "contact_gradient": contact_gradient,
        "contact_hessian": contact_hessian,
        "scale": scale,
        "relative_residual": float(np.linalg.norm(residual) / scale),
        "contacts": contact_items,
    }


def solve_contact_augmented_spd(
    system: dict[str, np.ndarray | float | tuple[SegmentContact, ...]],
    *,
    true_residual_tolerance: float = 1e-9,
) -> tuple[np.ndarray, float]:
    """Solve the dense SPD reference system and verify its recomputed residual."""
    if not np.isfinite(true_residual_tolerance) or true_residual_tolerance <= 0.0:
        raise ValueError("true_residual_tolerance must be finite and positive")
    matrix = np.asarray(system["matrix"], dtype=np.float64)
    rhs = np.asarray(system["rhs"], dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or rhs.shape != (matrix.shape[0],):
        raise ValueError("contact-augmented matrix and rhs dimensions are incompatible")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(rhs)):
        raise ValueError("contact-augmented linear system must be finite")
    try:
        factor = np.linalg.cholesky(matrix)
        solution = np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))
    except np.linalg.LinAlgError as error:
        raise np.linalg.LinAlgError(
            "contact-augmented Gauss-Newton matrix is not positive definite"
        ) from error
    residual = matrix @ solution - rhs
    denominator = max(float(np.linalg.norm(rhs)), np.finfo(np.float64).tiny)
    relative_residual = float(np.linalg.norm(residual) / denominator)
    if not np.all(np.isfinite(solution)) or not np.isfinite(relative_residual):
        raise FloatingPointError("contact-augmented solve produced non-finite values")
    if relative_residual > true_residual_tolerance:
        raise ArithmeticError(
            f"contact-augmented true residual {relative_residual:.6e} exceeds "
            f"tolerance {true_residual_tolerance:.6e}"
        )
    return solution, relative_residual
