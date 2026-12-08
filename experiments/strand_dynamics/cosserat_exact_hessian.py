from __future__ import annotations

import numpy as np

from experiments.strand_dynamics.cosserat_analytic import (
    segment_strain_jacobians,
    so3_left_jacobian_inverse,
    so3_left_jacobian_inverse_directional_derivative,
)
from experiments.strand_dynamics.cosserat_rod import _skew, so3_log


def _vee_skew(matrix: np.ndarray) -> np.ndarray:
    """Inverse hat map for a skew-symmetric 3x3 matrix."""
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != (3, 3) or not np.all(np.isfinite(value)):
        raise ValueError("matrix must be a finite 3x3 matrix")
    scale = max(1.0, float(np.linalg.norm(value, ord=np.inf)))
    if float(np.linalg.norm(value + value.T, ord=np.inf)) > 2e-10 * scale:
        raise FloatingPointError("left-trivialized rotation differential lost skew symmetry")
    return np.array((value[2, 1], value[0, 2], value[1, 0]))


def element_strain_hessians(
    rod,
    positions: np.ndarray,
    rotations: np.ndarray,
) -> np.ndarray:
    """Return exact second derivatives of each element strain.

    The result has shape (edge_count, 6, 12, 12). The local coordinates are
    [dx_i, dtheta_i, dx_j, dtheta_j], with additive world translations and
    world-frame left rotational increments R(delta) = Exp(delta^) R.

    Strains are ordered as [shear/stretch, bend/twist]. No numerical
    symmetrization is applied: symmetry follows from the differentiated
    strain map and is checked by the energy-Hessian assembler.
    """
    points = np.asarray(positions, dtype=np.float64)
    frames = np.asarray(rotations, dtype=np.float64)
    jacobians = segment_strain_jacobians(rod, points, frames)
    edge_count = len(jacobians)
    result = np.zeros((edge_count, 6, 12, 12), dtype=np.float64)
    basis = np.eye(3)

    for edge in range(edge_count):
        length = float(rod.rest_lengths[edge])
        left_rotation = frames[edge]
        left_rotation_t = left_rotation.T
        world_edge = points[edge + 1] - points[edge]
        relative = (
            left_rotation_t
            @ frames[edge + 1]
            @ rod.rest_relative_rotations[edge].T
        )
        phi = so3_log(relative)
        inverse_left = so3_left_jacobian_inverse(phi)

        translations = np.zeros((12, 3), dtype=np.float64)
        left_rotations = np.zeros((12, 3), dtype=np.float64)
        right_rotations = np.zeros((12, 3), dtype=np.float64)
        for dof in range(12):
            if dof < 3:
                translations[dof] = -basis[dof]
            elif dof < 6:
                left_rotations[dof] = basis[dof - 3]
            elif dof < 9:
                translations[dof] = basis[dof - 6]
            else:
                right_rotations[dof] = basis[dof - 9]

        for row in range(12):
            left_row = _skew(left_rotations[row])
            right_row = _skew(right_rotations[row])
            relative_direction_row = left_rotation_t @ (
                right_rotations[row] - left_rotations[row]
            )
            for column in range(12):
                left_column = _skew(left_rotations[column])
                right_column = _skew(right_rotations[column])

                # Differentiate Exp(-dtheta_i)^T (x_j - x_i), including
                # rotation-translation mixed terms in the same chart.
                shear_second_world = (
                    0.5
                    * (left_row @ left_column + left_column @ left_row)
                    @ world_edge
                    - left_row @ translations[column]
                    - left_column @ translations[row]
                )
                result[edge, :3, row, column] = (
                    left_rotation_t @ shear_second_world / length
                )

                # Q = R_i^T R_j R_rest^T. The mixed derivative of
                # Q(delta) Q(0)^T, expressed in the left endpoint frame,
                # includes both endpoint exponential-map curvature and the
                # product term between their first derivatives.
                relative_second = (
                    0.5
                    * (
                        left_row @ left_column
                        + left_column @ left_row
                        + right_row @ right_column
                        + right_column @ right_row
                    )
                    - left_row @ right_column
                    - left_column @ right_row
                )
                relative_direction_column = left_rotation_t @ (
                    right_rotations[column] - left_rotations[column]
                )
                left_velocity_row_hat = _skew(relative_direction_row)
                left_velocity_column_hat = _skew(relative_direction_column)
                derivative_velocity_hat = (
                    left_rotation_t @ relative_second @ left_rotation
                    - left_velocity_row_hat @ left_velocity_column_hat
                )
                derivative_velocity = _vee_skew(derivative_velocity_hat)

                phi_direction_column = (
                    inverse_left @ relative_direction_column
                )
                curvature_second = (
                    so3_left_jacobian_inverse_directional_derivative(
                        phi, phi_direction_column
                    )
                    @ relative_direction_row
                    + inverse_left @ derivative_velocity
                )
                result[edge, 3:, row, column] = curvature_second / length

    if not np.all(np.isfinite(result)):
        raise FloatingPointError("non-finite element strain Hessian")
    return result


def exact_element_hessians(
    rod,
    positions: np.ndarray,
    rotations: np.ndarray,
) -> np.ndarray:
    """Return exact 12x12 element energy Hessians in the local tangent chart.

    For E_e = L_e/2 * epsilon_e.T K epsilon_e, this assembles
    L_e * (J_e.T K J_e + sum_a (K epsilon_e)_a Hessian(epsilon_e[a])).
    Exact Hessians need not be positive semidefinite away from rest.
    """
    points = np.asarray(positions, dtype=np.float64)
    frames = np.asarray(rotations, dtype=np.float64)
    jacobians = segment_strain_jacobians(rod, points, frames)
    strain_hessians = element_strain_hessians(rod, points, frames)
    shear, curvature = rod.segment_strains(points, frames)

    stiffness = np.zeros((6, 6), dtype=np.float64)
    stiffness[:3, :3] = rod.shear_stiffness
    stiffness[3:, 3:] = rod.curvature_stiffness
    result = np.empty((len(jacobians), 12, 12), dtype=np.float64)

    for edge in range(len(jacobians)):
        strain = np.concatenate((shear[edge], curvature[edge]))
        weighted_strain = stiffness @ strain
        gauss_newton = jacobians[edge].T @ stiffness @ jacobians[edge]
        curvature_correction = np.tensordot(
            weighted_strain, strain_hessians[edge], axes=(0, 0)
        )
        block = float(rod.rest_lengths[edge]) * (
            gauss_newton + curvature_correction
        )
        scale = max(1.0, float(np.linalg.norm(block, ord=np.inf)))
        asymmetry = float(np.linalg.norm(block - block.T, ord=np.inf))
        if asymmetry > 5e-10 * scale:
            raise FloatingPointError(
                "analytic element Hessian lost symmetry; "
                f"relative asymmetry={asymmetry / scale:.3e}"
            )
        result[edge] = block

    if not np.all(np.isfinite(result)):
        raise FloatingPointError("non-finite exact element energy Hessian")
    return result


def assemble_exact_hessian(
    rod,
    positions: np.ndarray,
    rotations: np.ndarray,
) -> np.ndarray:
    """Assemble the exact dense small-system Hessian from path-local blocks."""
    element_blocks = exact_element_hessians(rod, positions, rotations)
    node_count = len(rod.rest_positions)
    result = np.zeros((6 * node_count, 6 * node_count), dtype=np.float64)
    for edge, block in enumerate(element_blocks):
        start = 6 * edge
        result[start : start + 12, start : start + 12] += block

    scale = max(1.0, float(np.linalg.norm(result, ord=np.inf)))
    asymmetry = float(np.linalg.norm(result - result.T, ord=np.inf))
    if asymmetry > 5e-10 * scale:
        raise FloatingPointError(
            "assembled exact Hessian lost symmetry; "
            f"relative asymmetry={asymmetry / scale:.3e}"
        )
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("non-finite assembled exact Hessian")
    return result
