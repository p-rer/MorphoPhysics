from __future__ import annotations

import numpy as np

from experiments.strand_dynamics.cosserat_rod import _skew, so3_log


def so3_left_jacobian_inverse(rotation_vector: np.ndarray) -> np.ndarray:
    """Inverse left Jacobian of SO(3), away from the logarithm cut locus."""
    phi = np.asarray(rotation_vector, dtype=np.float64)
    if phi.shape != (3,) or not np.all(np.isfinite(phi)):
        raise ValueError("rotation_vector must be a finite 3D vector")
    angle = float(np.linalg.norm(phi))
    cross = _skew(phi)
    if angle < 1e-5:
        # Series: I - 1/2 [phi] + 1/12 [phi]^2 + O(angle^4).
        return np.eye(3) - 0.5 * cross + (1.0 / 12.0) * (cross @ cross)
    if np.pi - angle < 1e-6:
        raise ValueError("SO(3) left Jacobian is ill-conditioned near angle pi")
    coefficient = 1.0 / angle**2 - (1.0 + np.cos(angle)) / (
        2.0 * angle * np.sin(angle)
    )
    return np.eye(3) - 0.5 * cross + coefficient * (cross @ cross)


def so3_left_jacobian_inverse_directional_derivative(
    rotation_vector: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    """Directional derivative D(J_l(phi)^-1)[direction] in the principal chart."""
    phi = np.asarray(rotation_vector, dtype=np.float64)
    tangent = np.asarray(direction, dtype=np.float64)
    if phi.shape != (3,) or not np.all(np.isfinite(phi)):
        raise ValueError("rotation_vector must be a finite 3D vector")
    if tangent.shape != (3,) or not np.all(np.isfinite(tangent)):
        raise ValueError("direction must be a finite 3D vector")

    angle = float(np.linalg.norm(phi))
    if np.pi - angle < 1e-6:
        raise ValueError("SO(3) logarithm is ill-conditioned near angle pi")
    cross = _skew(phi)
    direction_cross = _skew(tangent)
    if angle < 1e-3:
        angle_squared = angle * angle
        coefficient = (
            1.0 / 12.0
            + angle_squared / 720.0
            + angle_squared**2 / 30240.0
        )
        coefficient_derivative_over_angle = (
            1.0 / 360.0
            + angle_squared / 7560.0
            + angle_squared**2 / 201600.0
        )
    else:
        half = 0.5 * angle
        cotangent = np.cos(half) / np.sin(half)
        cosecant_squared = 1.0 / np.sin(half)**2
        coefficient = 1.0 / angle**2 - cotangent / (2.0 * angle)
        coefficient_derivative_over_angle = (
            -2.0 / angle**4
            + cotangent / (2.0 * angle**3)
            + cosecant_squared / (4.0 * angle**2)
        )

    radial_derivative = float(np.dot(phi, tangent)) * coefficient_derivative_over_angle
    result = (
        -0.5 * direction_cross
        + radial_derivative * (cross @ cross)
        + coefficient * (direction_cross @ cross + cross @ direction_cross)
    )
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("non-finite SO(3) inverse-Jacobian derivative")
    return result


def segment_strain_jacobians(
    rod,
    positions: np.ndarray,
    rotations: np.ndarray,
) -> np.ndarray:
    """Return exact element strain Jacobians in endpoint [dx, dtheta] coordinates.

    The result has shape (edge_count, 6, 12). Each strain is ordered as
    [three shear/stretch components, three curvature/twist components].
    Rotational increments are world-frame left increments:
    R_i(delta) = Exp(delta_theta_i) R_i.
    """
    points = np.asarray(positions, dtype=np.float64)
    frames = np.asarray(rotations, dtype=np.float64)
    count = len(rod.rest_positions)
    if points.shape != (count, 3) or not np.all(np.isfinite(points)):
        raise ValueError("positions must be finite and match the rod node count")
    if frames.shape != (count, 3, 3) or not np.all(np.isfinite(frames)):
        raise ValueError("rotations must be finite and match the rod node count")
    # Reuse the rod's strict SO(3) validation and the exact constitutive strain.
    shear, curvature = rod.segment_strains(points, frames)
    jacobians = np.zeros((count - 1, 6, 12), dtype=np.float64)
    for edge in range(count - 1):
        length = float(rod.rest_lengths[edge])
        rotation_t = frames[edge].T
        world_edge = points[edge + 1] - points[edge]
        relative = frames[edge].T @ frames[edge + 1] @ rod.rest_relative_rotations[edge].T
        phi = so3_log(relative)
        log_jacobian = so3_left_jacobian_inverse(phi) @ rotation_t / length

        # Shear derivative with respect to endpoint translations.
        jacobians[edge, :3, :3] = -rotation_t / length
        jacobians[edge, :3, 6:9] = rotation_t / length
        # d(R_i^T e)/d(theta_i) = R_i^T [e] for a world-frame left increment.
        jacobians[edge, :3, 3:6] = rotation_t @ _skew(world_edge) / length

        # d Log(R_i^T R_j R_rest^T) = J_l(phi)^-1 R_i^T (dtheta_j-dtheta_i).
        jacobians[edge, 3:, 3:6] = -log_jacobian
        jacobians[edge, 3:, 9:12] = log_jacobian

    if not np.all(np.isfinite(jacobians)):
        raise FloatingPointError("non-finite analytic strain Jacobian")
    return jacobians


def analytic_energy_gradient(
    rod,
    positions: np.ndarray,
    rotations: np.ndarray,
) -> np.ndarray:
    """Assemble the exact first derivative of the current quadratic edge energy."""
    shear, curvature = rod.segment_strains(positions, rotations)
    jacobians = segment_strain_jacobians(rod, positions, rotations)
    gradient = np.zeros((len(rod.rest_positions), 6), dtype=np.float64)
    stiffness = np.zeros((6, 6), dtype=np.float64)
    stiffness[:3, :3] = rod.shear_stiffness
    stiffness[3:, 3:] = rod.curvature_stiffness
    for edge, jacobian in enumerate(jacobians):
        strain = np.concatenate((shear[edge], curvature[edge]))
        local_gradient = rod.rest_lengths[edge] * jacobian.T @ stiffness @ strain
        gradient[edge] += local_gradient[:6]
        gradient[edge + 1] += local_gradient[6:]
    if not np.all(np.isfinite(gradient)):
        raise FloatingPointError("non-finite analytic energy gradient")
    return gradient


def gauss_newton_element_hessians(
    rod,
    positions: np.ndarray,
    rotations: np.ndarray,
) -> np.ndarray:
    """Return PSD Gauss-Newton element blocks; these are not exact Hessians."""
    jacobians = segment_strain_jacobians(rod, positions, rotations)
    stiffness = np.zeros((6, 6), dtype=np.float64)
    stiffness[:3, :3] = rod.shear_stiffness
    stiffness[3:, 3:] = rod.curvature_stiffness
    result = np.empty((len(jacobians), 12, 12), dtype=np.float64)
    for edge, jacobian in enumerate(jacobians):
        result[edge] = rod.rest_lengths[edge] * jacobian.T @ stiffness @ jacobian
        result[edge] = 0.5 * (result[edge] + result[edge].T)
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("non-finite Gauss-Newton element Hessian")
    return result


def assemble_gauss_newton_hessian(
    rod,
    positions: np.ndarray,
    rotations: np.ndarray,
) -> np.ndarray:
    """Assemble the dense small-system reference matrix from local GN blocks."""
    element_blocks = gauss_newton_element_hessians(rod, positions, rotations)
    dofs = 6 * len(rod.rest_positions)
    result = np.zeros((dofs, dofs), dtype=np.float64)
    for edge, block in enumerate(element_blocks):
        start = 6 * edge
        indices = slice(start, start + 12)
        result[indices, indices] += block
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("non-finite assembled Gauss-Newton matrix")
    return result
