from __future__ import annotations

import math

import numpy as np


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))


def so3_exp(rotation_vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(rotation_vector, dtype=np.float64)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError("rotation_vector must be a finite 3D vector")
    angle = float(np.linalg.norm(vector))
    matrix = _skew(vector)
    if angle < 1e-4:
        angle_squared = angle * angle
        first = 1.0 - angle_squared / 6.0 + angle_squared**2 / 120.0
        second = 0.5 - angle_squared / 24.0 + angle_squared**2 / 720.0
        return np.eye(3) + first * matrix + second * (matrix @ matrix)
    return (
        np.eye(3)
        + (math.sin(angle) / angle) * matrix
        + ((1.0 - math.cos(angle)) / angle**2) * (matrix @ matrix)
    )


def so3_log(rotation: np.ndarray) -> np.ndarray:
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("rotation must be a finite 3x3 matrix")
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=2e-9, rtol=0.0):
        raise ValueError("rotation must be orthogonal")
    if not math.isclose(float(np.linalg.det(matrix)), 1.0, rel_tol=0.0, abs_tol=2e-9):
        raise ValueError("rotation must have determinant +1")

    cosine = float(np.clip((np.trace(matrix) - 1.0) * 0.5, -1.0, 1.0))
    vee = np.array((
        matrix[2, 1] - matrix[1, 2],
        matrix[0, 2] - matrix[2, 0],
        matrix[1, 0] - matrix[0, 1],
    ))
    sine = 0.5 * float(np.linalg.norm(vee))
    angle = math.atan2(sine, cosine)
    if angle < 1e-8:
        return 0.5 * vee
    if math.pi - angle < 1e-6:
        raise ValueError("SO(3) logarithm is ill-conditioned near angle pi")
    return (angle / (2.0 * math.sin(angle))) * vee


def _validate_rotations(rotations: np.ndarray, count: int, name: str) -> np.ndarray:
    values = np.asarray(rotations, dtype=np.float64)
    if values.shape != (count, 3, 3) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must have shape ({count}, 3, 3) and finite values")
    identity = np.broadcast_to(np.eye(3), values.shape)
    if not np.allclose(np.swapaxes(values, 1, 2) @ values, identity, atol=2e-9, rtol=0.0):
        raise ValueError(f"{name} must contain orthogonal matrices")
    if not np.allclose(np.linalg.det(values), 1.0, atol=2e-9, rtol=0.0):
        raise ValueError(f"{name} must contain proper rotations")
    return values.copy()


def _validate_stiffness(value: np.ndarray, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must be a finite 3x3 matrix")
    if not np.allclose(matrix, matrix.T, atol=1e-12, rtol=1e-12):
        raise ValueError(f"{name} must be symmetric")
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{name} must be positive definite") from error
    return matrix.copy()


class DiscreteCosseratRod:
    """Local nodal Cosserat-rod strain and energy reference model.

    Nodal rotations map material coordinates to world coordinates. Each edge
    contributes an energy depending only on its two endpoint configurations.
    This is a constitutive/kinematic reference, not a time integrator.
    """

    def __init__(
        self,
        rest_positions: np.ndarray,
        rest_rotations: np.ndarray | None = None,
        *,
        shear_stiffness: np.ndarray | None = None,
        curvature_stiffness: np.ndarray | None = None,
    ) -> None:
        positions = np.asarray(rest_positions, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3 or len(positions) < 2:
            raise ValueError("rest_positions must have shape (n, 3), n >= 2")
        if not np.all(np.isfinite(positions)):
            raise ValueError("rest_positions must be finite")
        edges = np.diff(positions, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths <= 1e-12):
            raise ValueError("adjacent rest positions must be distinct")

        if rest_rotations is None:
            rotations = np.broadcast_to(np.eye(3), (len(positions), 3, 3)).copy()
        else:
            rotations = _validate_rotations(rest_rotations, len(positions), "rest_rotations")

        default_shear = np.diag((1.0, 1.0, 1.0))
        default_curvature = np.diag((1.0, 1.0, 1.0))
        self.rest_positions = positions.copy()
        self.rest_rotations = rotations
        self.rest_lengths = lengths
        self.rest_shear = np.einsum("nij,nj->ni", np.swapaxes(rotations[:-1], 1, 2), edges) / lengths[:, None]
        self.rest_relative_rotations = np.swapaxes(rotations[:-1], 1, 2) @ rotations[1:]
        self.shear_stiffness = _validate_stiffness(
            default_shear if shear_stiffness is None else shear_stiffness,
            "shear_stiffness",
        )
        self.curvature_stiffness = _validate_stiffness(
            default_curvature if curvature_stiffness is None else curvature_stiffness,
            "curvature_stiffness",
        )

    def segment_strains(
        self,
        positions: np.ndarray | None = None,
        rotations: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        points = self.rest_positions if positions is None else np.asarray(positions, dtype=np.float64)
        if points.shape != self.rest_positions.shape or not np.all(np.isfinite(points)):
            raise ValueError("positions must be finite and have the rest-position shape")
        frames = self.rest_rotations if rotations is None else _validate_rotations(
            rotations, len(self.rest_positions), "rotations"
        )
        if rotations is None:
            frames = self.rest_rotations
        edges = np.diff(points, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths <= 1e-12):
            raise ValueError("adjacent positions must be distinct")
        body_edges = np.einsum("nji,nj->ni", frames[:-1], edges) / self.rest_lengths[:, None]
        shear = body_edges - self.rest_shear
        relative = np.swapaxes(frames[:-1], 1, 2) @ frames[1:]
        curvature = np.empty((len(edges), 3), dtype=np.float64)
        for index in range(len(edges)):
            delta = relative[index] @ self.rest_relative_rotations[index].T
            curvature[index] = so3_log(delta) / self.rest_lengths[index]
        return shear, curvature

    def segment_energies(
        self,
        positions: np.ndarray | None = None,
        rotations: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        shear, curvature = self.segment_strains(positions, rotations)
        shear_energy = 0.5 * self.rest_lengths * np.einsum(
            "ni,ij,nj->n", shear, self.shear_stiffness, shear
        )
        curvature_energy = 0.5 * self.rest_lengths * np.einsum(
            "ni,ij,nj->n", curvature, self.curvature_stiffness, curvature
        )

        # The rod's material third axis is the tangent axis. For diagonal
        # sectional stiffnesses, these are the four independently measurable
        # constitutive modes. Off-diagonal terms are reported separately so
        # the decomposition remains exact for a general symmetric stiffness.
        axial = 0.5 * self.rest_lengths * self.shear_stiffness[2, 2] * shear[:, 2] ** 2
        transverse_shear = 0.5 * self.rest_lengths * (
            self.shear_stiffness[0, 0] * shear[:, 0] ** 2
            + self.shear_stiffness[1, 1] * shear[:, 1] ** 2
        )
        bending = 0.5 * self.rest_lengths * (
            self.curvature_stiffness[0, 0] * curvature[:, 0] ** 2
            + self.curvature_stiffness[1, 1] * curvature[:, 1] ** 2
        )
        twist = 0.5 * self.rest_lengths * (
            self.curvature_stiffness[2, 2] * curvature[:, 2] ** 2
        )
        constitutive_coupling = (
            shear_energy + curvature_energy - axial - transverse_shear - bending - twist
        )
        return {
            "shear_stretch": shear_energy,
            "bend_twist": curvature_energy,
            "axial": axial,
            "transverse_shear": transverse_shear,
            "bending": bending,
            "twist": twist,
            "constitutive_coupling": constitutive_coupling,
            "total": shear_energy + curvature_energy,
        }

    def elastic_energy(
        self,
        positions: np.ndarray | None = None,
        rotations: np.ndarray | None = None,
    ) -> dict[str, float]:
        energies = self.segment_energies(positions, rotations)
        shear = float(np.sum(energies["shear_stretch"]))
        curvature = float(np.sum(energies["bend_twist"]))
        return {
            "shear_stretch": shear,
            "bend_twist": curvature,
            "axial": float(np.sum(energies["axial"])),
            "transverse_shear": float(np.sum(energies["transverse_shear"])),
            "bending": float(np.sum(energies["bending"])),
            "twist": float(np.sum(energies["twist"])),
            "constitutive_coupling": float(np.sum(energies["constitutive_coupling"])),
            "total": shear + curvature,
        }
