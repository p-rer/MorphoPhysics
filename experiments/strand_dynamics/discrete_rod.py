from __future__ import annotations

import math

import numpy as np


def _unit(vector: np.ndarray, name: str) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if not math.isfinite(length) or length <= 1e-12:
        raise ValueError(f"{name} must have a finite non-zero length")
    return vector / length


def _rotate_about_axis(vector: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return (
        cosine * vector
        + sine * np.cross(axis, vector)
        + (1.0 - cosine) * axis * float(np.dot(axis, vector))
    )


def _transport_director(
    director: np.ndarray,
    tangent_from: np.ndarray,
    tangent_to: np.ndarray,
) -> np.ndarray:
    cross = np.cross(tangent_from, tangent_to)
    cosine = float(np.clip(np.dot(tangent_from, tangent_to), -1.0, 1.0))
    sine = float(np.linalg.norm(cross))
    if cosine <= -1.0 + 1e-10:
        raise ValueError("adjacent rod tangents must not be antiparallel")
    if sine <= 1e-12:
        transported = director.copy()
    else:
        transported = (
            director
            + np.cross(cross, director)
            + np.cross(cross, np.cross(cross, director)) / (1.0 + cosine)
        )
    transported -= float(np.dot(transported, tangent_to)) * tangent_to
    return _unit(transported, "transported material director")


def _initial_director(tangent: np.ndarray, preferred: np.ndarray | None) -> np.ndarray:
    if preferred is None:
        basis = np.eye(3)[int(np.argmin(np.abs(tangent)))]
    else:
        basis = np.asarray(preferred, dtype=np.float64)
        if basis.shape != (3,) or not np.all(np.isfinite(basis)):
            raise ValueError("initial_director must be a finite 3D vector")
    projected = basis - float(np.dot(basis, tangent)) * tangent
    return _unit(projected, "initial_director projected onto the normal plane")


class DiscreteRod:
    """Discrete material-frame strain measurements for an elastic rod.

    The generalized configuration consists of vertex positions and one unwrapped
    material twist increment per interior joint. This class defines the discrete
    stretch, curvature, and twist strains and their elastic energy; it does not
    yet provide a time integrator or a nonlinear dynamics solver.
    """

    def __init__(
        self,
        positions: np.ndarray,
        *,
        initial_director: np.ndarray | None = None,
        initial_twist_angles: np.ndarray | None = None,
        axial_rigidity: float = 1.0,
        bending_rigidity: tuple[float, float] = (1.0, 1.0),
        torsional_rigidity: float = 1.0,
    ) -> None:
        points = np.asarray(positions, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
            raise ValueError("positions must have shape (n, 3), with n >= 3")
        if not np.all(np.isfinite(points)):
            raise ValueError("positions must contain only finite values")

        for name, value in (
            ("axial_rigidity", axial_rigidity),
            ("torsional_rigidity", torsional_rigidity),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        bending = np.asarray(bending_rigidity, dtype=np.float64)
        if bending.shape != (2,) or not np.all(np.isfinite(bending)) or np.any(bending <= 0.0):
            raise ValueError("bending_rigidity must contain two finite positive values")

        edges = np.diff(points, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths <= 1e-12):
            raise ValueError("adjacent rod vertices must not overlap")
        tangents = edges / lengths[:, None]

        joint_count = len(points) - 2
        twists = (
            np.zeros(joint_count, dtype=np.float64)
            if initial_twist_angles is None
            else np.asarray(initial_twist_angles, dtype=np.float64)
        )
        if twists.shape != (joint_count,) or not np.all(np.isfinite(twists)):
            raise ValueError("initial_twist_angles must be finite with one value per interior joint")

        self.rest_positions = points.copy()
        self.rest_lengths = lengths.copy()
        self.axial_rigidity = float(axial_rigidity)
        self.bending_rigidity = bending.copy()
        self.torsional_rigidity = float(torsional_rigidity)
        self.rest_twist_angles = twists.copy()
        self.initial_director = _initial_director(tangents[0], initial_director)
        self.rest_curvature = self._curvature_components(
            tangents, self._material_frames(tangents, twists, self.initial_director)
        )

    @staticmethod
    def _material_frames(
        tangents: np.ndarray,
        twist_angles: np.ndarray,
        initial_director: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        first = (
            _initial_director(tangents[0], initial_director)
            if initial_director is not None
            else None
        )
        if first is None:
            raise ValueError("an initial material director is required")
        director1 = np.empty_like(tangents)
        director2 = np.empty_like(tangents)
        director1[0] = first
        director2[0] = np.cross(tangents[0], director1[0])
        for joint, angle in enumerate(twist_angles):
            transported = _transport_director(
                director1[joint], tangents[joint], tangents[joint + 1]
            )
            director1[joint + 1] = _unit(
                _rotate_about_axis(transported, tangents[joint + 1], float(angle)),
                "material director",
            )
            director2[joint + 1] = np.cross(
                tangents[joint + 1], director1[joint + 1]
            )
        return director1, director2

    @staticmethod
    def _curvature_components(
        tangents: np.ndarray,
        frames: tuple[np.ndarray, np.ndarray],
    ) -> np.ndarray:
        director1, director2 = frames
        curvature = np.empty((len(tangents) - 1, 2), dtype=np.float64)
        for joint in range(len(tangents) - 1):
            first = tangents[joint]
            second = tangents[joint + 1]
            denominator = 1.0 + float(np.clip(np.dot(first, second), -1.0, 1.0))
            if denominator <= 1e-10:
                raise ValueError("adjacent rod tangents must not be antiparallel")
            curvature_binormal = 2.0 * np.cross(first, second) / denominator
            curvature[joint, 0] = 0.5 * float(
                np.dot(curvature_binormal, director2[joint] + director2[joint + 1])
            )
            curvature[joint, 1] = -0.5 * float(
                np.dot(curvature_binormal, director1[joint] + director1[joint + 1])
            )
        return curvature

    def strain_measures(
        self,
        positions: np.ndarray | None = None,
        *,
        initial_director: np.ndarray | None = None,
        twist_angles: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        points = self.rest_positions if positions is None else np.asarray(positions, dtype=np.float64)
        if points.shape != self.rest_positions.shape or not np.all(np.isfinite(points)):
            raise ValueError("positions must be finite and have the rest-position shape")
        edges = np.diff(points, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths <= 1e-12):
            raise ValueError("adjacent rod vertices must not overlap")
        tangents = edges / lengths[:, None]

        twists = (
            self.rest_twist_angles
            if twist_angles is None
            else np.asarray(twist_angles, dtype=np.float64)
        )
        if twists.shape != self.rest_twist_angles.shape or not np.all(np.isfinite(twists)):
            raise ValueError("twist_angles must be finite with one value per interior joint")

        director = self.initial_director if initial_director is None else np.asarray(
            initial_director, dtype=np.float64
        )
        frames = self._material_frames(tangents, twists, director)
        curvature = self._curvature_components(tangents, frames)
        return {
            "stretch": lengths - self.rest_lengths,
            "curvature": curvature - self.rest_curvature,
            "twist": twists - self.rest_twist_angles,
        }

    def elastic_energy(
        self,
        positions: np.ndarray | None = None,
        *,
        initial_director: np.ndarray | None = None,
        twist_angles: np.ndarray | None = None,
    ) -> dict[str, float]:
        strains = self.strain_measures(
            positions, initial_director=initial_director, twist_angles=twist_angles
        )
        joint_lengths = 0.5 * (self.rest_lengths[:-1] + self.rest_lengths[1:])
        stretch_energy = 0.5 * self.axial_rigidity * float(
            np.sum(strains["stretch"] ** 2 / self.rest_lengths)
        )
        curvature_energy = 0.5 * float(np.sum(
            (
                self.bending_rigidity[0] * strains["curvature"][:, 0] ** 2
                + self.bending_rigidity[1] * strains["curvature"][:, 1] ** 2
            ) / joint_lengths
        ))
        twist_energy = 0.5 * self.torsional_rigidity * float(
            np.sum(strains["twist"] ** 2 / joint_lengths)
        )
        return {
            "stretch": stretch_energy,
            "bend": curvature_energy,
            "twist": twist_energy,
            "total": stretch_energy + curvature_energy + twist_energy,
        }


    def stretch_energy_gradient(
        self,
        positions: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the exact gradient of axial stretch energy w.r.t. vertex positions."""
        points = self.rest_positions if positions is None else np.asarray(
            positions, dtype=np.float64
        )
        if points.shape != self.rest_positions.shape or not np.all(np.isfinite(points)):
            raise ValueError("positions must be finite and have the rest-position shape")
        edges = np.diff(points, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths <= 1e-12):
            raise ValueError("adjacent rod vertices must not overlap")

        axial_gradient = (
            self.axial_rigidity
            * (lengths - self.rest_lengths)
            / (self.rest_lengths * lengths)
        )
        edge_gradient = axial_gradient[:, None] * edges
        gradient = np.zeros_like(points)
        gradient[:-1] -= edge_gradient
        gradient[1:] += edge_gradient
        return gradient

    def twist_energy_gradient(
        self,
        twist_angles: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the exact gradient of torsional energy w.r.t. joint twist increments."""
        twists = (
            self.rest_twist_angles
            if twist_angles is None
            else np.asarray(twist_angles, dtype=np.float64)
        )
        if twists.shape != self.rest_twist_angles.shape or not np.all(np.isfinite(twists)):
            raise ValueError("twist_angles must be finite with one value per interior joint")
        joint_lengths = 0.5 * (self.rest_lengths[:-1] + self.rest_lengths[1:])
        return (
            self.torsional_rigidity
            * (twists - self.rest_twist_angles)
            / joint_lengths
        )

    def bending_energy_twist_gradient(
        self,
        positions: np.ndarray | None = None,
        *,
        initial_director: np.ndarray | None = None,
        twist_angles: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the exact bending-energy gradient w.r.t. joint twist increments.

        A joint twist increment rotates every downstream material frame about
        its local tangent. The angle derivative is accumulated with suffix
        sums, giving linear work in the number of rod segments.
        """
        points = self.rest_positions if positions is None else np.asarray(
            positions, dtype=np.float64
        )
        if points.shape != self.rest_positions.shape or not np.all(np.isfinite(points)):
            raise ValueError("positions must be finite and have the rest-position shape")

        edges = np.diff(points, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths <= 1e-12):
            raise ValueError("adjacent rod vertices must not overlap")
        tangents = edges / lengths[:, None]

        twists = (
            self.rest_twist_angles
            if twist_angles is None
            else np.asarray(twist_angles, dtype=np.float64)
        )
        if twists.shape != self.rest_twist_angles.shape or not np.all(np.isfinite(twists)):
            raise ValueError("twist_angles must be finite with one value per interior joint")

        director = (
            self.initial_director
            if initial_director is None
            else np.asarray(initial_director, dtype=np.float64)
        )
        frames = self._material_frames(tangents, twists, director)
        director1, director2 = frames

        joint_lengths = 0.5 * (self.rest_lengths[:-1] + self.rest_lengths[1:])
        curvature = self._curvature_components(tangents, frames)
        curvature_delta = curvature - self.rest_curvature
        curvature_gradient = (
            curvature_delta * self.bending_rigidity[None, :] / joint_lengths[:, None]
        )

        frame_from = np.empty_like(curvature)
        frame_to = np.empty_like(curvature)
        for joint in range(len(joint_lengths)):
            first = tangents[joint]
            second = tangents[joint + 1]
            denominator = 1.0 + float(np.clip(np.dot(first, second), -1.0, 1.0))
            if denominator <= 1e-10:
                raise ValueError("adjacent rod tangents must not be antiparallel")
            curvature_binormal = 2.0 * np.cross(first, second) / denominator

            from_derivative = np.array((
                0.5 * float(np.dot(
                    curvature_binormal,
                    np.cross(first, director2[joint]),
                )),
                -0.5 * float(np.dot(
                    curvature_binormal,
                    np.cross(first, director1[joint]),
                )),
            ))
            to_derivative = np.array((
                0.5 * float(np.dot(
                    curvature_binormal,
                    np.cross(second, director2[joint + 1]),
                )),
                -0.5 * float(np.dot(
                    curvature_binormal,
                    np.cross(second, director1[joint + 1]),
                )),
            ))
            frame_from[joint] = curvature_gradient[joint] * from_derivative
            frame_to[joint] = curvature_gradient[joint] * to_derivative

        from_scalar = np.sum(frame_from, axis=1)
        to_scalar = np.sum(frame_to, axis=1)
        suffix_from = np.cumsum(from_scalar[::-1])[::-1]
        suffix_to = np.cumsum(to_scalar[::-1])[::-1]
        gradient = suffix_to.copy()
        if gradient.size > 1:
            gradient[:-1] += suffix_from[1:]
        return gradient

    def elastic_twist_gradient(
        self,
        positions: np.ndarray | None = None,
        *,
        initial_director: np.ndarray | None = None,
        twist_angles: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the total elastic-energy gradient w.r.t. joint twist increments."""
        twists = (
            self.rest_twist_angles
            if twist_angles is None
            else np.asarray(twist_angles, dtype=np.float64)
        )
        return self.bending_energy_twist_gradient(
            positions,
            initial_director=initial_director,
            twist_angles=twists,
        ) + self.twist_energy_gradient(twists)


    @property
    def rest_material_phases(self) -> np.ndarray:
        """Absolute material phases relative to the first edge's rest director."""
        return np.cumsum(self.rest_twist_angles)

    @staticmethod
    def twist_increments_to_material_phases(
        twist_increments: np.ndarray,
    ) -> np.ndarray:
        increments = np.asarray(twist_increments, dtype=np.float64)
        if increments.ndim != 1 or not np.all(np.isfinite(increments)):
            raise ValueError("twist_increments must be a finite one-dimensional array")
        return np.cumsum(increments)

    @staticmethod
    def material_phases_to_twist_increments(
        material_phases: np.ndarray,
    ) -> np.ndarray:
        phases = np.asarray(material_phases, dtype=np.float64)
        if phases.ndim != 1 or not np.all(np.isfinite(phases)):
            raise ValueError("material_phases must be a finite one-dimensional array")
        return np.diff(np.concatenate(([0.0], phases)))

    @staticmethod
    def _reference_material_frames(
        tangents: np.ndarray,
        initial_director: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        director1 = np.empty_like(tangents)
        director2 = np.empty_like(tangents)
        director1[0] = _initial_director(tangents[0], initial_director)
        director2[0] = np.cross(tangents[0], director1[0])
        for joint in range(len(tangents) - 1):
            director1[joint + 1] = _transport_director(
                director1[joint], tangents[joint], tangents[joint + 1]
            )
            director2[joint + 1] = np.cross(
                tangents[joint + 1], director1[joint + 1]
            )
        return director1, director2

    @classmethod
    def _material_frames_from_phases(
        cls,
        tangents: np.ndarray,
        material_phases: np.ndarray,
        initial_director: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        phases = np.asarray(material_phases, dtype=np.float64)
        if phases.shape != (len(tangents) - 1,) or not np.all(np.isfinite(phases)):
            raise ValueError("material_phases must be finite with one value per interior edge")
        reference1, _ = cls._reference_material_frames(
            tangents, initial_director
        )
        absolute_phases = np.concatenate(([0.0], phases))
        director1 = np.empty_like(tangents)
        director2 = np.empty_like(tangents)
        for edge, phase in enumerate(absolute_phases):
            director1[edge] = _unit(
                _rotate_about_axis(
                    reference1[edge], tangents[edge], float(phase)
                ),
                "material director",
            )
            director2[edge] = np.cross(tangents[edge], director1[edge])
        return director1, director2

    def strain_measures_from_material_phases(
        self,
        positions: np.ndarray | None = None,
        *,
        initial_director: np.ndarray | None = None,
        material_phases: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        points = self.rest_positions if positions is None else np.asarray(
            positions, dtype=np.float64
        )
        if points.shape != self.rest_positions.shape or not np.all(np.isfinite(points)):
            raise ValueError("positions must be finite and have the rest-position shape")
        edges = np.diff(points, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths <= 1e-12):
            raise ValueError("adjacent rod vertices must not overlap")
        tangents = edges / lengths[:, None]
        phases = (
            self.rest_material_phases
            if material_phases is None
            else np.asarray(material_phases, dtype=np.float64)
        )
        if phases.shape != self.rest_twist_angles.shape or not np.all(np.isfinite(phases)):
            raise ValueError("material_phases must be finite with one value per interior edge")
        director = self.initial_director if initial_director is None else np.asarray(
            initial_director, dtype=np.float64
        )
        frames = self._material_frames_from_phases(
            tangents, phases, director
        )
        curvature = self._curvature_components(tangents, frames)
        return {
            "stretch": lengths - self.rest_lengths,
            "curvature": curvature - self.rest_curvature,
            "twist": self.material_phases_to_twist_increments(phases)
            - self.rest_twist_angles,
        }

    def elastic_energy_from_material_phases(
        self,
        positions: np.ndarray | None = None,
        *,
        initial_director: np.ndarray | None = None,
        material_phases: np.ndarray | None = None,
    ) -> dict[str, float]:
        strains = self.strain_measures_from_material_phases(
            positions,
            initial_director=initial_director,
            material_phases=material_phases,
        )
        joint_lengths = 0.5 * (self.rest_lengths[:-1] + self.rest_lengths[1:])
        stretch_energy = 0.5 * self.axial_rigidity * float(
            np.sum(strains["stretch"] ** 2 / self.rest_lengths)
        )
        bend_energy = 0.5 * float(np.sum(
            (
                self.bending_rigidity[0] * strains["curvature"][:, 0] ** 2
                + self.bending_rigidity[1] * strains["curvature"][:, 1] ** 2
            ) / joint_lengths
        ))
        twist_energy = 0.5 * self.torsional_rigidity * float(
            np.sum(strains["twist"] ** 2 / joint_lengths)
        )
        return {
            "stretch": stretch_energy,
            "bend": bend_energy,
            "twist": twist_energy,
            "total": stretch_energy + bend_energy + twist_energy,
        }

    def elastic_material_phase_gradient(
        self,
        positions: np.ndarray | None = None,
        *,
        initial_director: np.ndarray | None = None,
        material_phases: np.ndarray | None = None,
    ) -> np.ndarray:
        """Gradient in absolute edge-phase coordinates; fixed geometry gives a local tridiagonal twist Hessian."""
        points = self.rest_positions if positions is None else np.asarray(
            positions, dtype=np.float64
        )
        if points.shape != self.rest_positions.shape or not np.all(np.isfinite(points)):
            raise ValueError("positions must be finite and have the rest-position shape")
        edges = np.diff(points, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths <= 1e-12):
            raise ValueError("adjacent rod vertices must not overlap")
        tangents = edges / lengths[:, None]
        phases = (
            self.rest_material_phases
            if material_phases is None
            else np.asarray(material_phases, dtype=np.float64)
        )
        if phases.shape != self.rest_twist_angles.shape or not np.all(np.isfinite(phases)):
            raise ValueError("material_phases must be finite with one value per interior edge")
        director = self.initial_director if initial_director is None else np.asarray(
            initial_director, dtype=np.float64
        )
        frames = self._material_frames_from_phases(
            tangents, phases, director
        )
        director1, director2 = frames
        joint_lengths = 0.5 * (self.rest_lengths[:-1] + self.rest_lengths[1:])
        curvature = self._curvature_components(tangents, frames)
        curvature_delta = curvature - self.rest_curvature
        curvature_gradient = (
            curvature_delta * self.bending_rigidity[None, :] / joint_lengths[:, None]
        )

        from_contribution = np.empty(len(joint_lengths), dtype=np.float64)
        to_contribution = np.empty(len(joint_lengths), dtype=np.float64)
        for joint in range(len(joint_lengths)):
            first = tangents[joint]
            second = tangents[joint + 1]
            denominator = 1.0 + float(np.clip(np.dot(first, second), -1.0, 1.0))
            if denominator <= 1e-10:
                raise ValueError("adjacent rod tangents must not be antiparallel")
            curvature_binormal = 2.0 * np.cross(first, second) / denominator
            from_derivative = np.array((
                0.5 * float(np.dot(
                    curvature_binormal, np.cross(first, director2[joint])
                )),
                -0.5 * float(np.dot(
                    curvature_binormal, np.cross(first, director1[joint])
                )),
            ))
            to_derivative = np.array((
                0.5 * float(np.dot(
                    curvature_binormal, np.cross(second, director2[joint + 1])
                )),
                -0.5 * float(np.dot(
                    curvature_binormal, np.cross(second, director1[joint + 1])
                )),
            ))
            from_contribution[joint] = float(
                np.dot(curvature_gradient[joint], from_derivative)
            )
            to_contribution[joint] = float(
                np.dot(curvature_gradient[joint], to_derivative)
            )

        bend_gradient = to_contribution.copy()
        if bend_gradient.size > 1:
            bend_gradient[:-1] += from_contribution[1:]

        twist_strain = (
            self.material_phases_to_twist_increments(phases)
            - self.rest_twist_angles
        )
        torsion_joint_gradient = (
            self.torsional_rigidity * twist_strain / joint_lengths
        )
        torsion_gradient = torsion_joint_gradient.copy()
        if torsion_gradient.size > 1:
            torsion_gradient[:-1] -= torsion_joint_gradient[1:]
        return bend_gradient + torsion_gradient

    def elastic_material_phase_hessian_bands(
        self,
        positions: np.ndarray | None = None,
        *,
        initial_director: np.ndarray | None = None,
        material_phases: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return diagonal and upper bands of the exact fixed-geometry phase Hessian.

        The first edge phase is fixed to zero. The remaining phase coordinates
        are ordered along the rod, so the bending and torsional contributions
        couple only adjacent phase variables.
        """
        points = self.rest_positions if positions is None else np.asarray(
            positions, dtype=np.float64
        )
        if points.shape != self.rest_positions.shape or not np.all(np.isfinite(points)):
            raise ValueError("positions must be finite and have the rest-position shape")
        edges = np.diff(points, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths <= 1e-12):
            raise ValueError("adjacent rod vertices must not overlap")
        tangents = edges / lengths[:, None]
        phases = (
            self.rest_material_phases
            if material_phases is None
            else np.asarray(material_phases, dtype=np.float64)
        )
        if phases.shape != self.rest_twist_angles.shape or not np.all(np.isfinite(phases)):
            raise ValueError("material_phases must be finite with one value per interior edge")
        director = self.initial_director if initial_director is None else np.asarray(
            initial_director, dtype=np.float64
        )
        director1, director2 = self._material_frames_from_phases(
            tangents, phases, director
        )

        joint_lengths = 0.5 * (self.rest_lengths[:-1] + self.rest_lengths[1:])
        curvature = self._curvature_components(
            tangents, (director1, director2)
        )
        curvature_delta = curvature - self.rest_curvature
        coordinate_count = phases.size
        diagonal = np.zeros(coordinate_count, dtype=np.float64)
        upper = np.zeros(max(0, coordinate_count - 1), dtype=np.float64)

        for joint in range(coordinate_count):
            first = tangents[joint]
            second = tangents[joint + 1]
            denominator = 1.0 + float(np.clip(np.dot(first, second), -1.0, 1.0))
            if denominator <= 1e-10:
                raise ValueError("adjacent rod tangents must not be antiparallel")
            curvature_binormal = 2.0 * np.cross(first, second) / denominator
            weights = self.bending_rigidity / joint_lengths[joint]
            delta = curvature_delta[joint]

            def frame_derivatives(tangent, first_director, second_director):
                first_derivative = np.array((
                    0.5 * float(np.dot(
                        curvature_binormal, np.cross(tangent, second_director)
                    )),
                    -0.5 * float(np.dot(
                        curvature_binormal, np.cross(tangent, first_director)
                    )),
                ))
                second_derivative = np.array((
                    -0.5 * float(np.dot(curvature_binormal, second_director)),
                    0.5 * float(np.dot(curvature_binormal, first_director)),
                ))
                return first_derivative, second_derivative

            left_first, left_second = frame_derivatives(
                first, director1[joint], director2[joint]
            )
            right_first, right_second = frame_derivatives(
                second, director1[joint + 1], director2[joint + 1]
            )
            left_diagonal = float(
                np.dot(weights * left_first, left_first)
                + np.dot(weights * delta, left_second)
            )
            right_diagonal = float(
                np.dot(weights * right_first, right_first)
                + np.dot(weights * delta, right_second)
            )
            cross_diagonal = float(np.dot(weights * left_first, right_first))

            if joint == 0:
                diagonal[0] += right_diagonal
            else:
                left_index = joint - 1
                right_index = joint
                diagonal[left_index] += left_diagonal
                diagonal[right_index] += right_diagonal
                upper[left_index] += cross_diagonal

            torsion_weight = self.torsional_rigidity / joint_lengths[joint]
            diagonal[joint] += torsion_weight
            if joint > 0:
                diagonal[joint - 1] += torsion_weight
                upper[joint - 1] -= torsion_weight

        if not np.all(np.isfinite(diagonal)) or not np.all(np.isfinite(upper)):
            raise FloatingPointError("material-phase Hessian became non-finite")
        return diagonal, upper
