from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from .linear_chain import LinearSolveResult, SolverConvergenceError, conjugate_gradient


@dataclass(frozen=True)
class PreparedPreconditioner:
    """A preconditioner action prepared for one lattice operator and timestep."""

    owner_id: int
    dt: float
    name: str
    apply: Callable[[np.ndarray], np.ndarray]


class TriangularSpringLattice:
    """Linearized central-force springs on a two-dimensional triangular lattice."""

    def __init__(
        self,
        nx: int,
        ny: int,
        masses: np.ndarray,
        edge_stiffness: float | np.ndarray,
        positions: np.ndarray,
        velocities: np.ndarray,
        *,
        mass_damping: float = 0.0,
        stiffness_damping: float = 0.0,
        tolerance: float = 1e-10,
        max_iterations: int | None = None,
        directional_stiffness: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        if nx < 2 or ny < 2:
            raise ValueError("nx and ny must both be at least two")
        count = nx * ny
        m = np.asarray(masses, dtype=np.float64)
        x = np.asarray(positions, dtype=np.float64)
        v = np.asarray(velocities, dtype=np.float64)
        if m.shape != (count,) or x.shape != (count, 2) or v.shape != x.shape:
            raise ValueError("masses must have shape (nx*ny,) and state arrays must have shape (nx*ny, 2)")
        if not all(np.all(np.isfinite(a)) for a in (m, x, v)):
            raise ValueError("masses and initial state must be finite")
        if np.any(m <= 0.0):
            raise ValueError("masses must be strictly positive")
        if not math.isfinite(mass_damping) or mass_damping < 0.0:
            raise ValueError("mass_damping must be finite and non-negative")
        if not math.isfinite(stiffness_damping) or stiffness_damping < 0.0:
            raise ValueError("stiffness_damping must be finite and non-negative")
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("tolerance must be finite and greater than zero")
        if max_iterations is not None and max_iterations < 1:
            raise ValueError("max_iterations must be positive")

        edge_i: list[int] = []
        edge_j: list[int] = []
        directions: list[tuple[float, float]] = []
        diagonal = (0.5, math.sqrt(3.0) * 0.5)
        cross_diagonal = (-0.5, math.sqrt(3.0) * 0.5)

        for row in range(ny):
            for column in range(nx):
                node = row * nx + column
                if column + 1 < nx:
                    edge_i.append(node)
                    edge_j.append(node + 1)
                    directions.append((1.0, 0.0))
                if row + 1 < ny:
                    edge_i.append(node)
                    edge_j.append(node + nx)
                    directions.append(diagonal)
                if column > 0 and row + 1 < ny:
                    edge_i.append(node)
                    edge_j.append(node + nx - 1)
                    directions.append(cross_diagonal)

        self.nx = nx
        self.ny = ny
        self.node_count = count
        self.masses = m.copy()
        self.edge_i = np.asarray(edge_i, dtype=np.int64)
        self.edge_j = np.asarray(edge_j, dtype=np.int64)
        self.directions = np.asarray(directions, dtype=np.float64)
        stiffness = np.asarray(edge_stiffness, dtype=np.float64)
        if stiffness.ndim == 0:
            stiffness = np.full(len(edge_i), float(stiffness), dtype=np.float64)
        if stiffness.shape != (len(edge_i),) or not np.all(np.isfinite(stiffness)):
            raise ValueError("edge_stiffness must be a finite scalar or an array with one value per edge")
        if np.any(stiffness < 0.0):
            raise ValueError("edge stiffnesses must be non-negative")
        directional = np.asarray(directional_stiffness, dtype=np.float64)
        if directional.shape != (3,) or not np.all(np.isfinite(directional)) or np.any(directional <= 0.0):
            raise ValueError("directional_stiffness must contain three finite, strictly positive factors")
        self.edge_orientation = np.where(
            np.isclose(self.directions[:, 0], 1.0),
            0,
            np.where(self.directions[:, 0] > 0.0, 1, 2),
        )
        self.directional_stiffness = directional.copy()
        self.edge_stiffness = stiffness * directional[self.edge_orientation]
        self.mass_damping = float(mass_damping)
        self.stiffness_damping = float(stiffness_damping)
        self.tolerance = float(tolerance)
        self.max_iterations = max_iterations
        self.positions = x.copy()
        self.velocities = v.copy()
        self.steps = 0

        self.stiffness_diagonal_blocks = np.zeros((count, 2, 2), dtype=np.float64)
        edge_blocks = self.edge_stiffness[:, None, None] * (
            self.directions[:, :, None] * self.directions[:, None, :]
        )
        np.add.at(self.stiffness_diagonal_blocks, self.edge_i, edge_blocks)
        np.add.at(self.stiffness_diagonal_blocks, self.edge_j, edge_blocks)

        initial_energy = self.energy()
        if not math.isfinite(initial_energy):
            raise ValueError("initial state energy must be finite")

    @property
    def degree_of_freedom_count(self) -> int:
        return 2 * self.node_count

    def stiffness_matvec(self, vector: np.ndarray) -> np.ndarray:
        values = np.asarray(vector, dtype=np.float64)
        if values.shape != (self.node_count, 2):
            raise ValueError("vector must have shape (nx*ny, 2)")
        delta = values[self.edge_j] - values[self.edge_i]
        strain = np.einsum("ij,ij->i", delta, self.directions)
        edge_force = (self.edge_stiffness * strain)[:, None] * self.directions
        result = np.zeros_like(values)
        np.add.at(result, self.edge_i, -edge_force)
        np.add.at(result, self.edge_j, edge_force)
        return result

    def stiffness_energy(self, positions: np.ndarray | None = None) -> float:
        values = self.positions if positions is None else np.asarray(positions, dtype=np.float64)
        if values.shape != (self.node_count, 2):
            raise ValueError("positions must have shape (nx*ny, 2)")
        delta = values[self.edge_j] - values[self.edge_i]
        strain = np.einsum("ij,ij->i", delta, self.directions)
        return 0.5 * float(np.dot(self.edge_stiffness, strain * strain))

    def energy(self) -> float:
        kinetic = 0.5 * float(np.sum(self.masses[:, None] * self.velocities * self.velocities))
        return kinetic + self.stiffness_energy()

    def _system_matvec(self, vector: np.ndarray, dt: float) -> np.ndarray:
        values = vector.reshape(self.node_count, 2)
        stiffness_vector = self.stiffness_matvec(values)
        damping_vector = (
            self.mass_damping * self.masses[:, None] * values
            + self.stiffness_damping * stiffness_vector
        )
        result = (
            self.masses[:, None] * values
            + dt * damping_vector
            + dt * dt * stiffness_vector
        )
        return result.reshape(-1)

    def _system_diagonal(self, dt: float) -> np.ndarray:
        stiffness_diagonal = np.diagonal(
            self.stiffness_diagonal_blocks, axis1=1, axis2=2
        )
        return (
            self.masses[:, None] * (1.0 + dt * self.mass_damping)
            + (dt * self.stiffness_damping + dt * dt) * stiffness_diagonal
        ).reshape(-1)

    def _system_diagonal_blocks(self, dt: float) -> np.ndarray:
        identity = np.eye(2, dtype=np.float64)
        return (
            self.masses[:, None, None] * (1.0 + dt * self.mass_damping) * identity[None, :, :]
            + (dt * self.stiffness_damping + dt * dt) * self.stiffness_diagonal_blocks
        )

    def _block_jacobi(self, dt: float):
        blocks = self._system_diagonal_blocks(dt)
        a = blocks[:, 0, 0]
        b = blocks[:, 0, 1]
        c = blocks[:, 1, 1]
        determinant = a * c - b * b
        if not np.all(np.isfinite(determinant)) or np.any(determinant <= 0.0):
            raise ArithmeticError("block-Jacobi diagonal blocks are not positive definite")

        def apply(residual: np.ndarray) -> np.ndarray:
            values = residual.reshape(self.node_count, 2)
            result = np.empty_like(values)
            result[:, 0] = (c * values[:, 0] - b * values[:, 1]) / determinant
            result[:, 1] = (a * values[:, 1] - b * values[:, 0]) / determinant
            return result.reshape(-1)

        return apply

    def _line_nodes(self, orientation: int) -> list[np.ndarray]:
        if orientation == 0:
            return [
                np.arange(row * self.nx, (row + 1) * self.nx, dtype=np.int64)
                for row in range(self.ny)
            ]
        if orientation == 1:
            return [
                np.arange(column, self.node_count, self.nx, dtype=np.int64)
                for column in range(self.nx)
            ]
        if orientation == 2:
            lines = []
            for diagonal in range(self.nx + self.ny - 1):
                nodes = [
                    row * self.nx + diagonal - row
                    for row in range(self.ny)
                    if 0 <= diagonal - row < self.nx
                ]
                lines.append(np.asarray(nodes, dtype=np.int64))
            return lines
        raise ValueError("orientation must be 0, 1, or 2")

    def _line_block_jacobi(self, dt: float, orientation: int):
        if orientation not in (0, 1, 2):
            raise ValueError("orientation must be 0, 1, or 2")
        scale = dt * self.stiffness_damping + dt * dt
        diagonal_blocks = self._system_diagonal_blocks(dt)
        edge_lookup = {
            (int(self.edge_i[index]), int(self.edge_j[index])): index
            for index in np.flatnonzero(self.edge_orientation == orientation)
        }
        lines = []
        for nodes in self._line_nodes(orientation):
            diagonal = diagonal_blocks[nodes].copy()
            off_diagonal = np.empty((max(nodes.size - 1, 0), 2, 2), dtype=np.float64)
            for index, (first, second) in enumerate(zip(nodes[:-1], nodes[1:])):
                edge = edge_lookup.get((int(first), int(second)))
                if edge is None:
                    raise ArithmeticError("line partition does not match the selected spring family")
                direction = self.directions[edge]
                off_diagonal[index] = (
                    -scale * self.edge_stiffness[edge]
                    * np.outer(direction, direction)
                )
            lines.append((nodes, diagonal, off_diagonal))

        def apply(residual: np.ndarray) -> np.ndarray:
            values = np.asarray(residual, dtype=np.float64).reshape(self.node_count, 2)
            result = np.empty_like(values)
            for nodes, diagonal, off_diagonal in lines:
                length = nodes.size
                schur = diagonal.copy()
                reduced_rhs = values[nodes].copy()
                for index in range(length - 1):
                    solved_off_diagonal = np.linalg.solve(schur[index], off_diagonal[index])
                    solved_rhs = np.linalg.solve(schur[index], reduced_rhs[index])
                    schur[index + 1] -= off_diagonal[index].T @ solved_off_diagonal
                    reduced_rhs[index + 1] -= off_diagonal[index].T @ solved_rhs
                    schur[index + 1] = 0.5 * (schur[index + 1] + schur[index + 1].T)
                    if not np.all(np.isfinite(schur[index + 1])) or not np.all(
                        np.isfinite(reduced_rhs[index + 1])
                    ):
                        raise FloatingPointError("block line elimination became non-finite")

                line_result = np.empty((length, 2), dtype=np.float64)
                line_result[-1] = np.linalg.solve(schur[-1], reduced_rhs[-1])
                for index in range(length - 2, -1, -1):
                    line_rhs = reduced_rhs[index] - off_diagonal[index] @ line_result[index + 1]
                    line_result[index] = np.linalg.solve(schur[index], line_rhs)
                if not np.all(np.isfinite(line_result)):
                    raise FloatingPointError("block line solve became non-finite")
                result[nodes] = line_result
            return result.reshape(-1)

        return apply

    def _coarse_grid_map(self, aggregate_size: int = 2) -> tuple[np.ndarray, int]:
        if aggregate_size < 1:
            raise ValueError("aggregate_size must be positive")
        coarse_nx = (self.nx + aggregate_size - 1) // aggregate_size
        coarse_ny = (self.ny + aggregate_size - 1) // aggregate_size
        rows, columns = np.divmod(np.arange(self.node_count), self.nx)
        groups = (rows // aggregate_size) * coarse_nx + columns // aggregate_size
        return groups.astype(np.int64), coarse_nx * coarse_ny

    def _galerkin_coarse_matrix(
        self,
        dt: float,
        node_groups: np.ndarray,
        coarse_node_count: int,
    ) -> np.ndarray:
        if node_groups.shape != (self.node_count,):
            raise ValueError("node_groups must have one entry per fine-grid node")
        if np.any(node_groups < 0) or np.any(node_groups >= coarse_node_count):
            raise ValueError("node_groups contain an invalid coarse-grid index")
        matrix = np.zeros(
            (2 * coarse_node_count, 2 * coarse_node_count), dtype=np.float64
        )
        coarse_masses = np.bincount(
            node_groups, weights=self.masses, minlength=coarse_node_count
        )
        mass_scale = 1.0 + dt * self.mass_damping
        for group, mass in enumerate(coarse_masses):
            block = slice(2 * group, 2 * group + 2)
            matrix[block, block] += mass_scale * mass * np.eye(2)

        stiffness_scale = dt * self.stiffness_damping + dt * dt
        for edge, (fine_i, fine_j) in enumerate(zip(self.edge_i, self.edge_j)):
            coarse_i = int(node_groups[fine_i])
            coarse_j = int(node_groups[fine_j])
            if coarse_i == coarse_j:
                continue
            block_i = slice(2 * coarse_i, 2 * coarse_i + 2)
            block_j = slice(2 * coarse_j, 2 * coarse_j + 2)
            kdd = (
                stiffness_scale
                * self.edge_stiffness[edge]
                * np.outer(self.directions[edge], self.directions[edge])
            )
            matrix[block_i, block_i] += kdd
            matrix[block_j, block_j] += kdd
            matrix[block_i, block_j] -= kdd
            matrix[block_j, block_i] -= kdd

        if not np.all(np.isfinite(matrix)):
            raise FloatingPointError("Galerkin coarse matrix became non-finite")
        return 0.5 * (matrix + matrix.T)

    def _two_level_block_jacobi(self, dt: float, aggregate_size: int = 2):
        node_groups, coarse_node_count = self._coarse_grid_map(aggregate_size)
        coarse_matrix = self._galerkin_coarse_matrix(
            dt, node_groups, coarse_node_count
        )
        try:
            np.linalg.cholesky(coarse_matrix)
            coarse_inverse = np.linalg.solve(
                coarse_matrix, np.eye(coarse_matrix.shape[0], dtype=np.float64)
            )
        except np.linalg.LinAlgError as error:
            raise ArithmeticError(
                "Galerkin coarse matrix is not numerically positive definite"
            ) from error
        coarse_inverse = 0.5 * (coarse_inverse + coarse_inverse.T)
        if not np.all(np.isfinite(coarse_inverse)):
            raise FloatingPointError("Galerkin coarse inverse became non-finite")
        local_apply = self._block_jacobi(dt)

        def apply(residual: np.ndarray) -> np.ndarray:
            values = np.asarray(residual, dtype=np.float64)
            if values.shape != (self.degree_of_freedom_count,) or not np.all(
                np.isfinite(values)
            ):
                raise ValueError("residual must be a finite vector matching the lattice DOFs")
            coarse_rhs = np.zeros((coarse_node_count, 2), dtype=np.float64)
            np.add.at(
                coarse_rhs, node_groups, values.reshape(self.node_count, 2)
            )
            coarse_correction = (
                coarse_inverse @ coarse_rhs.reshape(-1)
            ).reshape(coarse_node_count, 2)
            fine_correction = coarse_correction[node_groups].reshape(-1)
            result = local_apply(values) + fine_correction
            if not np.all(np.isfinite(result)):
                raise FloatingPointError("two-level preconditioner became non-finite")
            return result

        return apply

    def _multilevel_block_jacobi(
        self,
        dt: float,
        aggregate_sizes: tuple[int, ...] = (2, 4, 8),
        coarse_weight: float = 1.0,
    ):
        if not math.isfinite(coarse_weight) or coarse_weight < 0.0:
            raise ValueError("coarse_weight must be finite and non-negative")
        if not aggregate_sizes or any(
            not isinstance(size, int) or isinstance(size, bool) or size <= 1
            for size in aggregate_sizes
        ):
            raise ValueError("aggregate_sizes must contain integers greater than one")
        if tuple(sorted(set(aggregate_sizes))) != aggregate_sizes:
            raise ValueError("aggregate_sizes must be strictly increasing")

        mass_scale = 1.0 + dt * self.mass_damping
        stiffness_scale = dt * self.stiffness_damping + dt * dt
        levels = []
        for aggregate_size in aggregate_sizes:
            node_groups, coarse_count = self._coarse_grid_map(aggregate_size)
            coarse_masses = np.bincount(
                node_groups, weights=self.masses, minlength=coarse_count
            )
            coarse_blocks = (
                mass_scale * coarse_masses[:, None, None] * np.eye(2)
            )
            for edge, (fine_i, fine_j) in enumerate(zip(self.edge_i, self.edge_j)):
                coarse_i = int(node_groups[fine_i])
                coarse_j = int(node_groups[fine_j])
                if coarse_i == coarse_j:
                    continue
                kdd = (
                    stiffness_scale
                    * self.edge_stiffness[edge]
                    * np.outer(self.directions[edge], self.directions[edge])
                )
                coarse_blocks[coarse_i] += kdd
                coarse_blocks[coarse_j] += kdd
            if not np.all(np.isfinite(coarse_blocks)):
                raise FloatingPointError("coarse block diagonal became non-finite")
            try:
                np.linalg.cholesky(coarse_blocks)
                inverse_blocks = np.linalg.inv(coarse_blocks)
            except np.linalg.LinAlgError as error:
                raise ArithmeticError(
                    "coarse block-Jacobi diagonal is not numerically positive definite"
                ) from error
            if not np.all(np.isfinite(inverse_blocks)):
                raise FloatingPointError("coarse block inverse became non-finite")
            levels.append((node_groups, inverse_blocks))

        fine_apply = self._block_jacobi(dt)

        def apply(residual: np.ndarray) -> np.ndarray:
            values = np.asarray(residual, dtype=np.float64)
            if values.shape != (self.degree_of_freedom_count,) or not np.all(
                np.isfinite(values)
            ):
                raise ValueError("residual must be a finite vector matching the lattice DOFs")
            fine_values = values.reshape(self.node_count, 2)
            result = fine_apply(values)
            for node_groups, inverse_blocks in levels:
                coarse_rhs = np.zeros(
                    (inverse_blocks.shape[0], 2), dtype=np.float64
                )
                np.add.at(coarse_rhs, node_groups, fine_values)
                coarse_correction = np.einsum(
                    "nij,nj->ni", inverse_blocks, coarse_rhs
                )
                result += coarse_weight * coarse_correction[node_groups].reshape(-1)
            if not np.all(np.isfinite(result)):
                raise FloatingPointError("multilevel preconditioner became non-finite")
            return result

        return apply

    def _q1_coarse_map(
        self, aggregate_size: int
    ) -> tuple[np.ndarray, np.ndarray, int]:
        if aggregate_size <= 1:
            raise ValueError("aggregate_size must be greater than one")
        x_anchors = list(range(0, self.nx, aggregate_size))
        y_anchors = list(range(0, self.ny, aggregate_size))
        if x_anchors[-1] != self.nx - 1:
            x_anchors.append(self.nx - 1)
        if y_anchors[-1] != self.ny - 1:
            y_anchors.append(self.ny - 1)
        coarse_nx = len(x_anchors)
        coarse_ny = len(y_anchors)
        coarse_count = coarse_nx * coarse_ny

        def axis_weights(value: int, anchors: list[int]):
            upper = int(np.searchsorted(anchors, value, side="right"))
            low = max(0, upper - 1)
            high = min(upper, len(anchors) - 1)
            if low == high:
                return ((low, 1.0),)
            fraction = (value - anchors[low]) / (anchors[high] - anchors[low])
            return ((low, 1.0 - fraction), (high, fraction))

        coarse_ids = np.full((self.node_count, 4), -1, dtype=np.int64)
        interpolation_weights = np.zeros((self.node_count, 4), dtype=np.float64)
        for node in range(self.node_count):
            row, column = divmod(node, self.nx)
            x_weights = axis_weights(column, x_anchors)
            y_weights = axis_weights(row, y_anchors)
            combined: dict[int, float] = {}
            for coarse_y, weight_y in y_weights:
                for coarse_x, weight_x in x_weights:
                    coarse_node = coarse_y * coarse_nx + coarse_x
                    weight = weight_x * weight_y
                    combined[coarse_node] = combined.get(coarse_node, 0.0) + weight
            for slot, (coarse_node, weight) in enumerate(combined.items()):
                coarse_ids[node, slot] = coarse_node
                interpolation_weights[node, slot] = weight

        if np.any(np.sum(interpolation_weights, axis=1) <= 0.0):
            raise ArithmeticError("Q1 interpolation has an empty row")
        if not np.allclose(
            np.sum(interpolation_weights, axis=1), 1.0, rtol=0.0, atol=1e-14
        ):
            raise ArithmeticError("Q1 interpolation weights do not form a partition of unity")
        return coarse_ids, interpolation_weights, coarse_count

    def _q1_coarse_diagonal_blocks(
        self,
        dt: float,
        coarse_ids: np.ndarray,
        interpolation_weights: np.ndarray,
        coarse_count: int,
    ) -> np.ndarray:
        mass_scale = 1.0 + dt * self.mass_damping
        stiffness_scale = dt * self.stiffness_damping + dt * dt
        blocks = np.zeros((coarse_count, 2, 2), dtype=np.float64)
        identity = np.eye(2)

        for slot in range(coarse_ids.shape[1]):
            valid = coarse_ids[:, slot] >= 0
            groups = coarse_ids[valid, slot]
            weights = interpolation_weights[valid, slot]
            contributions = (
                mass_scale * self.masses[valid] * weights * weights
            )[:, None, None] * identity
            np.add.at(blocks, groups, contributions)

        for edge in range(self.edge_i.size):
            fine_i = int(self.edge_i[edge])
            fine_j = int(self.edge_j[edge])
            weights_i = {
                int(group): float(weight)
                for group, weight in zip(
                    coarse_ids[fine_i], interpolation_weights[fine_i]
                )
                if group >= 0 and weight != 0.0
            }
            weights_j = {
                int(group): float(weight)
                for group, weight in zip(
                    coarse_ids[fine_j], interpolation_weights[fine_j]
                )
                if group >= 0 and weight != 0.0
            }
            for group in weights_i.keys() | weights_j.keys():
                difference = weights_i.get(group, 0.0) - weights_j.get(group, 0.0)
                if difference == 0.0:
                    continue
                direction = self.directions[edge]
                stiffness_block = (
                    stiffness_scale
                    * self.edge_stiffness[edge]
                    * difference * difference
                    * np.outer(direction, direction)
                )
                blocks[group] += stiffness_block

        if not np.all(np.isfinite(blocks)):
            raise FloatingPointError("Q1 Galerkin coarse diagonal became non-finite")
        return blocks

    def _q1_coarse_correction(self, dt: float, aggregate_size: int):
        coarse_ids, weights, coarse_count = self._q1_coarse_map(aggregate_size)
        coarse_blocks = self._q1_coarse_diagonal_blocks(
            dt, coarse_ids, weights, coarse_count
        )
        try:
            np.linalg.cholesky(coarse_blocks)
            inverse_blocks = np.linalg.inv(coarse_blocks)
        except np.linalg.LinAlgError as error:
            raise ArithmeticError(
                "Q1 coarse diagonal block is not numerically positive definite"
            ) from error
        if not np.all(np.isfinite(inverse_blocks)):
            raise FloatingPointError("Q1 coarse block inverse became non-finite")

        def apply(residual: np.ndarray) -> np.ndarray:
            values = np.asarray(residual, dtype=np.float64)
            if values.shape != (self.degree_of_freedom_count,) or not np.all(
                np.isfinite(values)
            ):
                raise ValueError("residual must be a finite vector matching the lattice DOFs")
            fine_values = values.reshape(self.node_count, 2)
            coarse_rhs = np.zeros((coarse_count, 2), dtype=np.float64)
            for slot in range(coarse_ids.shape[1]):
                valid = coarse_ids[:, slot] >= 0
                np.add.at(
                    coarse_rhs,
                    coarse_ids[valid, slot],
                    weights[valid, slot, None] * fine_values[valid],
                )
            coarse_solution = np.einsum(
                "nij,nj->ni", inverse_blocks, coarse_rhs
            )
            fine_correction = np.zeros_like(fine_values)
            for slot in range(coarse_ids.shape[1]):
                valid = coarse_ids[:, slot] >= 0
                fine_correction[valid] += (
                    weights[valid, slot, None]
                    * coarse_solution[coarse_ids[valid, slot]]
                )
            result = fine_correction.reshape(-1)
            if not np.all(np.isfinite(result)):
                raise FloatingPointError("Q1 coarse correction became non-finite")
            return result

        return apply

    def _q1_multilevel_block_jacobi(
        self,
        dt: float,
        aggregate_sizes: tuple[int, ...] = (2, 4, 8),
        coarse_weight: float = 0.1,
    ):
        if not math.isfinite(coarse_weight) or coarse_weight < 0.0:
            raise ValueError("coarse_weight must be finite and non-negative")
        if not aggregate_sizes or any(
            not isinstance(size, int) or isinstance(size, bool) or size <= 1
            for size in aggregate_sizes
        ):
            raise ValueError("aggregate_sizes must contain integers greater than one")
        if tuple(sorted(set(aggregate_sizes))) != aggregate_sizes:
            raise ValueError("aggregate_sizes must be strictly increasing")
        coarse_actions = tuple(
            self._q1_coarse_correction(dt, aggregate_size)
            for aggregate_size in aggregate_sizes
        )
        fine_apply = self._block_jacobi(dt)

        def apply(residual: np.ndarray) -> np.ndarray:
            result = fine_apply(residual)
            for coarse_action in coarse_actions:
                result += coarse_weight * coarse_action(residual)
            if not np.all(np.isfinite(result)):
                raise FloatingPointError("Q1 multilevel preconditioner became non-finite")
            return result

        return apply

    def _multi_line_block_jacobi(self, dt: float):
        apply_lines = tuple(
            self._line_block_jacobi(dt, orientation) for orientation in range(3)
        )

        def apply(residual: np.ndarray) -> np.ndarray:
            result = sum(solve(residual) for solve in apply_lines) / 3.0
            if not np.all(np.isfinite(result)):
                raise FloatingPointError("additive multi-line preconditioner became non-finite")
            return result

        return apply

    def dense_stiffness_matrix(self) -> np.ndarray:
        size = self.degree_of_freedom_count
        matrix = np.zeros((size, size), dtype=np.float64)
        for edge in range(self.edge_i.size):
            i = int(self.edge_i[edge])
            j = int(self.edge_j[edge])
            kdd = self.edge_stiffness[edge] * np.outer(
                self.directions[edge], self.directions[edge]
            )
            i_slice = slice(2 * i, 2 * i + 2)
            j_slice = slice(2 * j, 2 * j + 2)
            matrix[i_slice, i_slice] += kdd
            matrix[j_slice, j_slice] += kdd
            matrix[i_slice, j_slice] -= kdd
            matrix[j_slice, i_slice] -= kdd
        return matrix

    def dense_system_matrix(self, dt: float) -> np.ndarray:
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and greater than zero")
        stiffness = self.dense_stiffness_matrix()
        mass = np.diag(np.repeat(self.masses, 2))
        damping = self.mass_damping * mass + self.stiffness_damping * stiffness
        return mass + dt * damping + dt * dt * stiffness

    def prepare_preconditioner(
        self,
        dt: float,
        preconditioner: str = "block_jacobi",
        *,
        line_orientation: int | None = None,
        aggregate_size: int = 2,
        multilevel_aggregate_sizes: tuple[int, ...] = (2, 4, 8),
        multilevel_coarse_weight: float = 1.0,
    ) -> PreparedPreconditioner:
        """Build a reusable SPD preconditioner for fixed coefficients and dt.

        The returned action is tied to this lattice instance. It may be reused
        across state updates while masses, connectivity, stiffness, damping,
        and dt remain unchanged.
        """
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and greater than zero")
        if preconditioner == "block_jacobi":
            apply = self._block_jacobi(dt)
        elif preconditioner == "two_level_block_jacobi":
            apply = self._two_level_block_jacobi(dt, aggregate_size)
        elif preconditioner == "multilevel_block_jacobi":
            apply = self._multilevel_block_jacobi(
                dt, multilevel_aggregate_sizes, multilevel_coarse_weight
            )
        elif preconditioner == "q1_multilevel_block_jacobi":
            apply = self._q1_multilevel_block_jacobi(
                dt, multilevel_aggregate_sizes, multilevel_coarse_weight
            )
        elif preconditioner == "jacobi":
            diagonal = self._system_diagonal(dt)
            apply = lambda residual: np.asarray(residual, dtype=np.float64) / diagonal
        elif preconditioner == "line_jacobi":
            orientation = (
                int(np.argmax(self.directional_stiffness))
                if line_orientation is None
                else line_orientation
            )
            apply = self._line_block_jacobi(dt, orientation)
        elif preconditioner == "multi_line_jacobi":
            apply = self._multi_line_block_jacobi(dt)
        else:
            raise ValueError("a prepared preconditioner requires a supported preconditioner method")
        return PreparedPreconditioner(id(self), float(dt), preconditioner, apply)

    def step(
        self,
        dt: float,
        external_force: np.ndarray | None = None,
        *,
        preconditioner: str = "block_jacobi",
        line_orientation: int | None = None,
        prepared_preconditioner: PreparedPreconditioner | None = None,
    ) -> dict[str, float | int | str]:
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and greater than zero")
        if preconditioner not in {
            "none", "jacobi", "block_jacobi", "line_jacobi",
            "multi_line_jacobi", "two_level_block_jacobi",
            "multilevel_block_jacobi", "q1_multilevel_block_jacobi"
        }:
            raise ValueError(
                "preconditioner must be none, jacobi, block_jacobi, line_jacobi, "
                "multi_line_jacobi, two_level_block_jacobi, multilevel_block_jacobi, "
                "or q1_multilevel_block_jacobi"
            )
        if prepared_preconditioner is not None:
            if prepared_preconditioner.owner_id != id(self):
                raise ValueError("prepared preconditioner belongs to a different lattice instance")
            if prepared_preconditioner.dt != dt or prepared_preconditioner.name != preconditioner:
                raise ValueError("prepared preconditioner does not match this step's timestep and method")
        force = (
            np.zeros_like(self.positions)
            if external_force is None
            else np.asarray(external_force, dtype=np.float64)
        )
        if force.shape != (self.node_count, 2) or not np.all(np.isfinite(force)):
            raise ValueError("external_force must be finite and have shape (nx*ny, 2)")

        old_x = self.positions
        old_v = self.velocities
        energy_before = self.energy()
        if not math.isfinite(energy_before):
            raise FloatingPointError("current lattice energy is non-finite")
        with np.errstate(over="ignore", invalid="ignore"):
            rhs = (
                self.masses[:, None] * old_v
                - dt * self.stiffness_matvec(old_x)
                + dt * force
            ).reshape(-1)
        if not np.all(np.isfinite(rhs)):
            raise FloatingPointError("implicit lattice right-hand side is non-finite")

        matvec = lambda vector: self._system_matvec(vector, dt)
        if prepared_preconditioner is not None:
            result = conjugate_gradient(
                matvec,
                rhs,
                preconditioner_solve=prepared_preconditioner.apply,
                preconditioner_name=preconditioner,
                tolerance=self.tolerance,
                max_iterations=self.max_iterations,
            )
        elif preconditioner == "none":
            result = conjugate_gradient(
                matvec,
                rhs,
                tolerance=self.tolerance,
                max_iterations=self.max_iterations,
            )
        elif preconditioner == "jacobi":
            result = conjugate_gradient(
                matvec,
                rhs,
                self._system_diagonal(dt),
                tolerance=self.tolerance,
                max_iterations=self.max_iterations,
            )
        elif preconditioner == "block_jacobi":
            result = conjugate_gradient(
                matvec,
                rhs,
                preconditioner_solve=self._block_jacobi(dt),
                preconditioner_name="block_jacobi",
                tolerance=self.tolerance,
                max_iterations=self.max_iterations,
            )
        elif preconditioner == "two_level_block_jacobi":
            result = conjugate_gradient(
                matvec,
                rhs,
                preconditioner_solve=self._two_level_block_jacobi(dt),
                preconditioner_name="two_level_block_jacobi",
                tolerance=self.tolerance,
                max_iterations=self.max_iterations,
            )
        elif preconditioner == "multilevel_block_jacobi":
            result = conjugate_gradient(
                matvec,
                rhs,
                preconditioner_solve=self._multilevel_block_jacobi(dt),
                preconditioner_name="multilevel_block_jacobi",
                tolerance=self.tolerance,
                max_iterations=self.max_iterations,
            )
        elif preconditioner == "q1_multilevel_block_jacobi":
            result = conjugate_gradient(
                matvec,
                rhs,
                preconditioner_solve=self._q1_multilevel_block_jacobi(dt),
                preconditioner_name="q1_multilevel_block_jacobi",
                tolerance=self.tolerance,
                max_iterations=self.max_iterations,
            )
        elif preconditioner == "line_jacobi":
            orientation = (
                int(np.argmax(self.directional_stiffness))
                if line_orientation is None
                else line_orientation
            )
            if orientation not in (0, 1, 2):
                raise ValueError("line_orientation must be 0, 1, or 2")
            orientation_names = ("horizontal", "positive_slope", "negative_slope")
            result = conjugate_gradient(
                matvec,
                rhs,
                preconditioner_solve=self._line_block_jacobi(dt, orientation),
                preconditioner_name=f"line_jacobi_{orientation_names[orientation]}",
                tolerance=self.tolerance,
                max_iterations=self.max_iterations,
            )
        else:
            result = conjugate_gradient(
                matvec,
                rhs,
                preconditioner_solve=self._multi_line_block_jacobi(dt),
                preconditioner_name="multi_line_jacobi",
                tolerance=self.tolerance,
                max_iterations=self.max_iterations,
            )
        if not result.converged:
            raise SolverConvergenceError(result)

        next_v = result.solution.reshape(self.node_count, 2)
        next_x = old_x + dt * next_v
        if not np.all(np.isfinite(next_x)) or not np.all(np.isfinite(next_v)):
            raise FloatingPointError("candidate lattice state is non-finite")
        with np.errstate(over="ignore", invalid="ignore"):
            next_energy = (
                0.5 * float(np.sum(self.masses[:, None] * next_v * next_v))
                + self.stiffness_energy(next_x)
            )
            residual = matvec(result.solution) - rhs
        if not math.isfinite(next_energy) or not np.all(np.isfinite(residual)):
            raise FloatingPointError("candidate lattice energy or residual is non-finite")
        rhs_norm = float(np.linalg.norm(rhs))
        residual_norm = float(np.linalg.norm(residual))
        relative_residual = residual_norm / rhs_norm if rhs_norm > 0.0 else residual_norm
        if not math.isfinite(relative_residual):
            raise FloatingPointError("normalized lattice residual is non-finite")
        if relative_residual > self.tolerance:
            raise SolverConvergenceError(
                LinearSolveResult(
                    result.solution,
                    result.iterations,
                    relative_residual,
                    False,
                    "cg",
                    result.preconditioner,
                )
            )

        self.positions = next_x
        self.velocities = next_v
        self.steps += 1
        return {
            "iterations": result.iterations,
            "relative_residual": relative_residual,
            "energy_change": next_energy - energy_before,
            "preconditioner": result.preconditioner,
        }
