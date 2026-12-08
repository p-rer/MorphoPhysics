import unittest
from argparse import Namespace

import numpy as np

from experiments.solver_baselines.lattice_2d import TriangularSpringLattice
from experiments.solver_baselines.run_lattice_2d import make_lattice
from experiments.solver_baselines.linear_chain import SolverConvergenceError


def make_lattice_for_tests(
    nx: int = 4,
    ny: int = 3,
    *,
    tolerance: float = 1e-11,
    max_iterations: int | None = None,
) -> TriangularSpringLattice:
    count = nx * ny
    masses = np.geomspace(0.5, 2.0, count)
    rest = np.arange(count, dtype=np.float64)
    positions = np.column_stack((
        0.02 * np.sin(0.4 * rest),
        0.015 * np.cos(0.3 * rest),
    ))
    velocities = np.column_stack((
        0.1 * np.cos(0.2 * rest),
        -0.08 * np.sin(0.25 * rest),
    ))
    edge_count = ny * (nx - 1) + nx * (ny - 1) + (nx - 1) * (ny - 1)
    stiffness = np.geomspace(100.0, 1000.0, edge_count)
    return TriangularSpringLattice(
        nx,
        ny,
        masses,
        stiffness,
        positions,
        velocities,
        mass_damping=0.1,
        stiffness_damping=0.002,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )


def benchmark_args(**overrides: object) -> Namespace:
    values = {
        "mass_ratio": 10.0,
        "stiffness": 100.0,
        "stiffness_ratio": 100.0,
        "directional_ratios": (1.0, 1.0, 1.0),
        "heterogeneity_pattern": "permuted",
        "seed": 1729,
        "tolerance": 1e-10,
    }
    values.update(overrides)
    return Namespace(**values)


def dense_line_preconditioner(
    lattice: TriangularSpringLattice,
    dt: float,
    orientation: int,
) -> np.ndarray:
    matrix = np.zeros((lattice.degree_of_freedom_count,) * 2, dtype=np.float64)
    diagonal_blocks = lattice._system_diagonal_blocks(dt)
    for node, block in enumerate(diagonal_blocks):
        node_slice = slice(2 * node, 2 * node + 2)
        matrix[node_slice, node_slice] = block
    scale = dt * lattice.stiffness_damping + dt * dt
    for edge in np.flatnonzero(lattice.edge_orientation == orientation):
        first = int(lattice.edge_i[edge])
        second = int(lattice.edge_j[edge])
        block = scale * lattice.edge_stiffness[edge] * np.outer(
            lattice.directions[edge], lattice.directions[edge]
        )
        first_slice = slice(2 * first, 2 * first + 2)
        second_slice = slice(2 * second, 2 * second + 2)
        matrix[first_slice, second_slice] -= block
        matrix[second_slice, first_slice] -= block
    return matrix


class TriangularSpringLatticeTests(unittest.TestCase):
    def test_permuted_heterogeneity_preserves_ranges_without_order_correlation(self) -> None:
        args = benchmark_args()
        first = make_lattice(8, args)
        second = make_lattice(8, args)
        np.testing.assert_array_equal(first.masses, second.masses)
        np.testing.assert_array_equal(first.edge_stiffness / np.asarray(args.directional_ratios)[
            np.where(np.isclose(first.directions[:, 0], 1.0), 0,
                     np.where(first.directions[:, 0] > 0.0, 1, 2))
        ], second.edge_stiffness / np.asarray(args.directional_ratios)[
            np.where(np.isclose(second.directions[:, 0], 1.0), 0,
                     np.where(second.directions[:, 0] > 0.0, 1, 2))
        ])
        np.testing.assert_allclose(np.sort(first.masses), np.geomspace(1.0, args.mass_ratio, 64))
        expected_stiffness = np.geomspace(args.stiffness, args.stiffness * args.stiffness_ratio, first.edge_i.size)
        directional = np.asarray(args.directional_ratios)
        orientation = np.where(
            np.isclose(first.directions[:, 0], 1.0),
            0,
            np.where(first.directions[:, 0] > 0.0, 1, 2),
        )
        normalized = first.edge_stiffness / directional[orientation]
        np.testing.assert_allclose(np.sort(normalized), expected_stiffness)
        self.assertFalse(np.all(np.diff(first.masses) >= 0.0))
        self.assertFalse(np.all(np.diff(normalized) >= 0.0))

    def test_ordered_pattern_preserves_original_distribution(self) -> None:
        args = benchmark_args(heterogeneity_pattern="ordered")
        lattice = make_lattice(4, args)
        np.testing.assert_array_equal(lattice.masses, np.geomspace(1.0, args.mass_ratio, 16))
        np.testing.assert_allclose(
            lattice.edge_stiffness,
            np.geomspace(args.stiffness, args.stiffness * args.stiffness_ratio, lattice.edge_i.size),
        )

    def test_directional_stiffness_scales_edge_families(self) -> None:
        isotropic = make_lattice_for_tests(4, 4)
        anisotropic = TriangularSpringLattice(
            isotropic.nx,
            isotropic.ny,
            isotropic.masses,
            np.ones(isotropic.edge_i.size),
            isotropic.positions,
            isotropic.velocities,
            directional_stiffness=(1.0, 10.0, 100.0),
        )
        expected = np.where(
            np.isclose(anisotropic.directions[:, 0], 1.0),
            1.0,
            np.where(anisotropic.directions[:, 0] > 0.0, 10.0, 100.0),
        )
        np.testing.assert_array_equal(anisotropic.edge_stiffness, expected)
        self.assertGreater(float(np.max(anisotropic.edge_stiffness)), float(np.min(anisotropic.edge_stiffness)))

    def test_matrix_free_operator_matches_dense_assembly(self) -> None:
        lattice = make_lattice_for_tests()
        dense = lattice.dense_stiffness_matrix()
        vector = np.random.default_rng(12).normal(size=(lattice.node_count, 2))
        expected = dense @ vector.reshape(-1)
        actual = lattice.stiffness_matvec(vector).reshape(-1)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_stiffness_operator_is_symmetric_positive_semidefinite(self) -> None:
        lattice = make_lattice_for_tests()
        matrix = lattice.dense_stiffness_matrix()
        rng = np.random.default_rng(23)
        first = rng.normal(size=lattice.degree_of_freedom_count)
        second = rng.normal(size=lattice.degree_of_freedom_count)
        self.assertAlmostEqual(float(first @ matrix @ second), float(second @ matrix @ first), places=10)
        self.assertGreaterEqual(float(first @ matrix @ first), -1e-10)
        eigenvalues = np.linalg.eigvalsh(lattice.dense_system_matrix(1.0 / 60.0))
        self.assertGreater(float(np.min(eigenvalues)), 0.0)

    def test_line_preconditioner_matches_dense_line_system_for_each_direction(self) -> None:
        lattice = make_lattice_for_tests(4, 4)
        dt = 1.0 / 60.0
        residual = np.random.default_rng(41).normal(size=lattice.degree_of_freedom_count)
        for orientation in (0, 1, 2):
            with self.subTest(orientation=orientation):
                preconditioner = lattice._line_block_jacobi(dt, orientation)
                matrix = dense_line_preconditioner(lattice, dt, orientation)
                eigenvalues = np.linalg.eigvalsh(matrix)
                self.assertGreater(float(eigenvalues[0]), 0.0)
                expected = np.linalg.solve(matrix, residual)
                actual = preconditioner(residual)
                np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)

    def test_all_preconditioners_match_dense_direct_solution(self) -> None:
        for preconditioner in ("none", "jacobi", "block_jacobi", "line_jacobi"):
            with self.subTest(preconditioner=preconditioner):
                lattice = make_lattice_for_tests(tolerance=1e-12)
                dt = 1.0 / 120.0
                old_positions = lattice.positions.copy()
                old_velocities = lattice.velocities.copy()
                rhs = (
                    lattice.masses[:, None] * old_velocities
                    - dt * lattice.stiffness_matvec(old_positions)
                ).reshape(-1)
                expected_velocity = np.linalg.solve(
                    lattice.dense_system_matrix(dt),
                    rhs,
                ).reshape(lattice.node_count, 2)
                report = lattice.step(dt, preconditioner=preconditioner)
                np.testing.assert_allclose(
                    lattice.velocities, expected_velocity, rtol=1e-10, atol=1e-11
                )
                np.testing.assert_allclose(
                    lattice.positions,
                    old_positions + dt * expected_velocity,
                    rtol=1e-12,
                    atol=1e-12,
                )
                self.assertLessEqual(report["relative_residual"], lattice.tolerance)
                self.assertTrue(report["preconditioner"].startswith(preconditioner))

    def test_unforced_damped_energy_does_not_increase(self) -> None:
        for preconditioner in ("none", "jacobi", "block_jacobi", "line_jacobi"):
            with self.subTest(preconditioner=preconditioner):
                lattice = make_lattice_for_tests(5, 4, tolerance=1e-10)
                for _ in range(40):
                    report = lattice.step(1.0 / 60.0, preconditioner=preconditioner)
                    self.assertLessEqual(report["energy_change"], 1e-9)
                    self.assertTrue(np.all(np.isfinite(lattice.positions)))
                    self.assertTrue(np.all(np.isfinite(lattice.velocities)))

    def test_failed_solve_preserves_last_valid_state(self) -> None:
        lattice = make_lattice_for_tests(5, 5, tolerance=1e-15, max_iterations=1)
        old_positions = lattice.positions.copy()
        old_velocities = lattice.velocities.copy()
        with self.assertRaises(SolverConvergenceError):
            lattice.step(1.0 / 60.0, preconditioner="block_jacobi")
        np.testing.assert_array_equal(lattice.positions, old_positions)
        np.testing.assert_array_equal(lattice.velocities, old_velocities)
        self.assertEqual(lattice.steps, 0)

    def test_external_force_changes_the_solution(self) -> None:
        unforced = make_lattice_for_tests(3, 3)
        forced = make_lattice_for_tests(3, 3)
        force = np.zeros((forced.node_count, 2))
        force[-1, 1] = 1.0
        unforced.step(1.0 / 120.0)
        forced.step(1.0 / 120.0, force)
        self.assertGreater(forced.velocities[-1, 1], unforced.velocities[-1, 1])

    def test_invalid_stiffness_and_force_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TriangularSpringLattice(
                2, 2, np.ones(4), -1.0, np.zeros((4, 2)), np.zeros((4, 2))
            )
        lattice = make_lattice_for_tests(2, 2)
        with self.assertRaises(ValueError):
            lattice.step(1.0 / 60.0, np.zeros((lattice.node_count, 3)))


if __name__ == "__main__":
    unittest.main()
