import unittest

import numpy as np

from experiments.solver_baselines.lattice_2d import TriangularSpringLattice
from experiments.solver_baselines.linear_chain import SolverConvergenceError


def make_lattice(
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


class TriangularSpringLatticeTests(unittest.TestCase):
    def test_directional_stiffness_scales_edge_families(self) -> None:
        isotropic = make_lattice(4, 4)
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
            np.isclose(isotropic.directions[:, 0], 1.0),
            1.0,
            np.where(isotropic.directions[:, 0] > 0.0, 10.0, 100.0),
        )
        np.testing.assert_array_equal(anisotropic.edge_stiffness, expected)
        self.assertGreater(float(np.max(anisotropic.edge_stiffness)), float(np.min(anisotropic.edge_stiffness)))

    def test_matrix_free_operator_matches_dense_assembly(self) -> None:
        lattice = make_lattice()
        dense = lattice.dense_stiffness_matrix()
        vector = np.random.default_rng(12).normal(size=(lattice.node_count, 2))
        expected = dense @ vector.reshape(-1)
        actual = lattice.stiffness_matvec(vector).reshape(-1)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_stiffness_operator_is_symmetric_positive_semidefinite(self) -> None:
        lattice = make_lattice()
        matrix = lattice.dense_stiffness_matrix()
        rng = np.random.default_rng(23)
        first = rng.normal(size=lattice.degree_of_freedom_count)
        second = rng.normal(size=lattice.degree_of_freedom_count)
        self.assertAlmostEqual(float(first @ matrix @ second), float(second @ matrix @ first), places=10)
        self.assertGreaterEqual(float(first @ matrix @ first), -1e-10)
        eigenvalues = np.linalg.eigvalsh(lattice.dense_system_matrix(1.0 / 60.0))
        self.assertGreater(float(np.min(eigenvalues)), 0.0)

    def test_all_preconditioners_match_dense_direct_solution(self) -> None:
        for preconditioner in ("none", "jacobi", "block_jacobi"):
            with self.subTest(preconditioner=preconditioner):
                lattice = make_lattice(tolerance=1e-12)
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
                self.assertEqual(report["preconditioner"], preconditioner)

    def test_unforced_damped_energy_does_not_increase(self) -> None:
        for preconditioner in ("none", "jacobi", "block_jacobi"):
            with self.subTest(preconditioner=preconditioner):
                lattice = make_lattice(5, 4, tolerance=1e-10)
                for _ in range(40):
                    report = lattice.step(1.0 / 60.0, preconditioner=preconditioner)
                    self.assertLessEqual(report["energy_change"], 1e-9)
                    self.assertTrue(np.all(np.isfinite(lattice.positions)))
                    self.assertTrue(np.all(np.isfinite(lattice.velocities)))

    def test_failed_solve_preserves_last_valid_state(self) -> None:
        lattice = make_lattice(5, 5, tolerance=1e-15, max_iterations=1)
        old_positions = lattice.positions.copy()
        old_velocities = lattice.velocities.copy()
        with self.assertRaises(SolverConvergenceError):
            lattice.step(1.0 / 60.0, preconditioner="block_jacobi")
        np.testing.assert_array_equal(lattice.positions, old_positions)
        np.testing.assert_array_equal(lattice.velocities, old_velocities)
        self.assertEqual(lattice.steps, 0)

    def test_external_force_changes_the_solution(self) -> None:
        unforced = make_lattice(3, 3)
        forced = make_lattice(3, 3)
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
        lattice = make_lattice(2, 2)
        with self.assertRaises(ValueError):
            lattice.step(1.0 / 60.0, np.zeros((lattice.node_count, 3)))


if __name__ == "__main__":
    unittest.main()
