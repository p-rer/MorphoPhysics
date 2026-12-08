import unittest

import numpy as np

from experiments.solver_baselines.linear_chain import (
    ImplicitLinearChain,
    SolverConvergenceError,
    conjugate_gradient,
)


def make_chain(size: int = 24, tolerance: float = 1e-11, max_iterations: int | None = None) -> ImplicitLinearChain:
    masses = np.geomspace(0.5, 2.0, size)
    edge_stiffness = np.geomspace(100.0, 2000.0, size - 1)
    positions = np.linspace(0.1, 0.8, size)
    velocities = np.linspace(0.0, -0.5, size)
    return ImplicitLinearChain(
        masses,
        edge_stiffness,
        500.0,
        positions,
        velocities,
        mass_damping=0.15,
        stiffness_damping=0.002,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )


class ConjugateGradientTests(unittest.TestCase):
    def test_matches_dense_direct_solution(self) -> None:
        chain = make_chain()
        dt = 1.0 / 60.0
        rhs = np.linspace(-1.0, 2.0, chain.masses.size)
        matrix = chain.dense_system_matrix(dt)
        result = conjugate_gradient(
            lambda vector: matrix @ vector,
            rhs,
            np.diag(matrix),
            tolerance=1e-12,
        )
        reference = np.linalg.solve(matrix, rhs)
        self.assertTrue(result.converged)
        np.testing.assert_allclose(result.solution, reference, rtol=1e-10, atol=1e-11)
        true_residual = np.linalg.norm(matrix @ result.solution - rhs) / np.linalg.norm(rhs)
        self.assertLess(result.relative_residual, 1e-12)
        self.assertAlmostEqual(result.relative_residual, true_residual, places=14)

    def test_rejects_non_positive_definite_operator(self) -> None:
        matrix = np.diag([-1.0, 2.0])
        with self.assertRaises(ArithmeticError):
            conjugate_gradient(lambda x: matrix @ x, np.array([1.0, 0.0]), np.array([1.0, 2.0]))

    def test_zero_rhs_returns_zero_solution(self) -> None:
        result = conjugate_gradient(lambda x: 2.0 * x, np.zeros(5), np.full(5, 2.0))
        self.assertTrue(result.converged)
        self.assertEqual(result.iterations, 0)
        np.testing.assert_array_equal(result.solution, np.zeros(5))

    def test_rejects_non_positive_preconditioner(self) -> None:
        with self.assertRaises(ValueError):
            conjugate_gradient(lambda x: x, np.ones(3), np.array([1.0, 0.0, 1.0]))


class ImplicitLinearChainTests(unittest.TestCase):
    def test_implicit_step_matches_dense_solve(self) -> None:
        chain = make_chain()
        dt = 1.0 / 120.0
        old_x = chain.positions.copy()
        old_v = chain.velocities.copy()
        rhs = chain.masses * old_v - dt * chain.stiffness_matvec(old_x)
        expected_v = np.linalg.solve(chain.dense_system_matrix(dt), rhs)
        report = chain.step(dt)
        np.testing.assert_allclose(chain.velocities, expected_v, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(chain.positions, old_x + dt * expected_v, rtol=1e-12, atol=1e-12)
        self.assertLess(report["relative_residual"], 1e-10)

    def test_implicit_chain_energy_does_not_increase(self) -> None:
        chain = make_chain(size=64, tolerance=1e-10)
        for _ in range(120):
            report = chain.step(1.0 / 60.0)
            self.assertLessEqual(report["energy_change"], 1e-10)
            self.assertTrue(np.all(np.isfinite(chain.positions)))
            self.assertTrue(np.all(np.isfinite(chain.velocities)))

    def test_failed_linear_solve_preserves_last_valid_state(self) -> None:
        chain = make_chain(size=32, tolerance=1e-15, max_iterations=1)
        old_x = chain.positions.copy()
        old_v = chain.velocities.copy()
        with self.assertRaises(SolverConvergenceError):
            chain.step(1.0 / 60.0)
        np.testing.assert_array_equal(chain.positions, old_x)
        np.testing.assert_array_equal(chain.velocities, old_v)
        self.assertEqual(chain.steps, 0)

    def test_external_force_changes_the_solution_in_its_direction(self) -> None:
        unforced = make_chain(size=8)
        forced = make_chain(size=8)
        force = np.zeros(8)
        force[-1] = 1.0
        unforced.step(1.0 / 60.0)
        forced.step(1.0 / 60.0, force)
        self.assertGreater(forced.velocities[-1], unforced.velocities[-1])

    def test_rejects_invalid_mass_and_anchor(self) -> None:
        with self.assertRaises(ValueError):
            ImplicitLinearChain(np.array([1.0, 0.0]), np.array([10.0]), 10.0, np.zeros(2), np.zeros(2))
        with self.assertRaises(ValueError):
            ImplicitLinearChain(np.ones(2), np.array([10.0]), 0.0, np.zeros(2), np.zeros(2))


if __name__ == "__main__":
    unittest.main()
