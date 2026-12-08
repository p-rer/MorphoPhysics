import unittest

import numpy as np

from experiments.solver_baselines.linear_chain import (
    ImplicitLinearChain,
    SolverConvergenceError,
    conjugate_gradient,
    solve_tridiagonal,
    solve_tridiagonal,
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

    def test_unpreconditioned_cg_matches_dense_direct_solution(self) -> None:
        chain = make_chain(size=48)
        matrix = chain.dense_system_matrix(1.0 / 90.0)
        rhs = np.linspace(0.2, -1.0, chain.masses.size)
        result = conjugate_gradient(lambda vector: matrix @ vector, rhs, tolerance=1e-11)
        reference = np.linalg.solve(matrix, rhs)
        self.assertTrue(result.converged)
        self.assertEqual(result.preconditioner, "none")
        np.testing.assert_allclose(result.solution, reference, rtol=1e-9, atol=1e-10)

    def test_tridiagonal_direct_solver_matches_dense_solution(self) -> None:
        chain = make_chain(size=32)
        matrix = chain.dense_system_matrix(1.0 / 60.0)
        rhs = np.linspace(-2.0, 1.0, chain.masses.size)
        solution = solve_tridiagonal(
            np.diag(matrix, -1),
            np.diag(matrix),
            np.diag(matrix, 1),
            rhs,
        )
        reference = np.linalg.solve(matrix, rhs)
        np.testing.assert_allclose(solution, reference, rtol=1e-12, atol=1e-12)

    def test_unpreconditioned_cg_matches_dense_direct_solution(self) -> None:
        chain = make_chain(size=48)
        matrix = chain.dense_system_matrix(1.0 / 90.0)
        rhs = np.linspace(0.2, -1.0, chain.masses.size)
        result = conjugate_gradient(lambda vector: matrix @ vector, rhs, tolerance=1e-11)
        reference = np.linalg.solve(matrix, rhs)
        self.assertTrue(result.converged)
        self.assertEqual(result.preconditioner, "none")
        np.testing.assert_allclose(result.solution, reference, rtol=1e-9, atol=1e-10)

    def test_tridiagonal_direct_solver_matches_dense_solution(self) -> None:
        chain = make_chain(size=32)
        matrix = chain.dense_system_matrix(1.0 / 60.0)
        rhs = np.linspace(-2.0, 1.0, chain.masses.size)
        solution = solve_tridiagonal(
            np.diag(matrix, -1),
            np.diag(matrix),
            np.diag(matrix, 1),
            rhs,
        )
        reference = np.linalg.solve(matrix, rhs)
        np.testing.assert_allclose(solution, reference, rtol=1e-12, atol=1e-12)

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

    def test_thomas_and_cg_steps_match(self) -> None:
        cg = make_chain(size=64, tolerance=1e-11)
        direct = make_chain(size=64, tolerance=1e-11)
        cg_report = cg.step(1.0 / 60.0, solver="cg")
        direct_report = direct.step(1.0 / 60.0, solver="thomas")
        np.testing.assert_allclose(cg.positions, direct.positions, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(cg.velocities, direct.velocities, rtol=1e-10, atol=1e-11)
        self.assertLess(cg_report["relative_residual"], 1e-11)
        self.assertLess(direct_report["relative_residual"], 1e-11)
        self.assertEqual(direct_report["solver"], "thomas")

    def test_cg_preconditioner_choices_match(self) -> None:
        jacobi = make_chain(size=64, tolerance=1e-10)
        unpreconditioned = ImplicitLinearChain(
            jacobi.masses, jacobi.edge_stiffness, jacobi.anchor_stiffness,
            jacobi.positions, jacobi.velocities,
            mass_damping=jacobi.mass_damping,
            stiffness_damping=jacobi.stiffness_damping,
            tolerance=jacobi.tolerance,
            preconditioner="none",
        )
        jacobi_report = jacobi.step(1.0 / 60.0)
        unpreconditioned_report = unpreconditioned.step(1.0 / 60.0)
        np.testing.assert_allclose(jacobi.positions, unpreconditioned.positions, rtol=1e-8, atol=2e-10)
        np.testing.assert_allclose(jacobi.velocities, unpreconditioned.velocities, rtol=1e-8, atol=2e-10)
        self.assertLessEqual(jacobi_report["relative_residual"], jacobi.tolerance)
        self.assertLessEqual(unpreconditioned_report["relative_residual"], unpreconditioned.tolerance)

    def test_thomas_and_cg_steps_match(self) -> None:
        cg = make_chain(size=64, tolerance=1e-11)
        direct = make_chain(size=64, tolerance=1e-11)
        cg_report = cg.step(1.0 / 60.0, solver="cg")
        direct_report = direct.step(1.0 / 60.0, solver="thomas")
        np.testing.assert_allclose(cg.positions, direct.positions, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(cg.velocities, direct.velocities, rtol=1e-10, atol=1e-11)
        self.assertLess(cg_report["relative_residual"], 1e-11)
        self.assertLess(direct_report["relative_residual"], 1e-11)
        self.assertEqual(direct_report["solver"], "thomas")

    def test_cg_preconditioner_choices_match(self) -> None:
        jacobi = make_chain(size=64, tolerance=1e-10)
        unpreconditioned = ImplicitLinearChain(
            jacobi.masses, jacobi.edge_stiffness, jacobi.anchor_stiffness,
            jacobi.positions, jacobi.velocities,
            mass_damping=jacobi.mass_damping,
            stiffness_damping=jacobi.stiffness_damping,
            tolerance=jacobi.tolerance,
            preconditioner="none",
        )
        jacobi.step(1.0 / 60.0)
        unpreconditioned.step(1.0 / 60.0)
        np.testing.assert_allclose(jacobi.positions, unpreconditioned.positions, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(jacobi.velocities, unpreconditioned.velocities, rtol=1e-9, atol=1e-10)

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
