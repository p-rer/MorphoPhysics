import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_contact_dynamics import (
    SegmentContact,
    assemble_contact_augmented_newton_system,
    solve_contact_augmented_spd,
    solve_contact_augmented_pcg,
    apply_contact_augmented_operator,
    implicit_euler_step_with_contacts,
)
from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    circular_section_properties,
    lumped_mass_properties,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod


class CosseratContactCouplingTests(unittest.TestCase):
    def setUp(self):
        rest_positions = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.3, -0.2, 0.015],
            [0.7, 0.2, 0.015],
            [2.0, 1.0, 0.0],
        ])
        rotations = np.broadcast_to(np.eye(3), (5, 3, 3)).copy()
        self.rod = DiscreteCosseratRod(
            rest_positions,
            rotations,
            shear_stiffness=np.diag((2.0, 2.0, 4.0)),
            curvature_stiffness=np.diag((0.08, 0.08, 0.04)),
        )
        area, moments = circular_section_properties(0.01)
        self.mass = lumped_mass_properties(
            self.rod, density=1000.0, cross_section_area=area,
            second_moments=moments,
        )
        self.state = RodDynamicState(
            rest_positions.copy(), rotations.copy(),
            np.zeros((5, 3)), np.zeros((5, 3)), 0.0,
        )
        self.contact = SegmentContact((0, 1), (2, 3), 0.04, 100.0)

    def test_contact_augmented_system_contains_nonlocal_couplings_and_is_spd(self):
        second_contact = SegmentContact((0, 1), (3, 4), 0.25, 25.0)
        contacts = (self.contact, second_contact)
        system = assemble_contact_augmented_newton_system(
            self.rod, self.state, self.mass, 0.01, contacts
        )
        self.assertEqual(len(system["contact_factors"]), 2)
        matrix = np.asarray(system["matrix"])
        np.testing.assert_allclose(matrix, matrix.T, rtol=0.0, atol=1e-12)
        self.assertGreater(float(np.linalg.norm(matrix[0:3, 12:15])), 0.0)
        np.linalg.cholesky(matrix)
        solution, residual = solve_contact_augmented_spd(system)
        np.testing.assert_allclose(matrix @ solution, system["rhs"], rtol=1e-9, atol=1e-11)
        self.assertLess(residual, 1e-10)
        pcg_solution, pcg_residual, iterations = solve_contact_augmented_pcg(
            system, relative_tolerance=1e-11
        )
        np.testing.assert_allclose(pcg_solution, solution, rtol=2e-9, atol=2e-10)
        self.assertLess(pcg_residual, 1e-11)
        self.assertGreater(iterations, 0)
        rng = np.random.default_rng(1729)
        vector = rng.normal(size=matrix.shape[0])
        applied = apply_contact_augmented_operator(
            vector, system["preconditioner_diagonal"],
            system["preconditioner_lower"], system["contact_factors"],
        )
        np.testing.assert_allclose(applied, matrix @ vector, rtol=2e-12, atol=2e-12)
        self.assertGreater(float(system["contact_energy"]), 0.0)

    def test_inactive_contact_is_omitted_from_low_rank_operator(self):
        positions = self.state.positions.copy()
        positions[2:4, 2] += 0.2
        outside_rod = DiscreteCosseratRod(
            positions, self.state.rotations,
            shear_stiffness=self.rod.shear_stiffness,
            curvature_stiffness=self.rod.curvature_stiffness,
        )
        outside_mass = lumped_mass_properties(
            outside_rod, density=1000.0,
            cross_section_area=circular_section_properties(0.01)[0],
            second_moments=circular_section_properties(0.01)[1],
        )
        outside_state = RodDynamicState(
            positions, self.state.rotations,
            np.zeros((5, 3)), np.zeros((5, 3)), 0.0,
        )
        system = assemble_contact_augmented_newton_system(
            outside_rod, outside_state, outside_mass, 0.01, (self.contact,)
        )
        self.assertEqual(float(system["contact_energy"]), 0.0)
        self.assertEqual(system["contact_factors"], ())
        np.testing.assert_array_equal(system["contact_gradient"], np.zeros((5, 3)))
        np.testing.assert_array_equal(system["contact_hessian"], np.zeros((15, 15)))
        solution, residual, iterations = solve_contact_augmented_pcg(system)
        self.assertEqual(iterations, 0)
        self.assertEqual(residual, 0.0)
        np.testing.assert_array_equal(solution, np.zeros_like(solution))

    def test_contact_augmentation_residual_matches_energy_finite_difference(self):
        delta = np.zeros((5, 6))
        delta[4, 0] = 1e-4
        system = assemble_contact_augmented_newton_system(
            self.rod, self.state, self.mass, 0.01, (self.contact,),
            increment=delta,
        )
        gradient = np.asarray(system["contact_gradient"])
        numerical = np.zeros_like(gradient)
        step = 1e-6
        from experiments.strand_dynamics.cosserat_contact import segment_contact_energy
        positions = self.state.positions + delta[:, :3]
        for node in range(5):
            for axis in range(3):
                plus = positions.copy()
                minus = positions.copy()
                plus[node, axis] += step
                minus[node, axis] -= step
                numerical[node, axis] = (
                    segment_contact_energy(
                        plus, (0, 1), (2, 3),
                        effective_radius=0.04, penalty_stiffness=100.0,
                    )
                    - segment_contact_energy(
                        minus, (0, 1), (2, 3),
                        effective_radius=0.04, penalty_stiffness=100.0,
                    )
                ) / (2.0 * step)
        np.testing.assert_allclose(gradient, numerical, rtol=2e-6, atol=2e-8)

    def test_contact_coupled_implicit_step_converges_and_reduces_penetration(self):
        result = implicit_euler_step_with_contacts(
            self.rod, self.state, self.mass, 0.001, (self.contact,),
            options=ImplicitEulerOptions(max_iterations=40, relative_tolerance=1e-9),
        )
        self.assertTrue(result.success, result.diagnostics.status)
        self.assertEqual(result.diagnostics.status, "converged")
        self.assertLess(result.diagnostics.contact_energy_after,
                        result.diagnostics.contact_energy_before)
        self.assertLess(result.diagnostics.final_relative_residual, 1e-8)
        self.assertAlmostEqual(result.state.time, 0.001, places=15)
        self.assertTrue(np.all(np.isfinite(result.state.positions)))

    def test_contact_coupled_iteration_limit_rolls_back_state(self):
        result = implicit_euler_step_with_contacts(
            self.rod, self.state, self.mass, 0.01, (self.contact,),
            options=ImplicitEulerOptions(max_iterations=0),
        )
        self.assertFalse(result.success)
        self.assertEqual(result.diagnostics.status, "nonlinear_iteration_limit")
        np.testing.assert_array_equal(result.state.positions, self.state.positions)
        np.testing.assert_array_equal(result.state.rotations, self.state.rotations)

    def test_fixed_nodes_remove_contact_dofs_from_reduced_system(self):
        options = ImplicitEulerOptions(fixed_nodes=(0,))
        system = assemble_contact_augmented_newton_system(
            self.rod, self.state, self.mass, 0.01, (self.contact,), options=options
        )
        self.assertEqual(system["matrix"].shape, (24, 24))
        self.assertEqual(system["free_nodes"].tolist(), [1, 2, 3, 4])
        np.linalg.cholesky(system["matrix"])


if __name__ == "__main__":
    unittest.main()
