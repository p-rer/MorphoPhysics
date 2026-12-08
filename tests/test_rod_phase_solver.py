import unittest

import numpy as np

from experiments.solver_baselines.block_banded_ldlt import (
    block_banded_matvec,
    block_banded_to_dense,
    factor_block_banded_ldlt,
)
from experiments.strand_dynamics.discrete_rod import DiscreteRod
from experiments.strand_dynamics.rod_phase_solver import (
    minimize_fixed_geometry_material_phases,
)


def make_rod(points, twists=None):
    return DiscreteRod(
        points,
        initial_twist_angles=twists,
        axial_rigidity=120.0,
        bending_rigidity=(0.8, 1.4),
        torsional_rigidity=0.6,
    )


def curved_points(count=32):
    parameter = np.linspace(0.0, 1.5, count)
    return np.column_stack((
        0.35 * np.cos(parameter),
        0.35 * np.sin(parameter),
        0.08 * parameter,
    ))


def helical_points(count=48):
    parameter = np.linspace(0.0, 4.0 * np.pi, count)
    return np.column_stack((
        0.2 * np.cos(parameter),
        0.2 * np.sin(parameter),
        0.04 * parameter,
    ))


class RodPhaseSolverTests(unittest.TestCase):
    def test_banded_newton_relaxes_phase_energy_for_straight_curved_and_helical_rods(self):
        rng = np.random.default_rng(173)
        positions_cases = (
            np.column_stack((
                np.zeros(24),
                np.zeros(24),
                np.linspace(0.0, 1.0, 24),
            )),
            curved_points(),
            helical_points(),
        )
        for positions in positions_cases:
            with self.subTest(vertex_count=len(positions)):
                rest_twists = np.linspace(-0.03, 0.04, len(positions) - 2)
                rod = make_rod(positions, rest_twists)
                phases = rod.rest_material_phases + rng.normal(
                    scale=0.025, size=rod.rest_material_phases.shape
                )
                original_phases = phases.copy()
                result = minimize_fixed_geometry_material_phases(
                    rod,
                    positions,
                    initial_phases=phases,
                    max_iterations=30,
                    tolerance=1e-11,
                )
                self.assertTrue(result.converged)
                self.assertGreater(result.iterations, 0)
                self.assertLess(result.final_energy, result.initial_energy)
                self.assertLessEqual(
                    result.final_gradient_norm,
                    1e-11 * max(1.0, result.initial_gradient_norm),
                )
                self.assertLess(result.maximum_linear_relative_residual, 1e-12)
                np.testing.assert_array_equal(phases, original_phases)
                np.testing.assert_allclose(
                    result.material_phases,
                    rod.rest_material_phases,
                    rtol=0.0,
                    atol=2e-9,
                )

    def test_rod_phase_ldlt_step_matches_dense_newton_reference(self):
        positions = helical_points(40)
        rest_twists = np.linspace(-0.02, 0.03, len(positions) - 2)
        rod = make_rod(positions, rest_twists)
        phases = rod.rest_material_phases + np.random.default_rng(179).normal(
            scale=0.015, size=rod.rest_material_phases.shape
        )
        gradient = rod.elastic_material_phase_gradient(
            material_phases=phases
        )
        diagonal, upper = rod.elastic_material_phase_hessian_bands(
            material_phases=phases
        )
        bands = np.zeros((2, phases.size, 1, 1))
        bands[0, :, 0, 0] = diagonal
        bands[1, :-1, 0, 0] = upper
        dense = block_banded_to_dense(bands)
        direct_step = factor_block_banded_ldlt(bands).solve(-gradient)
        dense_step = np.linalg.solve(dense, -gradient)
        np.testing.assert_allclose(
            direct_step, dense_step, rtol=2e-11, atol=2e-12
        )
        relative_residual = (
            np.linalg.norm(block_banded_matvec(bands, direct_step) + gradient)
            / np.linalg.norm(gradient)
        )
        self.assertLess(relative_residual, 1e-12)

    def test_rest_phase_configuration_returns_without_factorization(self):
        positions = curved_points(20)
        rod = make_rod(positions)
        result = minimize_fixed_geometry_material_phases(
            rod, positions
        )
        self.assertTrue(result.converged)
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.initial_energy, 0.0)
        self.assertEqual(result.final_energy, 0.0)

    def test_nonfinite_and_invalid_solver_options_are_rejected(self):
        positions = curved_points(12)
        rod = make_rod(positions)
        with self.assertRaises(ValueError):
            minimize_fixed_geometry_material_phases(
                rod, positions, max_iterations=0
            )
        with self.assertRaises(ValueError):
            minimize_fixed_geometry_material_phases(
                rod, positions, tolerance=float("nan")
            )
        invalid_phases = rod.rest_material_phases.copy()
        invalid_phases[0] = np.nan
        with self.assertRaises(ValueError):
            minimize_fixed_geometry_material_phases(
                rod, positions, initial_phases=invalid_phases
            )

    def test_wrong_phase_dimension_is_rejected(self):
        positions = curved_points(16)
        rod = make_rod(positions)
        with self.assertRaises(ValueError):
            minimize_fixed_geometry_material_phases(
                rod, positions, initial_phases=np.zeros(3)
            )


if __name__ == "__main__":
    unittest.main()
