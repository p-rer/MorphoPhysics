import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_analytic import (
    analytic_energy_gradient,
    assemble_gauss_newton_hessian,
    gauss_newton_element_hessians,
    segment_strain_jacobians,
    so3_left_jacobian_inverse,
)
from experiments.strand_dynamics.cosserat_derivatives import (
    finite_difference_gradient,
    perturbed_configuration,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp


class CosseratAnalyticDerivativeTests(unittest.TestCase):
    def setUp(self):
        parameter = np.linspace(0.0, 0.8, 4)
        self.rest_positions = np.column_stack((
            0.25 * np.cos(parameter),
            0.25 * np.sin(parameter),
            0.1 * parameter,
        ))
        self.rest_rotations = np.stack([
            so3_exp(np.array((0.04 * i, -0.025 * i, 0.03 * i)))
            for i in range(len(parameter))
        ])
        self.rod = DiscreteCosseratRod(self.rest_positions, self.rest_rotations)
        self.positions = self.rest_positions.copy()
        self.positions[1] += np.array((0.012, -0.008, 0.006))
        self.rotations = self.rest_rotations.copy()
        self.rotations[2] = (
            so3_exp(np.array((0.025, -0.018, 0.012))) @ self.rotations[2]
        )

    def _strains(self, positions, rotations):
        shear, curvature = self.rod.segment_strains(positions, rotations)
        return np.concatenate((shear, curvature), axis=1)

    def test_so3_validation_uses_cpp_absolute_tolerance(self):
        from experiments.strand_dynamics.cosserat_rod import so3_log

        near_invalid = np.diag((1.0 + 1.5e-9, 1.0, 1.0))
        with self.assertRaises(ValueError):
            so3_log(near_invalid)

        rotations = np.broadcast_to(
            near_invalid, (len(self.rest_positions), 3, 3)
        ).copy()
        with self.assertRaises(ValueError):
            DiscreteCosseratRod(self.rest_positions, rotations)

    def test_left_jacobian_inverse_matches_exp_log_differential(self):
        phi = np.array((0.31, -0.22, 0.17))
        direction = np.array((-0.3, 0.7, 0.2))
        direction /= np.linalg.norm(direction)
        step = 2e-7
        base = so3_exp(phi)
        plus = so3_exp(step * direction) @ base
        minus = so3_exp(-step * direction) @ base
        numerical = (
            self._log_rotation(plus) - self._log_rotation(minus)
        ) / (2.0 * step)
        predicted = so3_left_jacobian_inverse(phi) @ direction
        np.testing.assert_allclose(numerical, predicted, rtol=2e-7, atol=2e-8)

    @staticmethod
    def _log_rotation(rotation):
        from experiments.strand_dynamics.cosserat_rod import so3_log
        return so3_log(rotation)

    def test_element_strain_jacobians_match_centered_differences(self):
        jacobians = segment_strain_jacobians(
            self.rod, self.positions, self.rotations
        )
        step = 2e-7
        for edge in range(len(jacobians)):
            for local_dof in range(12):
                increment = np.zeros((len(self.positions), 6))
                node = edge + local_dof // 6
                component = local_dof % 6
                increment[node, component] = step
                plus_positions, plus_rotations = perturbed_configuration(
                    self.rod, self.positions, self.rotations, increment
                )
                increment[node, component] = -step
                minus_positions, minus_rotations = perturbed_configuration(
                    self.rod, self.positions, self.rotations, increment
                )
                numerical = (
                    self._strains(plus_positions, plus_rotations)[edge]
                    - self._strains(minus_positions, minus_rotations)[edge]
                ) / (2.0 * step)
                np.testing.assert_allclose(
                    jacobians[edge, :, local_dof],
                    numerical,
                    rtol=2e-5,
                    atol=2e-7,
                )

    def test_analytic_energy_gradient_matches_reference_oracle(self):
        analytic = analytic_energy_gradient(
            self.rod, self.positions, self.rotations
        )
        numerical = finite_difference_gradient(
            self.rod, self.positions, self.rotations, step=2e-6
        )
        np.testing.assert_allclose(analytic, numerical, rtol=3e-5, atol=3e-7)

    def test_gauss_newton_blocks_are_symmetric_positive_semidefinite(self):
        blocks = gauss_newton_element_hessians(
            self.rod, self.positions, self.rotations
        )
        self.assertEqual(blocks.shape, (len(self.positions) - 1, 12, 12))
        for block in blocks:
            np.testing.assert_allclose(block, block.T, atol=2e-12, rtol=2e-12)
            self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(block))), -2e-10)


    def test_assembled_gauss_newton_matrix_is_path_banded_and_psd(self):
        matrix = assemble_gauss_newton_hessian(
            self.rod, self.positions, self.rotations
        )
        np.testing.assert_allclose(matrix, matrix.T, atol=2e-12, rtol=2e-12)
        self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(matrix))), -2e-10)
        node_count = len(self.positions)
        for i in range(node_count):
            for j in range(node_count):
                if abs(i - j) > 1:
                    block = matrix[6*i:6*(i+1), 6*j:6*(j+1)]
                    np.testing.assert_array_equal(block, np.zeros((6, 6)))

    def test_analytic_gradient_with_coupled_spd_material_metrics(self):
        shear = np.array(((3.0, 0.2, 0.0), (0.2, 2.0, 0.1), (0.0, 0.1, 1.5)))
        curvature = np.array(((2.5, 0.1, 0.0), (0.1, 1.8, 0.15), (0.0, 0.15, 2.2)))
        rod = DiscreteCosseratRod(
            self.rest_positions, self.rest_rotations,
            shear_stiffness=shear, curvature_stiffness=curvature,
        )
        analytic = analytic_energy_gradient(rod, self.positions, self.rotations)
        numerical = finite_difference_gradient(
            rod, self.positions, self.rotations, step=2e-6
        )
        np.testing.assert_allclose(analytic, numerical, rtol=4e-5, atol=4e-7)

    def test_analytic_gradient_is_objective_under_global_rotation(self):
        global_rotation = so3_exp(np.array((0.23, -0.17, 0.11)))
        rotated_positions = (global_rotation @ self.positions.T).T
        rotated_rotations = np.einsum(
            "ij,njk->nik", global_rotation, self.rotations
        )
        rotated_rest_positions = (global_rotation @ self.rest_positions.T).T
        rotated_rest_rotations = np.einsum(
            "ij,njk->nik", global_rotation, self.rest_rotations
        )
        rotated_rod = DiscreteCosseratRod(
            rotated_rest_positions,
            rotated_rest_rotations,
            shear_stiffness=self.rod.shear_stiffness,
            curvature_stiffness=self.rod.curvature_stiffness,
        )
        rotated = analytic_energy_gradient(
            rotated_rod, rotated_positions, rotated_rotations
        )
        transform = np.zeros((6, 6))
        transform[:3, :3] = global_rotation
        transform[3:, 3:] = global_rotation
        original = analytic_energy_gradient(
            self.rod, self.positions, self.rotations
        )
        expected = np.einsum("ij,nj->ni", transform, original)
        np.testing.assert_allclose(rotated, expected, rtol=2e-10, atol=2e-10)


    def test_inverse_left_jacobian_directional_derivative_matches_centered_difference(self):
        from experiments.strand_dynamics.cosserat_analytic import (
            so3_left_jacobian_inverse_directional_derivative,
        )

        rng = np.random.default_rng(20261208)
        cases = [
            (np.array((1e-7, -2e-7, 3e-7)), rng.normal(size=3)),
            (np.array((8e-4, -3e-4, 5e-4)), rng.normal(size=3)),
        ]
        for _ in range(100):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            angle = rng.uniform(0.02, 2.8)
            cases.append((angle * axis, rng.normal(size=3)))

        step = 2e-6
        for phi, direction in cases:
            plus = so3_left_jacobian_inverse(phi + step * direction)
            minus = so3_left_jacobian_inverse(phi - step * direction)
            numerical = (plus - minus) / (2.0 * step)
            analytic = so3_left_jacobian_inverse_directional_derivative(
                phi, direction
            )
            np.testing.assert_allclose(
                analytic, numerical, rtol=2e-7, atol=3e-9
            )

    def test_inverse_left_jacobian_directional_derivative_rejects_invalid_inputs(self):
        from experiments.strand_dynamics.cosserat_analytic import (
            so3_left_jacobian_inverse_directional_derivative,
        )

        with self.assertRaises(ValueError):
            so3_left_jacobian_inverse_directional_derivative(
                np.zeros(3), np.array((np.inf, 0.0, 0.0))
            )
        with self.assertRaises(ValueError):
            so3_left_jacobian_inverse_directional_derivative(
                np.array((np.pi, 0.0, 0.0)), np.ones(3)
            )

    def test_left_jacobian_rejects_invalid_and_cut_locus_inputs(self):
        with self.assertRaises(ValueError):
            so3_left_jacobian_inverse(np.array((np.nan, 0.0, 0.0)))
        with self.assertRaises(ValueError):
            so3_left_jacobian_inverse(np.array((np.pi, 0.0, 0.0)))


if __name__ == "__main__":
    unittest.main()
