import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_analytic import assemble_gauss_newton_hessian
from experiments.strand_dynamics.cosserat_derivatives import (
    finite_difference_hessian,
    perturbed_configuration,
)
from experiments.strand_dynamics.cosserat_exact_hessian import (
    assemble_exact_hessian,
    element_strain_hessians,
    exact_element_hessians,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp


class CosseratExactElementHessianTests(unittest.TestCase):
    def setUp(self):
        parameter = np.linspace(0.0, 0.8, 3)
        self.rest_positions = np.column_stack((
            0.25 * np.cos(parameter),
            0.25 * np.sin(parameter),
            0.1 * parameter,
        ))
        self.rest_rotations = np.stack([
            so3_exp(np.array((0.04 * i, -0.025 * i, 0.03 * i)))
            for i in range(len(parameter))
        ])
        self.rod = DiscreteCosseratRod(
            self.rest_positions,
            self.rest_rotations,
            shear_stiffness=np.array((
                (3.0, 0.2, 0.0),
                (0.2, 2.0, 0.1),
                (0.0, 0.1, 1.5),
            )),
            curvature_stiffness=np.array((
                (2.5, 0.1, 0.0),
                (0.1, 1.8, 0.15),
                (0.0, 0.15, 2.2),
            )),
        )
        self.positions = self.rest_positions.copy()
        self.positions[1] += np.array((0.045, -0.028, 0.021))
        self.positions[2] += np.array((-0.018, 0.012, 0.009))
        self.rotations = self.rest_rotations.copy()
        self.rotations[1] = (
            so3_exp(np.array((0.11, -0.075, 0.06))) @ self.rotations[1]
        )
        self.rotations[2] = (
            so3_exp(np.array((-0.065, 0.09, 0.08))) @ self.rotations[2]
        )

    def _strain(self, positions, rotations):
        shear, curvature = self.rod.segment_strains(positions, rotations)
        return np.concatenate((shear, curvature), axis=1)

    def _relative_error(self, left, right):
        denominator = max(float(np.linalg.norm(right)), np.finfo(np.float64).tiny)
        return float(np.linalg.norm(left - right) / denominator)

    def test_element_strain_second_directional_derivatives_match_centered_difference(self):
        hessians = element_strain_hessians(
            self.rod, self.positions, self.rotations
        )
        rng = np.random.default_rng(20261208)
        step = 2e-4
        base = self._strain(self.positions, self.rotations)
        for edge in range(len(hessians)):
            for _ in range(4):
                direction = rng.normal(size=12)
                direction /= np.linalg.norm(direction)
                increment = np.zeros((len(self.positions), 6))
                increment[edge] = direction[:6]
                increment[edge + 1] = direction[6:]
                plus_positions, plus_rotations = perturbed_configuration(
                    self.rod, self.positions, self.rotations, step * increment
                )
                minus_positions, minus_rotations = perturbed_configuration(
                    self.rod, self.positions, self.rotations, -step * increment
                )
                numerical = (
                    self._strain(plus_positions, plus_rotations)[edge]
                    - 2.0 * base[edge]
                    + self._strain(minus_positions, minus_rotations)[edge]
                ) / step**2
                analytic = np.einsum(
                    "aij,i,j->a",
                    hessians[edge],
                    direction,
                    direction,
                )
                np.testing.assert_allclose(
                    analytic, numerical, rtol=2e-5, atol=2e-6
                )
            np.testing.assert_allclose(
                hessians[edge],
                np.swapaxes(hessians[edge], 1, 2),
                rtol=2e-10,
                atol=2e-10,
            )

    def test_exact_element_energy_hessians_match_dense_finite_difference_reference(self):
        exact = assemble_exact_hessian(
            self.rod, self.positions, self.rotations
        )
        coarse = finite_difference_hessian(
            self.rod, self.positions, self.rotations, step=4e-4
        )
        fine = finite_difference_hessian(
            self.rod, self.positions, self.rotations, step=2e-4
        )
        self.assertLess(self._relative_error(coarse, fine), 2e-4)
        self.assertLess(self._relative_error(exact, fine), 2e-5)
        np.testing.assert_allclose(exact, exact.T, rtol=2e-10, atol=2e-10)

    def test_exact_hessian_reduces_to_gauss_newton_at_rest(self):
        exact_blocks = exact_element_hessians(
            self.rod, self.rest_positions, self.rest_rotations
        )
        gn = assemble_gauss_newton_hessian(
            self.rod, self.rest_positions, self.rest_rotations
        )
        exact = assemble_exact_hessian(
            self.rod, self.rest_positions, self.rest_rotations
        )
        np.testing.assert_allclose(exact_blocks, np.asarray([
            gn[6 * edge : 6 * edge + 12, 6 * edge : 6 * edge + 12]
            for edge in range(len(exact_blocks))
        ]), rtol=2e-10, atol=2e-10)
        np.testing.assert_allclose(exact, gn, rtol=2e-10, atol=2e-10)

    def test_exact_hessian_preserves_path_sparsity_and_need_not_be_psd(self):
        exact = assemble_exact_hessian(
            self.rod, self.positions, self.rotations
        )
        gn = assemble_gauss_newton_hessian(
            self.rod, self.positions, self.rotations
        )
        node_count = len(self.positions)
        for i in range(node_count):
            for j in range(node_count):
                if abs(i - j) > 1:
                    block = exact[6*i:6*(i+1), 6*j:6*(j+1)]
                    np.testing.assert_array_equal(block, np.zeros((6, 6)))
        self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(gn))), -2e-10)
        self.assertLess(float(np.min(np.linalg.eigvalsh(exact))), -1e-4)

    def test_invalid_rotation_chart_is_rejected(self):
        rotations = self.rotations.copy()
        relative = so3_exp(np.array((np.pi - 1e-8, 0.0, 0.0)))
        rotations[1] = (
            rotations[0] @ relative @ self.rod.rest_relative_rotations[0]
        )
        with self.assertRaises(ValueError):
            element_strain_hessians(self.rod, self.positions, rotations)


if __name__ == "__main__":
    unittest.main()
