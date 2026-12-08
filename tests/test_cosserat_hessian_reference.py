import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_analytic import assemble_gauss_newton_hessian
from experiments.strand_dynamics.cosserat_derivatives import finite_difference_hessian
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp


class CosseratHessianReferenceTests(unittest.TestCase):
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

    @staticmethod
    def _relative_error(left, right):
        return float(np.linalg.norm(left - right) / max(
            float(np.linalg.norm(right)), np.finfo(np.float64).tiny
        ))

    def test_exact_energy_hessian_reduces_to_gauss_newton_at_rest(self):
        exact = finite_difference_hessian(
            self.rod, self.rest_positions, self.rest_rotations, step=8e-4
        )
        gauss_newton = assemble_gauss_newton_hessian(
            self.rod, self.rest_positions, self.rest_rotations
        )
        self.assertLess(self._relative_error(exact, gauss_newton), 2e-4)
        np.testing.assert_allclose(exact, exact.T, rtol=2e-5, atol=2e-6)

    def test_deformed_configuration_has_measurable_non_gauss_newton_curvature(self):
        exact_coarse = finite_difference_hessian(
            self.rod, self.positions, self.rotations, step=8e-4
        )
        exact_fine = finite_difference_hessian(
            self.rod, self.positions, self.rotations, step=4e-4
        )
        gauss_newton = assemble_gauss_newton_hessian(
            self.rod, self.positions, self.rotations
        )

        # The step sweep checks that the observed correction is not dominated
        # by the finite-difference step selected for this small reference rod.
        self.assertLess(self._relative_error(exact_coarse, exact_fine), 5e-3)
        self.assertGreater(self._relative_error(exact_fine, gauss_newton), 1e-4)
        np.testing.assert_allclose(exact_fine, exact_fine.T, rtol=2e-5, atol=2e-6)

    def test_finite_difference_hessian_rejects_invalid_step(self):
        with self.assertRaises(ValueError):
            finite_difference_hessian(
                self.rod, self.positions, self.rotations, step=0.0
            )


if __name__ == "__main__":
    unittest.main()
