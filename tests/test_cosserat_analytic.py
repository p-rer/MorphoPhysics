import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_analytic import (
    analytic_energy_gradient,
    assemble_gauss_newton_hessian,
    gauss_newton_element_hessians,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp


def make_analytic_fixture():
    parameter = np.linspace(0.0, 1.0, 5)
    rest_positions = np.column_stack((
        0.3 * np.cos(parameter),
        0.3 * np.sin(parameter),
        0.12 * parameter,
    ))
    rest_rotations = np.stack([
        so3_exp(np.array((0.02 * value, -0.01 * value, 0.015 * value)))
        for value in parameter
    ])
    rod = DiscreteCosseratRod(
        rest_positions,
        rest_rotations,
        shear_stiffness=np.diag((2.0, 3.0, 5.0)),
        curvature_stiffness=np.diag((0.08, 0.11, 0.04)),
    )
    positions = rest_positions + np.column_stack((
        0.004 * np.sin(np.pi * parameter),
        0.002 * np.cos(np.pi * parameter),
        0.001 * np.sin(2.0 * np.pi * parameter),
    ))
    rotations = np.stack([
        so3_exp(np.array((0.012 * i, -0.007 * i, 0.004 * i))) @ rest_rotations[i]
        for i in range(len(parameter))
    ])
    return rod, positions, rotations


class CosseratAnalyticDerivativeTests(unittest.TestCase):
    def test_analytic_energy_gradient_matches_world_left_finite_differences(self):
        rod, positions, rotations = make_analytic_fixture()
        analytic = analytic_energy_gradient(rod, positions, rotations)
        numerical = np.zeros_like(analytic)
        step = 1e-6
        for node in range(len(positions)):
            for component in range(6):
                plus_positions = positions.copy()
                minus_positions = positions.copy()
                plus_rotations = rotations.copy()
                minus_rotations = rotations.copy()
                if component < 3:
                    plus_positions[node, component] += step
                    minus_positions[node, component] -= step
                else:
                    direction = np.zeros(3)
                    direction[component - 3] = step
                    plus_rotations[node] = so3_exp(direction) @ rotations[node]
                    minus_rotations[node] = so3_exp(-direction) @ rotations[node]
                numerical[node, component] = (
                    rod.elastic_energy(plus_positions, plus_rotations)["total"]
                    - rod.elastic_energy(minus_positions, minus_rotations)["total"]
                ) / (2.0 * step)
        np.testing.assert_allclose(analytic, numerical, rtol=2e-5, atol=2e-7)

    def test_gauss_newton_hessian_is_psd_symmetric_and_block_tridiagonal(self):
        rod, positions, rotations = make_analytic_fixture()
        elements = gauss_newton_element_hessians(rod, positions, rotations)
        assembled = assemble_gauss_newton_hessian(rod, positions, rotations)
        dofs = 6 * len(positions)
        dense_reference = np.zeros((dofs, dofs))
        for edge, block in enumerate(elements):
            self.assertEqual(block.shape, (12, 12))
            np.testing.assert_allclose(block, block.T, rtol=0.0, atol=1e-12)
            self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(block))), -1e-10)
            start = 6 * edge
            dense_reference[start:start + 12, start:start + 12] += block
        np.testing.assert_allclose(assembled, dense_reference, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(assembled, assembled.T, rtol=0.0, atol=1e-12)
        self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(assembled))), -1e-9)
        for row_node in range(len(positions)):
            for col_node in range(len(positions)):
                if abs(row_node - col_node) > 1:
                    row = slice(6 * row_node, 6 * (row_node + 1))
                    col = slice(6 * col_node, 6 * (col_node + 1))
                    np.testing.assert_allclose(assembled[row, col], 0.0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
