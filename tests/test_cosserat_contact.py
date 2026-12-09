import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_contact import (
    closest_points_on_segments,
    finite_difference_segment_contact_hessian,
    segment_contact_gauss_newton_hessian,
    segment_contact_gradient,
    segment_contact_energy,
    segment_contact_support_edges,
)


class CosseratSegmentContactTests(unittest.TestCase):
    def setUp(self):
        self.positions = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.3, -0.2, 0.015],
            [0.7, 0.2, 0.015],
            [2.0, 1.0, 0.0],
        ])

    def test_closest_points_are_interior_and_distance_is_correct(self):
        first, second, s, t = closest_points_on_segments(
            self.positions[0], self.positions[1],
            self.positions[2], self.positions[3],
        )
        self.assertGreater(s, 0.0)
        self.assertLess(s, 1.0)
        self.assertGreater(t, 0.0)
        self.assertLess(t, 1.0)
        self.assertAlmostEqual(float(np.linalg.norm(first - second)), 0.015, places=12)

    def test_capsule_penalty_is_zero_outside_and_quadratic_inside(self):
        outside = self.positions.copy()
        outside[2:, 2] += 0.2
        self.assertEqual(
            segment_contact_energy(
                outside, (0, 1), (2, 3),
                effective_radius=0.04, penalty_stiffness=100.0,
            ),
            0.0,
        )
        energy = segment_contact_energy(
            self.positions, (0, 1), (2, 3),
            effective_radius=0.04, penalty_stiffness=100.0,
        )
        self.assertAlmostEqual(energy, 0.5 * 100.0 * (0.04 - 0.015) ** 2, places=12)

    def test_contact_hessian_is_symmetric_and_supported_on_four_endpoint_clique(self):
        hessian = finite_difference_segment_contact_hessian(
            self.positions, (0, 1), (2, 3),
            effective_radius=0.04, penalty_stiffness=100.0, step=2e-5,
        )
        np.testing.assert_allclose(hessian, hessian.T, rtol=0.0, atol=0.0)
        self.assertLess(float(np.min(np.linalg.eigvalsh(hessian))), -1e-3)
        support = {0, 1, 2, 3}
        for row in range(len(self.positions)):
            for col in range(len(self.positions)):
                if row not in support or col not in support:
                    row_slice = slice(3 * row, 3 * row + 3)
                    col_slice = slice(3 * col, 3 * col + 3)
                    np.testing.assert_array_equal(hessian[row_slice, col_slice], 0.0)
        self.assertEqual(
            segment_contact_support_edges((0, 1), (2, 3)),
            ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
        )

    def test_contact_gradient_matches_centered_finite_difference(self):
        analytic = segment_contact_gradient(
            self.positions, (0, 1), (2, 3),
            effective_radius=0.04, penalty_stiffness=100.0,
        )
        numerical = np.zeros_like(analytic)
        step = 1e-6
        for node in range(len(self.positions)):
            for axis in range(3):
                plus = self.positions.copy()
                minus = self.positions.copy()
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
        np.testing.assert_allclose(analytic, numerical, rtol=2e-6, atol=2e-8)

    def test_contact_gauss_newton_hessian_is_psd_and_has_four_node_support(self):
        hessian = segment_contact_gauss_newton_hessian(
            self.positions, (0, 1), (2, 3),
            effective_radius=0.04, penalty_stiffness=100.0,
        )
        np.testing.assert_allclose(hessian, hessian.T, rtol=0.0, atol=0.0)
        self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(hessian))), -1e-12)
        outside = slice(12, 15)
        np.testing.assert_array_equal(hessian[outside, :], 0.0)
        np.testing.assert_array_equal(hessian[:, outside], 0.0)

    def test_coincident_centerlines_have_no_defined_contact_normal(self):
        coincident = self.positions.copy()
        coincident[2:4, 2] = 0.0
        with self.assertRaises(ValueError):
            segment_contact_gradient(
                coincident, (0, 1), (2, 3),
                effective_radius=0.04, penalty_stiffness=100.0,
            )

    def test_parallel_segments_reject_derivative_oracles_but_keep_energy_defined(self):
        parallel = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.2, 0.0, 0.02],
            [0.8, 0.0, 0.02],
        ])
        self.assertGreater(
            segment_contact_energy(
                parallel, (0, 1), (2, 3),
                effective_radius=0.04, penalty_stiffness=100.0,
            ),
            0.0,
        )
        with self.assertRaises(ValueError):
            segment_contact_gradient(
                parallel, (0, 1), (2, 3),
                effective_radius=0.04, penalty_stiffness=100.0,
            )
        with self.assertRaises(ValueError):
            segment_contact_gauss_newton_hessian(
                parallel, (0, 1), (2, 3),
                effective_radius=0.04, penalty_stiffness=100.0,
            )

    def test_contact_energy_rejects_invalid_or_degenerate_inputs(self):
        with self.assertRaises(ValueError):
            segment_contact_energy(
                self.positions, (0, 0), (2, 3),
                effective_radius=0.04, penalty_stiffness=100.0,
            )
        with self.assertRaises(ValueError):
            segment_contact_energy(
                self.positions, (0, 1), (2, 9),
                effective_radius=0.04, penalty_stiffness=100.0,
            )
        with self.assertRaises(ValueError):
            closest_points_on_segments(
                self.positions[0], self.positions[0],
                self.positions[2], self.positions[3],
            )


if __name__ == "__main__":
    unittest.main()
