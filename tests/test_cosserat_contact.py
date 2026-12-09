import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_contact import (
    closest_points_on_segments,
    finite_difference_segment_contact_hessian,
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
