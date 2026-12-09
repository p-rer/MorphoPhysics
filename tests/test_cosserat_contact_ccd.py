import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_contact_ccd import (
    conservative_advancement_segment_contact,
)


class ConservativeAdvancementSegmentContactTests(unittest.TestCase):
    def test_fast_midstep_crossing_is_detected_when_endpoint_discrete_test_misses(self):
        previous = np.array([
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -0.1, -1.0],
            [0.0, 0.1, -1.0],
        ])
        current = previous.copy()
        current[2:, 2] = 1.0
        expected_time = 0.49
        radius = 0.02

        self.assertGreater(abs(current[2, 2]), radius)
        result = conservative_advancement_segment_contact(
            previous,
            current,
            ((0, 1), (2, 3)),
            radius,
            time_tolerance=1e-6,
        )

        self.assertEqual(result.status, "possible_contact")
        self.assertLessEqual(result.time_lower, expected_time)
        self.assertGreaterEqual(result.time_upper, expected_time)
        self.assertLessEqual(result.time_upper - result.time_lower, 1e-6)
        self.assertGreater(result.iterations, 0)
        self.assertAlmostEqual(result.speed_bound, 2.0)

    def test_stationary_aabb_false_positive_is_rejected_by_distance_query(self):
        positions = np.array([
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-0.5, 0.08, 0.08],
            [0.5, 0.08, 0.08],
        ])
        result = conservative_advancement_segment_contact(
            positions,
            positions,
            ((0, 1), (2, 3)),
            0.1,
        )
        self.assertEqual(result.status, "no_hit")
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.speed_bound, 0.0)
        self.assertEqual(result.evaluation_time, 1.0)
        self.assertAlmostEqual(result.distance_at_evaluation, np.sqrt(0.08**2 + 0.08**2))

    def test_proven_no_hit_reports_distance_at_end_of_step(self):
        previous = np.array([
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-0.5, 1.0, 0.0],
            [0.5, 1.0, 0.0],
        ])
        current = previous.copy()
        current[2:, 1] = 2.0
        result = conservative_advancement_segment_contact(
            previous, current, ((0, 1), (2, 3)), 0.1
        )
        self.assertEqual(result.status, "no_hit")
        self.assertEqual(result.time_lower, 1.0)
        self.assertEqual(result.time_upper, 1.0)
        self.assertEqual(result.evaluation_time, 1.0)
        self.assertAlmostEqual(result.distance_at_evaluation, 2.0)

    def test_initial_overlap_is_reported_without_advancement(self):
        positions = np.array([
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-0.5, 0.08, 0.0],
            [0.5, 0.08, 0.0],
        ])
        result = conservative_advancement_segment_contact(
            positions,
            positions,
            ((0, 1), (2, 3)),
            0.1,
        )
        self.assertEqual(result.status, "initial_contact")
        self.assertEqual(result.time_lower, 0.0)
        self.assertEqual(result.time_upper, 0.0)
        self.assertAlmostEqual(result.distance_at_evaluation, 0.08)
        self.assertEqual(result.evaluation_time, 0.0)

    def test_iteration_exhaustion_is_unresolved_not_a_false_no_hit(self):
        previous = np.array([
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -0.1, -1.0],
            [0.0, 0.1, -1.0],
        ])
        current = previous.copy()
        current[2:, 2] = 1.0
        result = conservative_advancement_segment_contact(
            previous,
            current,
            ((0, 1), (2, 3)),
            0.02,
            time_tolerance=1e-15,
            max_iterations=1,
        )
        self.assertEqual(result.status, "unresolved")
        self.assertLess(result.time_lower, result.time_upper)
        self.assertGreater(result.iterations, 0)
        self.assertEqual(result.evaluation_time, result.time_lower)

    def test_duplicate_and_invalid_segment_indices_are_rejected(self):
        positions = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ])
        with self.assertRaises(ValueError):
            conservative_advancement_segment_contact(
                positions, positions, ((0, 1), (1, 2)), 0.1
            )
        with self.assertRaises(ValueError):
            conservative_advancement_segment_contact(
                positions, positions, ((0, 1), (2, 8)), 0.1
            )
        with self.assertRaises(ValueError):
            conservative_advancement_segment_contact(
                positions, positions, ((0, 1),), 0.1
            )

    def test_invalid_tolerances_and_radius_are_rejected(self):
        positions = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ])
        with self.assertRaises(ValueError):
            conservative_advancement_segment_contact(
                positions, positions, ((0, 1), (2, 3)), -0.1
            )
        with self.assertRaises(ValueError):
            conservative_advancement_segment_contact(
                positions, positions, ((0, 1), (2, 3)), 0.1,
                time_tolerance=0.0,
            )
        with self.assertRaises(ValueError):
            conservative_advancement_segment_contact(
                positions, positions, ((0, 1), (2, 3)), 0.1,
                max_iterations=True,
            )


if __name__ == "__main__":
    unittest.main()
