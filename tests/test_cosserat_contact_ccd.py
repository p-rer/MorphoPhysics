import unittest

import numpy as np

from experiments.strand_dynamics.contact_broadphase import (
    segment_aabbs,
    spatial_hash_aabb_candidates,
)
from experiments.strand_dynamics.cosserat_contact_ccd import (
    conservative_advancement_segment_contact,
)


class ConservativeAdvancementSegmentContactTests(unittest.TestCase):
    def test_fast_midstep_crossing_bounds_earliest_possible_contact_time(self):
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
        self.assertLessEqual(result.evaluation_time, expected_time)
        earliest_possible = (
            result.evaluation_time + result.minimum_remaining_time_to_contact
        )
        self.assertLessEqual(earliest_possible, expected_time + 1e-12)
        self.assertGreaterEqual(earliest_possible, expected_time - 1e-12)
        self.assertLessEqual(result.minimum_remaining_time_to_contact, 1e-6)
        self.assertGreater(result.iterations, 0)
        self.assertAlmostEqual(result.speed_bound, 2.0)

    def test_spatial_hash_candidate_can_be_rejected_as_geometric_near_miss(self):
        positions = np.array([
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-0.5, 0.08, 0.08],
            [0.5, 0.08, 0.08],
        ])
        segment_pairs = ((0, 1), (2, 3))
        lower, upper = segment_aabbs(
            positions, segment_pairs, np.array([0.05, 0.05])
        )
        self.assertEqual(
            spatial_hash_aabb_candidates(lower, upper, 0.1), ((0, 1),)
        )

        result = conservative_advancement_segment_contact(
            positions,
            positions,
            segment_pairs,
            0.1,
        )
        self.assertEqual(result.status, "no_hit")
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.speed_bound, 0.0)
        self.assertEqual(result.evaluation_time, 1.0)
        self.assertAlmostEqual(
            result.distance_at_evaluation, np.sqrt(0.08**2 + 0.08**2)
        )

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
        self.assertEqual(result.evaluation_time, 0.0)
        self.assertEqual(result.minimum_remaining_time_to_contact, 0.0)
        self.assertAlmostEqual(result.distance_at_evaluation, 0.08)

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
        self.assertLess(result.evaluation_time, 1.0)
        self.assertGreater(result.minimum_remaining_time_to_contact, 1e-15)
        self.assertGreater(result.iterations, 0)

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
