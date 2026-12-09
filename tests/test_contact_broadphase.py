import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_contact import closest_points_on_segments
from experiments.strand_dynamics.run_contact_broadphase import (
    DISTRIBUTIONS,
    _scene,
    run_case,
)
from experiments.strand_dynamics.contact_broadphase import (
    brute_force_aabb_candidates,
    segment_aabbs,
    spatial_hash_aabb_candidates,
    sweep_and_prune_aabb_candidates,
)


class SegmentAabbTests(unittest.TestCase):
    def test_static_bounds_include_segment_endpoints_and_radius(self):
        positions = np.array([
            [-1.0, 2.0, 0.0],
            [3.0, -2.0, 1.0],
            [0.0, 0.0, 0.0],
        ])
        lower, upper = segment_aabbs(positions, ((0, 1),), 0.25, skin=0.05)
        np.testing.assert_allclose(lower, [[-1.30, -2.30, -0.30]])
        np.testing.assert_allclose(upper, [[3.30, 2.30, 1.30]])

    def test_swept_bounds_enclose_both_endpoint_configurations(self):
        previous = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        current = np.array([[0.0, 2.0, 0.0], [1.0, 2.0, 0.0]])
        lower, upper = segment_aabbs(
            current, ((0, 1),), 0.1, previous_positions=previous
        )
        np.testing.assert_allclose(lower, [[-0.1, -0.1, -0.1]])
        np.testing.assert_allclose(upper, [[1.1, 2.1, 0.1]])

    def test_swept_bound_retains_candidate_for_a_midstep_crossing(self):
        previous = np.array([
            [-1.0, -2.0, 0.0], [1.0, -2.0, 0.0],
            [-0.1, 0.0, 0.0], [0.1, 0.0, 0.0],
        ])
        current = np.array([
            [-1.0, 2.0, 0.0], [1.0, 2.0, 0.0],
            [-0.1, 0.0, 0.0], [0.1, 0.0, 0.0],
        ])
        static_min, static_max = segment_aabbs(current, ((0, 1), (2, 3)), 0.0)
        swept_min, swept_max = segment_aabbs(
            current, ((0, 1), (2, 3)), 0.0, previous_positions=previous
        )
        self.assertEqual(brute_force_aabb_candidates(static_min, static_max), ())
        self.assertEqual(
            spatial_hash_aabb_candidates(swept_min, swept_max, 0.25), ((0, 1),)
        )

    def test_per_segment_radii_are_applied_independently(self):
        positions = np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [1.0, 1.0, 0.0],
        ])
        lower, upper = segment_aabbs(positions, ((0, 1), (2, 3)), [0.1, 0.4])
        np.testing.assert_allclose(lower[:, 1], [-0.1, 0.6])
        np.testing.assert_allclose(upper[:, 1], [0.1, 1.4])

    def test_invalid_segment_inputs_are_rejected(self):
        positions = np.zeros((3, 3))
        with self.assertRaises(ValueError):
            segment_aabbs(positions, ((0, 3),), 0.1)
        with self.assertRaises(ValueError):
            segment_aabbs(positions, ((0, 0),), 0.1)
        with self.assertRaises(ValueError):
            segment_aabbs(positions, ((0, 1),), -0.1)
        with self.assertRaises(ValueError):
            segment_aabbs(positions, ((0, 1),), [0.1, 0.2])
        with self.assertRaises(ValueError):
            segment_aabbs(positions, ((0, 1),), 0.1, previous_positions=np.zeros((2, 3)))


class SpatialHashBroadphaseTests(unittest.TestCase):
    def test_spatial_hash_matches_brute_force_on_deterministic_random_bounds(self):
        rng = np.random.default_rng(1729)
        for count in (0, 1, 2, 17, 64):
            lower = rng.uniform(-4.0, 4.0, size=(count, 3))
            widths = rng.uniform(0.0, 1.5, size=(count, 3))
            upper = lower + widths
            expected = brute_force_aabb_candidates(lower, upper)
            for cell_size in (0.1, 0.5, 1.0, 3.0):
                actual = spatial_hash_aabb_candidates(lower, upper, cell_size)
                self.assertEqual(actual, expected)

    def test_sweep_and_prune_matches_brute_force_on_deterministic_random_bounds(self):
        rng = np.random.default_rng(8675309)
        for count in (0, 1, 2, 17, 64, 127):
            lower = rng.uniform(-5.0, 5.0, size=(count, 3))
            upper = lower + rng.uniform(0.0, 2.0, size=(count, 3))
            expected = brute_force_aabb_candidates(lower, upper)
            self.assertEqual(sweep_and_prune_aabb_candidates(lower, upper), expected)

    def test_sweep_and_prune_preserves_touching_pairs_and_exclusions(self):
        lower = np.array([
            [0.0, 0.0, 0.0], [1.0, 0.2, 0.2], [1.0, 0.4, 0.4],
        ])
        upper = np.array([
            [1.0, 1.0, 1.0], [2.0, 0.8, 0.8], [2.0, 0.6, 0.6],
        ])
        self.assertEqual(
            sweep_and_prune_aabb_candidates(lower, upper),
            ((0, 1), (0, 2), (1, 2)),
        )
        self.assertEqual(
            sweep_and_prune_aabb_candidates(lower, upper, excluded_pairs=((2, 0),)),
            ((0, 1), (1, 2)),
        )

    def test_closed_aabbs_touching_at_cell_boundary_are_candidates(self):
        lower = np.array([[0.0, 0.0, 0.0], [1.0, 0.2, 0.2]])
        upper = np.array([[1.0, 1.0, 1.0], [2.0, 0.8, 0.8]])
        self.assertEqual(
            spatial_hash_aabb_candidates(lower, upper, 1.0), ((0, 1),)
        )

    def test_oversized_primitive_fallback_preserves_completeness(self):
        lower = np.array([
            [-100.0, -100.0, -100.0],
            [50.0, 50.0, 50.0],
            [100.0, 100.0, 100.0],
            [0.0, 0.0, 0.0],
        ])
        upper = np.array([
            [100.0, 100.0, 100.0],
            [51.0, 51.0, 51.0],
            [101.0, 101.0, 101.0],
            [0.5, 0.5, 0.5],
        ])
        expected = brute_force_aabb_candidates(lower, upper)
        actual = spatial_hash_aabb_candidates(
            lower, upper, 0.01, max_cells_per_primitive=8
        )
        self.assertEqual(actual, expected)

    def test_large_coordinate_to_cell_ratio_falls_back_without_overflow(self):
        lower = np.array([[1e308, 0.0, 0.0], [1e308, 0.0, 0.0]])
        upper = np.array([[1e308, 1.0, 1.0], [1e308, 2.0, 2.0]])
        expected = brute_force_aabb_candidates(lower, upper)
        self.assertEqual(
            spatial_hash_aabb_candidates(lower, upper, 1e-308), expected
        )

    def test_excluded_pairs_are_order_independent(self):
        lower = np.zeros((3, 3))
        upper = np.ones((3, 3))
        expected = ((0, 2),)
        self.assertEqual(
            brute_force_aabb_candidates(lower, upper, excluded_pairs=((1, 0), (1, 2))),
            expected,
        )
        self.assertEqual(
            spatial_hash_aabb_candidates(
                lower, upper, 0.25, excluded_pairs=((1, 0), (1, 2))
            ),
            expected,
        )

    def test_capsule_contacts_are_never_omitted_from_spatial_hash_candidates(self):
        positions = np.array([
            [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [0.2, 0.08, 0.0], [0.8, 0.08, 0.0],
            [2.0, -1.0, 0.0], [2.0, 1.0, 0.0],
            [2.09, -1.0, 0.0], [2.09, 1.0, 0.0],
            [4.0, 0.0, 0.0], [5.0, 0.0, 0.0],
            [4.0, 0.0, 0.5], [5.0, 0.0, 0.5],
        ])
        segments = tuple((2 * index, 2 * index + 1) for index in range(6))
        radii = np.full(len(segments), 0.05)
        lower, upper = segment_aabbs(positions, segments, radii)
        candidates = set(spatial_hash_aabb_candidates(lower, upper, 0.2))

        geometric_contacts = set()
        for first in range(len(segments)):
            for second in range(first + 1, len(segments)):
                first_nodes, second_nodes = segments[first], segments[second]
                point_a, point_b, _, _ = closest_points_on_segments(
                    positions[first_nodes[0]], positions[first_nodes[1]],
                    positions[second_nodes[0]], positions[second_nodes[1]],
                )
                if np.linalg.norm(point_a - point_b) <= radii[first] + radii[second]:
                    geometric_contacts.add((first, second))

        self.assertEqual(geometric_contacts, {(0, 1), (2, 3)})
        self.assertTrue(geometric_contacts.issubset(candidates))

    def test_invalid_hash_and_exclusion_inputs_are_rejected(self):
        lower = np.zeros((2, 3))
        upper = np.ones((2, 3))
        with self.assertRaises(ValueError):
            spatial_hash_aabb_candidates(lower, upper, 0.0)
        with self.assertRaises(ValueError):
            spatial_hash_aabb_candidates(lower, upper, 1.0, max_cells_per_primitive=0)
        with self.assertRaises(ValueError):
            spatial_hash_aabb_candidates(lower, upper, 1.0, excluded_pairs=((0, 2),))
        with self.assertRaises(ValueError):
            brute_force_aabb_candidates(lower, lower - 1.0)



class CollisionMaskFilteringTests(unittest.TestCase):
    def setUp(self):
        self.lower = np.zeros((4, 3))
        self.upper = np.ones((4, 3))
        self.groups = (0b001, 0b010, 0b001, 0b100)
        self.masks = (0b010, 0b001, 0b001, 0b001)

    def test_all_candidate_generators_apply_symmetric_group_mask_rules(self):
        expected = ((0, 1),)
        self.assertEqual(
            brute_force_aabb_candidates(
                self.lower, self.upper,
                collision_groups=self.groups, collision_masks=self.masks,
            ),
            expected,
        )
        self.assertEqual(
            sweep_and_prune_aabb_candidates(
                self.lower, self.upper,
                collision_groups=self.groups, collision_masks=self.masks,
            ),
            expected,
        )
        self.assertEqual(
            spatial_hash_aabb_candidates(
                self.lower, self.upper, 0.25,
                collision_groups=self.groups, collision_masks=self.masks,
                max_cells_per_primitive=1,
            ),
            expected,
        )

    def test_filters_are_bilateral_and_zero_masks_reject_pairs(self):
        self.assertEqual(
            brute_force_aabb_candidates(
                self.lower[:2], self.upper[:2],
                collision_groups=(0b001, 0b010),
                collision_masks=(0b010, 0),
            ),
            (),
        )

    def test_topology_exclusions_are_composed_with_collision_masks(self):
        self.assertEqual(
            spatial_hash_aabb_candidates(
                self.lower, self.upper, 0.25,
                excluded_pairs=((1, 0),),
                collision_groups=self.groups,
                collision_masks=self.masks,
            ),
            (),
        )

    def test_unfiltered_mode_retains_all_overlapping_pairs(self):
        expected = brute_force_aabb_candidates(self.lower, self.upper)
        self.assertEqual(
            sweep_and_prune_aabb_candidates(self.lower, self.upper),
            expected,
        )
        self.assertEqual(
            spatial_hash_aabb_candidates(self.lower, self.upper, 0.25),
            expected,
        )


    def test_filtered_candidates_match_oracle_on_deterministic_random_bounds(self):
        rng = np.random.default_rng(91357)
        count = 53
        lower = rng.uniform(-3.0, 3.0, size=(count, 3))
        upper = lower + rng.uniform(0.0, 1.25, size=(count, 3))
        groups = tuple(int(value) for value in rng.integers(0, 16, size=count))
        masks = tuple(int(value) for value in rng.integers(0, 16, size=count))
        excluded = tuple(
            (int(first), int(second))
            for first, second in rng.integers(0, count, size=(30, 2))
            if first != second
        )
        expected = brute_force_aabb_candidates(
            lower,
            upper,
            excluded_pairs=excluded,
            collision_groups=groups,
            collision_masks=masks,
        )
        self.assertEqual(
            sweep_and_prune_aabb_candidates(
                lower,
                upper,
                excluded_pairs=excluded,
                collision_groups=groups,
                collision_masks=masks,
            ),
            expected,
        )
        for cell_size in (0.15, 0.5, 1.5):
            self.assertEqual(
                spatial_hash_aabb_candidates(
                    lower,
                    upper,
                    cell_size,
                    excluded_pairs=excluded,
                    collision_groups=groups,
                    collision_masks=masks,
                ),
                expected,
            )

    def test_invalid_collision_filter_inputs_are_rejected(self):
        invalid_cases = (
            {"collision_groups": self.groups},
            {"collision_masks": self.masks},
            {"collision_groups": self.groups[:-1], "collision_masks": self.masks},
            {"collision_groups": (1, -1, 1, 1), "collision_masks": self.masks},
            {"collision_groups": (1.0, 2, 1, 4), "collision_masks": self.masks},
            {"collision_groups": (1, True, 1, 4), "collision_masks": self.masks},
        )
        for options in invalid_cases:
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    brute_force_aabb_candidates(self.lower, self.upper, **options)



class BroadphaseDistributionBenchmarkTests(unittest.TestCase):
    def test_scenario_generators_are_deterministic_and_finite(self):
        for distribution in DISTRIBUTIONS:
            with self.subTest(distribution=distribution):
                first = _scene(24, 1729, distribution)
                second = _scene(24, 1729, distribution)
                for first_array, second_array in zip(first[:3], second[:3]):
                    np.testing.assert_array_equal(first_array, second_array)
                    self.assertTrue(np.all(np.isfinite(first_array)))
                self.assertEqual(first[3], second[3])
                self.assertEqual(len(first[2]), 24)
                self.assertTrue(np.all(first[2] > 0.0))

    def test_each_distribution_matches_the_exhaustive_oracle(self):
        for distribution in DISTRIBUTIONS:
            with self.subTest(distribution=distribution):
                result = run_case(
                    24,
                    seed=1729,
                    distribution=distribution,
                    cell_sizes=(0.25, 1.0),
                    repeats=1,
                    max_cells_per_primitive=64,
                )
                self.assertEqual(result["distribution"], distribution)
                for cell_result in result["cell_size_sweep"]:
                    self.assertEqual(
                        cell_result["aabb_candidates"],
                        result["aabb_candidates"],
                    )
                self.assertGreaterEqual(result["candidate_fraction"], 0.0)
                self.assertLessEqual(result["candidate_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
