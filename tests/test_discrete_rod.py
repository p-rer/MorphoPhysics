import unittest

import numpy as np

from experiments.strand_dynamics.discrete_rod import DiscreteRod


def straight_rod(count=12):
    positions = np.zeros((count, 3), dtype=np.float64)
    positions[:, 2] = np.linspace(0.0, 1.0, count)
    return positions


def curved_rod(count=16):
    angle = np.linspace(0.0, 1.2, count)
    return np.column_stack((0.4 * np.cos(angle), 0.4 * np.sin(angle), 0.1 * angle))


def helical_rod(count=24):
    angle = np.linspace(0.0, 4.0 * np.pi, count)
    return np.column_stack((0.2 * np.cos(angle), 0.2 * np.sin(angle), 0.04 * angle))


class DiscreteRodTests(unittest.TestCase):
    def make_rod(self, positions):
        return DiscreteRod(
            positions,
            axial_rigidity=120.0,
            bending_rigidity=(0.8, 1.4),
            torsional_rigidity=0.6,
        )

    def test_straight_curved_and_helical_rest_states_have_zero_energy(self):
        for positions in (straight_rod(), curved_rod(), helical_rod()):
            rod = self.make_rod(positions)
            energy = rod.elastic_energy()
            self.assertAlmostEqual(energy["stretch"], 0.0, places=12)
            self.assertAlmostEqual(energy["bend"], 0.0, places=12)
            self.assertAlmostEqual(energy["twist"], 0.0, places=12)
            self.assertAlmostEqual(energy["total"], 0.0, places=12)

    def test_axial_extension_changes_only_stretch_energy(self):
        positions = straight_rod()
        rod = self.make_rod(positions)
        deformed = positions.copy()
        deformed[6:, 2] += 0.05
        energy = rod.elastic_energy(deformed)
        self.assertGreater(energy["stretch"], 0.0)
        self.assertAlmostEqual(energy["bend"], 0.0, places=12)
        self.assertAlmostEqual(energy["twist"], 0.0, places=12)

    def test_material_twist_changes_only_twist_energy_for_straight_rod(self):
        rod = self.make_rod(straight_rod())
        twist = rod.rest_twist_angles.copy()
        twist[4] += 0.3
        energy = rod.elastic_energy(twist_angles=twist)
        self.assertAlmostEqual(energy["stretch"], 0.0, places=12)
        self.assertAlmostEqual(energy["bend"], 0.0, places=12)
        self.assertGreater(energy["twist"], 0.0)

    def test_bending_with_preserved_edge_lengths_changes_bending_energy(self):
        positions = straight_rod()
        rod = self.make_rod(positions)
        edge_lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        directions = np.tile(np.array([0.0, 0.0, 1.0]), (len(edge_lengths), 1))
        directions[5:] = np.array([0.15, 0.0, np.sqrt(1.0 - 0.15**2)])
        deformed = np.vstack((
            positions[0],
            positions[0] + np.cumsum(directions * edge_lengths[:, None], axis=0),
        ))
        energy = rod.elastic_energy(deformed)
        self.assertAlmostEqual(energy["stretch"], 0.0, places=12)
        self.assertGreater(energy["bend"], 0.0)
        self.assertAlmostEqual(energy["twist"], 0.0, places=12)

    def test_rest_twist_is_preserved_for_helical_reference(self):
        positions = helical_rod()
        twists = np.linspace(-0.2, 0.3, len(positions) - 2)
        rod = DiscreteRod(positions, initial_twist_angles=twists)
        np.testing.assert_allclose(rod.strain_measures()["twist"], 0.0, atol=0.0)
        self.assertAlmostEqual(rod.elastic_energy()["total"], 0.0, places=12)

    def test_rigid_body_rotation_preserves_rest_energy(self):
        positions = helical_rod()
        rod = self.make_rod(positions)
        angle = 0.73
        rotation = np.array([
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ])
        rotated_positions = positions @ rotation.T + np.array([1.2, -0.4, 0.7])
        rotated_director = rotation @ rod.initial_director
        energy = rod.elastic_energy(
            rotated_positions, initial_director=rotated_director
        )
        self.assertAlmostEqual(energy["total"], 0.0, places=11)

    def test_antiparallel_tangents_are_rejected(self):
        positions = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        ])
        with self.assertRaises(ValueError):
            DiscreteRod(positions)

    def test_invalid_material_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            DiscreteRod(straight_rod(), axial_rigidity=0.0)
        with self.assertRaises(ValueError):
            DiscreteRod(straight_rod(), bending_rigidity=(1.0, -1.0))

    def test_material_frames_remain_orthonormal(self):
        rod = self.make_rod(helical_rod())
        points = helical_rod()
        twists = rod.rest_twist_angles + np.linspace(-0.1, 0.1, len(points) - 2)
        edges = np.diff(points, axis=0)
        tangents = edges / np.linalg.norm(edges, axis=1)[:, None]
        frames = rod._material_frames(tangents, twists, rod.initial_director)
        first, second = frames
        np.testing.assert_allclose(np.sum(first * tangents, axis=1), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.sum(second * tangents, axis=1), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.sum(first * second, axis=1), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(second, axis=1), 1.0, atol=1e-12)



    def test_stretch_energy_gradient_matches_finite_difference(self):
        positions = straight_rod()
        rod = self.make_rod(positions)
        deformed = positions + np.random.default_rng(53).normal(
            scale=0.015, size=positions.shape
        )
        analytic = rod.stretch_energy_gradient(deformed)
        numerical = np.empty_like(deformed)
        step = 1e-6
        for index in np.ndindex(deformed.shape):
            plus = deformed.copy()
            minus = deformed.copy()
            plus[index] += step
            minus[index] -= step
            numerical[index] = (
                rod.elastic_energy(plus)["stretch"]
                - rod.elastic_energy(minus)["stretch"]
            ) / (2.0 * step)
        np.testing.assert_allclose(analytic, numerical, rtol=2e-7, atol=2e-9)
        np.testing.assert_allclose(np.sum(analytic, axis=0), 0.0, atol=1e-12)

    def test_twist_energy_gradient_matches_finite_difference(self):
        positions = helical_rod()
        rest_twists = np.linspace(-0.15, 0.2, len(positions) - 2)
        rod = self.make_rod(positions)
        twists = rest_twists + np.random.default_rng(59).normal(
            scale=0.08, size=rest_twists.shape
        )
        rod = DiscreteRod(
            positions,
            initial_twist_angles=rest_twists,
            torsional_rigidity=rod.torsional_rigidity,
        )
        analytic = rod.twist_energy_gradient(twists)
        numerical = np.empty_like(twists)
        step = 1e-6
        for index in range(twists.size):
            plus = twists.copy()
            minus = twists.copy()
            plus[index] += step
            minus[index] -= step
            numerical[index] = (
                rod.elastic_energy(twist_angles=plus)["twist"]
                - rod.elastic_energy(twist_angles=minus)["twist"]
            ) / (2.0 * step)
        np.testing.assert_allclose(analytic, numerical, rtol=2e-7, atol=2e-9)

    def test_energy_gradients_are_zero_at_rest(self):
        rod = self.make_rod(helical_rod())
        np.testing.assert_allclose(
            rod.stretch_energy_gradient(), 0.0, atol=1e-13
        )
        np.testing.assert_allclose(
            rod.twist_energy_gradient(), 0.0, atol=1e-13
        )


    def test_bending_energy_twist_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(71)
        for positions in (straight_rod(), curved_rod(), helical_rod()):
            with self.subTest(vertex_count=len(positions)):
                base = self.make_rod(positions)
                rest_twists = rng.normal(scale=0.08, size=len(positions) - 2)
                rod = DiscreteRod(
                    positions,
                    initial_twist_angles=rest_twists,
                    axial_rigidity=base.axial_rigidity,
                    bending_rigidity=tuple(base.bending_rigidity),
                    torsional_rigidity=base.torsional_rigidity,
                )
                twists = rest_twists + rng.normal(
                    scale=0.12, size=rest_twists.shape
                )
                analytic = rod.bending_energy_twist_gradient(
                    twist_angles=twists
                )
                numerical = np.empty_like(twists)
                step = 1e-6
                for index in range(twists.size):
                    plus = twists.copy()
                    minus = twists.copy()
                    plus[index] += step
                    minus[index] -= step
                    numerical[index] = (
                        rod.elastic_energy(twist_angles=plus)["bend"]
                        - rod.elastic_energy(twist_angles=minus)["bend"]
                    ) / (2.0 * step)
                np.testing.assert_allclose(
                    analytic, numerical, rtol=3e-7, atol=3e-9
                )

    def test_total_elastic_twist_gradient_matches_finite_difference(self):
        positions = helical_rod()
        rest_twists = np.linspace(-0.15, 0.2, len(positions) - 2)
        rod = DiscreteRod(
            positions,
            initial_twist_angles=rest_twists,
            axial_rigidity=120.0,
            bending_rigidity=(0.8, 1.4),
            torsional_rigidity=0.6,
        )
        twists = rest_twists + np.random.default_rng(73).normal(
            scale=0.1, size=rest_twists.shape
        )
        analytic = rod.elastic_twist_gradient(twist_angles=twists)
        numerical = np.empty_like(twists)
        step = 1e-6
        for index in range(twists.size):
            plus = twists.copy()
            minus = twists.copy()
            plus[index] += step
            minus[index] -= step
            numerical[index] = (
                rod.elastic_energy(twist_angles=plus)["total"]
                - rod.elastic_energy(twist_angles=minus)["total"]
            ) / (2.0 * step)
        np.testing.assert_allclose(
            analytic, numerical, rtol=3e-7, atol=3e-9
        )

    def test_bending_energy_twist_gradient_is_zero_at_rest(self):
        for positions in (straight_rod(), curved_rod(), helical_rod()):
            twists = np.linspace(-0.1, 0.2, len(positions) - 2)
            rod = DiscreteRod(positions, initial_twist_angles=twists)
            np.testing.assert_allclose(
                rod.bending_energy_twist_gradient(), 0.0, atol=1e-12
            )


    def test_material_phase_energy_matches_increment_coordinates(self):
        rng = np.random.default_rng(137)
        for positions in (straight_rod(), curved_rod(), helical_rod()):
            base = self.make_rod(positions)
            twists = base.rest_twist_angles + rng.normal(
                scale=0.1, size=base.rest_twist_angles.shape
            )
            deformed = positions + rng.normal(scale=0.002, size=positions.shape)
            phases = DiscreteRod.twist_increments_to_material_phases(twists)
            increment_energy = base.elastic_energy(
                deformed, twist_angles=twists
            )
            phase_energy = base.elastic_energy_from_material_phases(
                deformed, material_phases=phases
            )
            for key in ("stretch", "bend", "twist", "total"):
                self.assertAlmostEqual(
                    increment_energy[key], phase_energy[key], places=11
                )

    def test_twist_increment_and_material_phase_coordinates_round_trip(self):
        twists = np.random.default_rng(139).normal(size=17)
        phases = DiscreteRod.twist_increments_to_material_phases(twists)
        recovered = DiscreteRod.material_phases_to_twist_increments(phases)
        np.testing.assert_allclose(recovered, twists, rtol=0.0, atol=1e-15)

    def test_material_phase_gradient_matches_finite_difference(self):
        positions = helical_rod()
        rest_twists = np.linspace(-0.1, 0.2, len(positions) - 2)
        rod = DiscreteRod(
            positions,
            initial_twist_angles=rest_twists,
            axial_rigidity=120.0,
            bending_rigidity=(0.7, 1.6),
            torsional_rigidity=0.8,
        )
        phases = rod.rest_material_phases + np.random.default_rng(149).normal(
            scale=0.12, size=rod.rest_material_phases.shape
        )
        analytic = rod.elastic_material_phase_gradient(
            material_phases=phases
        )
        numerical = np.empty_like(phases)
        step = 1e-6
        for index in range(phases.size):
            plus = phases.copy()
            minus = phases.copy()
            plus[index] += step
            minus[index] -= step
            numerical[index] = (
                rod.elastic_energy_from_material_phases(
                    material_phases=plus
                )["total"]
                - rod.elastic_energy_from_material_phases(
                    material_phases=minus
                )["total"]
            ) / (2.0 * step)
        np.testing.assert_allclose(
            analytic, numerical, rtol=3e-7, atol=3e-9
        )

    def test_material_phase_gradient_is_difference_transform_of_increment_gradient(self):
        positions = curved_rod()
        rod = self.make_rod(positions)
        twists = rod.rest_twist_angles + np.random.default_rng(151).normal(
            scale=0.1, size=rod.rest_twist_angles.shape
        )
        phases = DiscreteRod.twist_increments_to_material_phases(twists)
        increment_gradient = rod.elastic_twist_gradient(
            twist_angles=twists
        )
        phase_gradient = rod.elastic_material_phase_gradient(
            material_phases=phases
        )
        expected = increment_gradient.copy()
        if expected.size > 1:
            expected[:-1] -= increment_gradient[1:]
        np.testing.assert_allclose(
            phase_gradient, expected, rtol=2e-11, atol=2e-11
        )

    def test_material_phase_energy_hessian_is_tridiagonal_for_fixed_geometry(self):
        positions = helical_rod()
        rod = self.make_rod(positions)
        phases = rod.rest_material_phases + np.random.default_rng(157).normal(
            scale=0.08, size=rod.rest_material_phases.shape
        )
        size = phases.size
        hessian = np.empty((size, size))
        step = 2e-6
        for column in range(size):
            plus = phases.copy()
            minus = phases.copy()
            plus[column] += step
            minus[column] -= step
            hessian[:, column] = (
                rod.elastic_material_phase_gradient(material_phases=plus)
                - rod.elastic_material_phase_gradient(material_phases=minus)
            ) / (2.0 * step)
        for row in range(size):
            for column in range(size):
                if abs(row - column) > 1:
                    self.assertLess(abs(hessian[row, column]), 2e-7)

    def test_material_phase_hessian_bands_match_gradient_jacobian(self):
        rng = np.random.default_rng(163)
        for positions in (straight_rod(), curved_rod(), helical_rod()):
            with self.subTest(vertex_count=len(positions)):
                base = self.make_rod(positions)
                deformed = positions + rng.normal(
                    scale=0.001, size=positions.shape
                )
                phases = base.rest_material_phases + rng.normal(
                    scale=0.08, size=base.rest_material_phases.shape
                )
                diagonal, upper = base.elastic_material_phase_hessian_bands(
                    deformed, material_phases=phases
                )
                dense = np.diag(diagonal)
                if upper.size:
                    dense += np.diag(upper, 1) + np.diag(upper, -1)
                numerical = np.empty_like(dense)
                step = 2e-6
                for column in range(phases.size):
                    plus = phases.copy()
                    minus = phases.copy()
                    plus[column] += step
                    minus[column] -= step
                    numerical[:, column] = (
                        base.elastic_material_phase_gradient(
                            deformed, material_phases=plus
                        )
                        - base.elastic_material_phase_gradient(
                            deformed, material_phases=minus
                        )
                    ) / (2.0 * step)
                np.testing.assert_allclose(
                    dense, numerical, rtol=2e-6, atol=2e-8
                )
                np.testing.assert_allclose(dense, dense.T, atol=1e-12)
                for row in range(phases.size):
                    for column in range(phases.size):
                        if abs(row - column) > 1:
                            self.assertEqual(dense[row, column], 0.0)

    def test_rest_material_phase_hessian_is_positive_definite(self):
        for positions in (straight_rod(), curved_rod(), helical_rod()):
            rod = self.make_rod(positions)
            diagonal, upper = rod.elastic_material_phase_hessian_bands()
            dense = np.diag(diagonal)
            if upper.size:
                dense += np.diag(upper, 1) + np.diag(upper, -1)
            np.linalg.cholesky(dense)
if __name__ == "__main__":
    unittest.main()
