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


if __name__ == "__main__":
    unittest.main()
