import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_rod import (
    DiscreteCosseratRod,
    so3_exp,
    so3_log,
)


def curved_positions(count=9):
    parameter = np.linspace(0.0, 1.1, count)
    return np.column_stack((
        0.3 * np.cos(parameter),
        0.3 * np.sin(parameter),
        0.12 * parameter,
    ))


class DiscreteCosseratRodTests(unittest.TestCase):
    def test_so3_exp_log_round_trip(self):
        for vector in (
            np.array((0.0, 0.0, 0.0)),
            np.array((0.1, -0.2, 0.3)),
            np.array((-0.4, 0.15, 0.08)),
        ):
            np.testing.assert_allclose(so3_log(so3_exp(vector)), vector, atol=2e-12)

    def test_so3_exp_matches_rodrigues_coefficients(self):
        for vector in (
            np.array((0.2, -0.4, 0.1)),
            np.array((-1.1, 0.3, 0.7)),
            np.array((2.4, -0.2, 0.1)),
        ):
            angle = float(np.linalg.norm(vector))
            x, y, z = vector
            cross = np.array((
                (0.0, -z, y),
                (z, 0.0, -x),
                (-y, x, 0.0),
            ))
            expected = (
                np.eye(3)
                + (np.sin(angle) / angle) * cross
                + ((1.0 - np.cos(angle)) / angle**2) * (cross @ cross)
            )
            np.testing.assert_allclose(so3_exp(vector), expected, rtol=2e-14, atol=2e-14)

        vector = np.array((1e-9, -2e-9, 3e-9))
        angle_squared = float(np.dot(vector, vector))
        x, y, z = vector
        cross = np.array((
            (0.0, -z, y),
            (z, 0.0, -x),
            (-y, x, 0.0),
        ))
        first = 1.0 - angle_squared / 6.0 + angle_squared**2 / 120.0
        second = 0.5 - angle_squared / 24.0 + angle_squared**2 / 720.0
        expected = np.eye(3) + first * cross + second * (cross @ cross)
        np.testing.assert_allclose(so3_exp(vector), expected, rtol=0.0, atol=2e-16)

    def test_straight_curved_and_twisted_rest_states_have_zero_energy(self):
        positions = curved_positions()
        for phase in (0.0, 0.15, -0.22):
            rotations = np.stack([
                so3_exp(np.array((0.0, 0.0, phase * index)))
                for index in range(len(positions))
            ])
            rod = DiscreteCosseratRod(positions, rotations)
            energy = rod.elastic_energy()
            self.assertAlmostEqual(energy["shear_stretch"], 0.0, places=12)
            self.assertAlmostEqual(energy["bend_twist"], 0.0, places=12)
            self.assertAlmostEqual(energy["total"], 0.0, places=12)

    def test_objectivity_under_common_rigid_transform(self):
        positions = curved_positions()
        rotations = np.stack([
            so3_exp(np.array((0.03 * i, -0.02 * i, 0.01 * i)))
            for i in range(len(positions))
        ])
        rod = DiscreteCosseratRod(positions, rotations)
        world_rotation = so3_exp(np.array((0.37, -0.21, 0.16)))
        translation = np.array((1.2, -0.7, 0.4))
        moved_positions = positions @ world_rotation.T + translation
        moved_rotations = np.einsum("ij,njk->nik", world_rotation, rotations)
        moved_energy = rod.elastic_energy(moved_positions, moved_rotations)
        rest_energy = rod.elastic_energy()
        for key in ("shear_stretch", "bend_twist", "total"):
            self.assertAlmostEqual(moved_energy[key], rest_energy[key], places=11)

    def test_segment_energy_has_two_node_support(self):
        positions = curved_positions()
        rotations = np.broadcast_to(np.eye(3), (len(positions), 3, 3)).copy()
        rod = DiscreteCosseratRod(positions, rotations)
        moved_positions = positions.copy()
        moved_positions[4] += np.array((0.02, -0.01, 0.015))
        changed = rod.segment_energies(moved_positions)["total"]
        baseline = rod.segment_energies()["total"]
        changed_indices = np.flatnonzero(np.abs(changed - baseline) > 1e-13)
        np.testing.assert_array_equal(changed_indices, np.array((3, 4)))

    def test_invalid_rotation_and_stiffness_are_rejected(self):
        positions = curved_positions()
        invalid = np.broadcast_to(np.eye(3), (len(positions), 3, 3)).copy()
        invalid[2, 0, 0] = 2.0
        with self.assertRaises(ValueError):
            DiscreteCosseratRod(positions, invalid)
        with self.assertRaises(ValueError):
            DiscreteCosseratRod(positions, shear_stiffness=np.diag((1.0, 1.0, 0.0)))
        with self.assertRaises(ValueError):
            DiscreteCosseratRod(positions, curvature_stiffness=np.array([
                [1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]
            ]))

    def test_nonfinite_and_degenerate_geometry_are_rejected(self):
        positions = curved_positions()
        rod = DiscreteCosseratRod(positions)
        invalid = positions.copy()
        invalid[2, 0] = np.nan
        with self.assertRaises(ValueError):
            rod.elastic_energy(invalid)
        degenerate = positions.copy()
        degenerate[2] = degenerate[1]
        with self.assertRaises(ValueError):
            rod.elastic_energy(degenerate)


if __name__ == "__main__":
    unittest.main()
