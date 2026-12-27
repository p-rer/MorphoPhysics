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


class CosseratModeResolvedEnergyTests(unittest.TestCase):
    def setUp(self):
        self.positions = np.column_stack((
            np.zeros(5), np.zeros(5), np.linspace(0.0, 1.0, 5)
        ))
        self.rotations = np.broadcast_to(
            np.eye(3), (len(self.positions), 3, 3)
        ).copy()
        self.shear_stiffness = np.diag((2.0, 3.0, 5.0))
        self.curvature_stiffness = np.diag((7.0, 11.0, 13.0))
        self.rod = DiscreteCosseratRod(
            self.positions, self.rotations,
            shear_stiffness=self.shear_stiffness,
            curvature_stiffness=self.curvature_stiffness,
        )

    def test_rest_state_has_zero_energy_in_every_mode(self):
        energy = self.rod.elastic_energy()
        for mode in ("axial", "transverse_shear", "bending", "twist",
                     "constitutive_coupling", "total"):
            self.assertAlmostEqual(energy[mode], 0.0, places=14)

    def test_axial_extension_isolated(self):
        positions = self.positions.copy()
        positions[:, 2] *= 1.2
        energy = self.rod.elastic_energy(positions, self.rotations)
        self.assertGreater(energy["axial"], 0.0)
        for mode in ("transverse_shear", "bending", "twist"):
            self.assertAlmostEqual(energy[mode], 0.0, places=13)
        self.assertAlmostEqual(energy["total"], energy["axial"], places=13)

    def test_transverse_shear_isolated(self):
        positions = self.positions.copy()
        positions[:, 0] += 0.1 * self.positions[:, 2]
        energy = self.rod.elastic_energy(positions, self.rotations)
        self.assertGreater(energy["transverse_shear"], 0.0)
        for mode in ("axial", "bending", "twist"):
            self.assertAlmostEqual(energy[mode], 0.0, places=13)
        self.assertAlmostEqual(energy["total"], energy["transverse_shear"], places=13)

    def test_twist_isolated(self):
        rotations = np.stack([
            so3_exp(np.array((0.0, 0.0, 0.2 * z)))
            for z in self.positions[:, 2]
        ])
        energy = self.rod.elastic_energy(self.positions, rotations)
        self.assertGreater(energy["twist"], 0.0)
        for mode in ("axial", "transverse_shear", "bending"):
            self.assertAlmostEqual(energy[mode], 0.0, places=12)
        self.assertAlmostEqual(energy["total"], energy["twist"], places=12)

    def test_bending_isolated(self):
        rotations = np.stack([
            so3_exp(np.array((0.15 * z, 0.0, 0.0)))
            for z in self.positions[:, 2]
        ])
        positions = np.zeros_like(self.positions)
        rest_edge_length = self.rod.rest_lengths[0]
        for edge in range(len(positions) - 1):
            positions[edge + 1] = (
                positions[edge] + rest_edge_length * rotations[edge][:, 2]
            )
        energy = self.rod.elastic_energy(positions, rotations)
        self.assertGreater(energy["bending"], 0.0)
        for mode in ("axial", "transverse_shear", "twist"):
            self.assertAlmostEqual(energy[mode], 0.0, places=12)
        self.assertAlmostEqual(energy["total"], energy["bending"], places=12)

    def test_off_diagonal_constitutive_coupling_is_reported_and_energy_is_conserved(self):
        shear = np.array(((2.0, 0.2, 0.1), (0.2, 3.0, 0.15), (0.1, 0.15, 5.0)))
        curvature = np.array(((7.0, 0.3, 0.2), (0.3, 11.0, 0.4), (0.2, 0.4, 13.0)))
        rod = DiscreteCosseratRod(
            self.positions, self.rotations,
            shear_stiffness=shear, curvature_stiffness=curvature,
        )
        positions = self.positions.copy()
        positions[:, 0] += 0.03 * self.positions[:, 2]
        positions[:, 2] *= 1.04
        rotations = np.stack([
            so3_exp(np.array((0.04 * z, -0.02 * z, 0.03 * z)))
            for z in self.positions[:, 2]
        ])
        energy = rod.elastic_energy(positions, rotations)
        components = sum(energy[key] for key in (
            "axial", "transverse_shear", "bending", "twist",
            "constitutive_coupling",
        ))
        self.assertAlmostEqual(components, energy["total"], places=13)


if __name__ == "__main__":
    unittest.main()
