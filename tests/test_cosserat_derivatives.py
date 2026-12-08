import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_derivatives import (
    finite_difference_gradient,
    finite_difference_hessian,
    perturbed_configuration,
    tangent_energy,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp


class CosseratDerivativeOracleTests(unittest.TestCase):
    def setUp(self):
        parameter = np.linspace(0.0, 0.8, 4)
        self.positions = np.column_stack((
            0.25 * np.cos(parameter),
            0.25 * np.sin(parameter),
            0.1 * parameter,
        ))
        self.rotations = np.stack([
            so3_exp(np.array((0.04 * i, -0.025 * i, 0.03 * i)))
            for i in range(len(parameter))
        ])
        self.rod = DiscreteCosseratRod(self.positions, self.rotations)
        self.state_positions = self.positions.copy()
        self.state_positions[1] += np.array((0.012, -0.008, 0.006))
        self.state_rotations = self.rotations.copy()
        self.state_rotations[2] = (
            so3_exp(np.array((0.025, -0.018, 0.012))) @ self.state_rotations[2]
        )

    def test_perturbation_preserves_rotation_manifold(self):
        increment = np.zeros((len(self.positions), 6))
        increment[:, 3:] = np.array((0.01, -0.02, 0.015))
        points, frames = perturbed_configuration(
            self.rod, self.state_positions, self.state_rotations, increment
        )
        self.assertTrue(np.all(np.isfinite(points)))
        np.testing.assert_allclose(
            np.swapaxes(frames, 1, 2) @ frames,
            np.broadcast_to(np.eye(3), frames.shape),
            atol=2e-12,
        )
        np.testing.assert_allclose(np.linalg.det(frames), 1.0, atol=2e-12)

    def test_gradient_matches_directional_energy_difference(self):
        gradient = finite_difference_gradient(
            self.rod, self.state_positions, self.state_rotations, step=2e-6
        )
        direction = np.arange(1, gradient.size + 1, dtype=np.float64).reshape(gradient.shape)
        direction /= np.linalg.norm(direction)
        step = 1e-5
        plus = tangent_energy(
            self.rod, self.state_positions, self.state_rotations, step * direction
        )
        minus = tangent_energy(
            self.rod, self.state_positions, self.state_rotations, -step * direction
        )
        directional_difference = (plus - minus) / (2.0 * step)
        np.testing.assert_allclose(
            directional_difference,
            float(np.sum(gradient * direction)),
            rtol=2e-5,
            atol=2e-7,
        )

    def test_hessian_is_symmetric_and_node_block_tridiagonal(self):
        hessian = finite_difference_hessian(
            self.rod, self.state_positions, self.state_rotations, step=4e-4
        )
        np.testing.assert_allclose(hessian, hessian.T, atol=2e-8, rtol=2e-8)
        node_count = len(self.positions)
        for i in range(node_count):
            for j in range(node_count):
                if abs(i - j) > 1:
                    block = hessian[6 * i:6 * (i + 1), 6 * j:6 * (j + 1)]
                    self.assertLess(float(np.max(np.abs(block))), 2e-7)

    def test_invalid_increment_and_step_are_rejected(self):
        with self.assertRaises(ValueError):
            perturbed_configuration(
                self.rod, self.state_positions, self.state_rotations,
                np.zeros((len(self.positions), 5)),
            )
        with self.assertRaises(ValueError):
            finite_difference_gradient(
                self.rod, self.state_positions, self.state_rotations, step=0.0
            )
        with self.assertRaises(ValueError):
            finite_difference_hessian(
                self.rod, self.state_positions, self.state_rotations, step=np.nan
            )


if __name__ == "__main__":
    unittest.main()
