import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import so3_left_jacobian
from experiments.strand_dynamics.cosserat_rod import so3_exp, so3_log


class CosseratSO3DiscreteMomentumTests(unittest.TestCase):
    def test_left_jacobian_matches_world_left_differential_of_exp(self):
        increments = (
            np.array((0.37, -0.21, 0.16)),
            np.array((-0.82, 0.24, 0.51)),
            np.array((0.015, -0.009, 0.006)),
        )
        directions = (
            np.array((-0.31, 0.42, 0.17)),
            np.array((0.23, 0.19, -0.47)),
            np.array((0.6, -0.2, 0.1)),
        )
        step = 2e-6
        for phi, direction in zip(increments, directions):
            endpoint = so3_exp(phi)
            plus = so3_exp(phi + step * direction)
            minus = so3_exp(phi - step * direction)
            plus_world = so3_log(plus @ endpoint.T)
            minus_world = so3_log(minus @ endpoint.T)
            numerical = (plus_world - minus_world) / (2.0 * step)
            analytic = so3_left_jacobian(phi) @ direction
            np.testing.assert_allclose(
                analytic, numerical, rtol=3e-9, atol=3e-10
            )

    def test_cotangent_pullback_preserves_virtual_work(self):
        rng = np.random.default_rng(20261208)
        for _ in range(32):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            phi = rng.uniform(0.0, 2.7) * axis
            torque_world = rng.normal(size=3)
            increment_direction = rng.normal(size=3)
            endpoint_direction = so3_left_jacobian(phi) @ increment_direction
            generalized_force = so3_left_jacobian(phi).T @ torque_world
            world_work = float(torque_world @ endpoint_direction)
            coordinate_work = float(generalized_force @ increment_direction)
            self.assertAlmostEqual(world_work, coordinate_work, delta=2e-14)

    def test_left_jacobian_is_identity_at_zero_and_finite_in_admissible_chart(self):
        np.testing.assert_array_equal(so3_left_jacobian(np.zeros(3)), np.eye(3))
        rng = np.random.default_rng(1729)
        for _ in range(64):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            phi = rng.uniform(0.0, np.pi - 1e-4) * axis
            jacobian = so3_left_jacobian(phi)
            self.assertTrue(np.all(np.isfinite(jacobian)))
            self.assertGreater(float(np.linalg.svd(jacobian, compute_uv=False)[-1]), 0.5)


if __name__ == "__main__":
    unittest.main()
