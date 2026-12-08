import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_rod import so3_exp
from experiments.strand_dynamics.cosserat_rod_momentum import (
    _spatial_inertia_directional_derivative,
)


class CosseratGyroscopicIdentityTests(unittest.TestCase):
    def test_spatial_inertia_derivative_matches_finite_difference(self):
        rotation = so3_exp(np.array((0.31, -0.22, 0.17)))
        body_inertia = np.diag((0.7, 1.1, 1.8))
        inertia = rotation @ body_inertia @ rotation.T
        direction = np.array((0.4, -0.6, 0.3))
        epsilon = 1e-6

        plus = so3_exp(epsilon * direction)
        minus = so3_exp(-epsilon * direction)
        finite_difference = (
            plus @ inertia @ plus.T - minus @ inertia @ minus.T
        ) / (2.0 * epsilon)
        analytic = _spatial_inertia_directional_derivative(inertia, direction)

        np.testing.assert_allclose(
            analytic, finite_difference, rtol=2e-10, atol=2e-10
        )

    def test_inertia_transport_generates_euler_gyroscopic_term(self):
        rotation = so3_exp(np.array((-0.18, 0.27, 0.39)))
        body_inertia = np.diag((0.5, 1.3, 2.0))
        inertia = rotation @ body_inertia @ rotation.T
        angular_velocity = np.array((0.8, -0.35, 0.52))

        inertia_rate_times_velocity = (
            _spatial_inertia_directional_derivative(inertia, angular_velocity)
            @ angular_velocity
        )
        gyroscopic_term = np.cross(angular_velocity, inertia @ angular_velocity)

        np.testing.assert_allclose(
            inertia_rate_times_velocity, gyroscopic_term, rtol=2e-14, atol=2e-14
        )


if __name__ == "__main__":
    unittest.main()
