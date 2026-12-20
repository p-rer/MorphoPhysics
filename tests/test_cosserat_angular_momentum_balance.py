import unittest

import numpy as np

from experiments.strand_dynamics.run_cosserat_momentum_ablation import run_case


class CosseratAngularMomentumBalanceTests(unittest.TestCase):
    def test_backward_euler_orbital_update_explains_angular_momentum_increment(self):
        cases = (
            (3, "straight", 0.001, 0.004),
            (3, "curved", 0.0005, 0.001),
            (3, "twisted", 0.0005, 0.001),
            (4, "curved", 0.0005, 0.001),
            (4, "twisted", 0.0005, 0.001),
            (5, "curved", 0.0005, 0.001),
            (5, "twisted", 0.0005, 0.001),
        )
        for node_count, geometry, dt, final_time in cases:
            with self.subTest(
                node_count=node_count,
                geometry=geometry,
                dt=dt,
                final_time=final_time,
            ):
                result = run_case(
                    node_count=node_count,
                    geometry=geometry,
                    dt=dt,
                    final_time=final_time,
                    ablation="configuration_dependent_exact",
                )
                self.assertEqual(result["failure_count"], 0)
                self.assertEqual(result["steps_completed"], result["steps_requested"])
                predicted = np.asarray(
                    result[
                        "predicted_angular_momentum_change_from_backward_euler_orbital_update"
                    ]
                )
                actual = np.asarray(result["actual_angular_momentum_change"])
                np.testing.assert_allclose(actual, predicted, rtol=2e-7, atol=2e-12)
                self.assertLess(
                    result["maximum_step_angular_momentum_balance_error"], 2e-12
                )


if __name__ == "__main__":
    unittest.main()
