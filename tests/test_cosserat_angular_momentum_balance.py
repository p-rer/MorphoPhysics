import unittest

import numpy as np

from experiments.strand_dynamics.run_cosserat_momentum_ablation import run_case


class CosseratAngularMomentumBalanceTests(unittest.TestCase):
    def test_backward_euler_orbital_update_explains_angular_momentum_increment(self):
        result = run_case(
            node_count=3,
            geometry="straight",
            dt=0.001,
            final_time=0.004,
            ablation="configuration_dependent_exact",
        )
        self.assertEqual(result["failure_count"], 0)
        predicted = np.asarray(
            result["predicted_angular_momentum_change_from_backward_euler_orbital_update"]
        )
        actual = np.asarray(result["actual_angular_momentum_change"])
        np.testing.assert_allclose(actual, predicted, rtol=2e-7, atol=2e-12)
        self.assertLess(result["maximum_step_angular_momentum_balance_error"], 2e-12)


if __name__ == "__main__":
    unittest.main()
