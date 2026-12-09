import unittest

import numpy as np

from experiments.strand_dynamics.run_cosserat_discrete_mode_transient import run_case


class CosseratDiscreteModeTransientTests(unittest.TestCase):
    def test_small_transient_uses_discrete_mode_frequency_and_completes(self):
        result = run_case(node_count=5, dt=0.01, final_time=0.02)
        self.assertEqual(result["failure_count"], 0)
        self.assertEqual(result["steps_completed"], 2)
        self.assertEqual(result["fixed_nodes"], [0])
        self.assertEqual(result["initialization"], "exact_discrete_linearized_first_bending_mode")
        self.assertEqual(result["eigenvalue_cluster_size"], 2)
        self.assertLess(result["generalized_eigen_residual"], 5e-8)
        self.assertTrue(np.isfinite(result["discrete_angular_frequency_rad_per_s"]))
        self.assertTrue(np.isfinite(result["relative_mechanical_energy_change"]))
        self.assertTrue(np.isfinite(result["modal_rms_error_to_discrete_linear_reference_m"]))
        self.assertAlmostEqual(result["history"][0]["modal_amplitude_m"],
                               result["initial_modal_amplitude_m"], places=14)
        self.assertAlmostEqual(result["history"][-1]["time"], 0.02, places=14)


if __name__ == "__main__":
    unittest.main()
