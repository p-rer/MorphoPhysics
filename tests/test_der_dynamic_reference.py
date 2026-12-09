import unittest

import numpy as np

from experiments.strand_dynamics.der_dynamic_reference import (
    _der_first_bending_mode,
    run_study,
)


class IndependentDerDynamicReferenceTests(unittest.TestCase):
    def test_der_bending_operator_is_symmetric_positive_definite(self):
        mode, mass, stiffness, frequency = _der_first_bending_mode(
            9, length=1.0, radius=0.02, density=1000.0, young_modulus=1.0e6
        )
        np.testing.assert_allclose(stiffness, stiffness.T, atol=1e-14, rtol=1e-14)
        self.assertGreater(float(np.linalg.eigvalsh(stiffness)[0]), 0.0)
        self.assertGreater(float(np.min(mass)), 0.0)
        self.assertGreater(frequency, 0.0)
        self.assertAlmostEqual(float(mode[-1]), 1.0, places=14)
        self.assertTrue(np.all(np.isfinite(mode)))

    def test_der_frequency_approaches_euler_bernoulli_limit_under_refinement(self):
        frequencies = [
            _der_first_bending_mode(
                nodes, length=1.0, radius=0.02, density=1000.0, young_modulus=1.0e6
            )[3]
            for nodes in (5, 9, 17, 33)
        ]
        self.assertLess(abs(frequencies[-1] - frequencies[-2]),
                        abs(frequencies[1] - frequencies[0]))

    def test_independent_der_and_cosserat_transients_complete(self):
        study = run_study(
            node_counts=(5, 9, 17),
            dts=(0.02, 0.01),
            final_time=0.04,
        )
        self.assertEqual(len(study["cases"]), 6)
        for case in study["cases"]:
            self.assertEqual(case["failure_count"], 0)
            self.assertEqual(case["steps_completed"], round(0.04 / case["dt_s"]))
            self.assertEqual(case["fixed_nodes"], [0])
            self.assertEqual(case["random_seed"], None)
            self.assertEqual(case["newton_max_iterations"], 30)
            self.assertEqual(case["newton_relative_tolerance"], 2e-9)
            self.assertEqual(case["newton_absolute_tolerance"], 1e-13)
            self.assertTrue(np.isfinite(case["modal_rms_difference_m"]))
            self.assertTrue(np.isfinite(case["tip_rms_difference_m"]))
            self.assertLess(case["cosserat_model"]["maximum_absolute_newton_residual"], 1e-10)
            self.assertTrue(np.isfinite(case["cosserat_model"]["maximum_relative_newton_residual"]))
            self.assertAlmostEqual(
                case["history"][0]["der_modal_amplitude_m"],
                case["history"][0]["cosserat_modal_amplitude_m"],
                places=12,
            )
            self.assertAlmostEqual(
                case["history"][-1]["time"],
                0.04,
                places=12,
            )


if __name__ == "__main__":
    unittest.main()
