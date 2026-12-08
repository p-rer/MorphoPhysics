import unittest

import numpy as np

from experiments.strand_dynamics.run_cosserat_momentum_ablation import run_study


class CosseratMomentumAblationTests(unittest.TestCase):
    def test_ablation_study_reports_three_resolutions_and_two_time_steps(self):
        study = run_study(
            node_counts=(3, 4, 5),
            geometries=("curved",),
            dts=(0.0005, 0.00025),
            final_time=0.0005,
        )
        self.assertEqual(study["parameters"]["node_counts"], [3, 4, 5])
        self.assertEqual(study["parameters"]["dts"], [0.0005, 0.00025])
        self.assertEqual(len(study["cases"]), 24)
        self.assertEqual(len(study["comparisons_to_configuration_dependent_exact"]), 18)
        for case in study["cases"]:
            excitation = case["initial_velocity_excitation"]
            self.assertEqual(excitation["shape"], "sin(pi * material_coordinate)")
            self.assertAlmostEqual(
                excitation["transverse_linear_velocity_amplitude_m_per_s"], 0.04
            )
            self.assertAlmostEqual(
                excitation["angular_velocity_amplitude_rad_per_s"], 0.6
            )
            self.assertEqual(case["failure_count"], 0, case)
            self.assertEqual(case["steps_completed"], case["steps_requested"])
            for key in (
                "relative_mechanical_energy_change",
                "relative_linear_momentum_drift",
                "relative_angular_momentum_drift",
                "maximum_absolute_residual",
                "maximum_relative_residual",
            ):
                self.assertTrue(np.isfinite(case[key]), (case["ablation"], key))
        by_key = {
            (row["nodes"], row["dt"], row["ablation"]): row
            for row in study["cases"]
        }
        for node in (3, 4, 5):
            for dt in (0.0005, 0.00025):
                exact = by_key[(node, dt, "configuration_dependent_exact")]
                gauss_newton = by_key[(node, dt, "configuration_dependent_gauss_newton")]
                self.assertLess(
                    np.linalg.norm(
                        np.asarray(exact["final_state"]["positions"])
                        - np.asarray(gauss_newton["final_state"]["positions"])
                    ),
                    2e-7,
                )


if __name__ == "__main__":
    unittest.main()
