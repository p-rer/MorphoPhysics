import unittest

import numpy as np

from experiments.strand_dynamics.kirchhoff_dynamic_reference import (
    _build_cantilever,
    _mode_shape,
    _mode_slope,
    euler_bernoulli_first_frequency,
    run_study,
)


class KirchhoffDynamicReferenceTests(unittest.TestCase):
    def test_cantilever_mode_satisfies_clamped_free_boundary_conditions(self):
        coordinate = np.linspace(0.0, 1.0, 101)
        shape = _mode_shape(coordinate)
        slope = _mode_slope(coordinate, 1.0)
        self.assertAlmostEqual(float(shape[0]), 0.0, places=14)
        self.assertAlmostEqual(float(slope[0]), 0.0, places=14)
        self.assertAlmostEqual(float(shape[-1]), 1.0, places=14)
        self.assertAlmostEqual(float(slope[-1]), 1.3765054846725362, places=12)

    def test_initial_directors_are_consistent_with_left_endpoint_shear_quadrature(self):
        rod, _, state, _, _, _ = _build_cantilever(
            5,
            length=1.0,
            radius=0.02,
            density=1000.0,
            young_modulus=1.0e6,
            poisson_ratio=0.3,
            amplitude=1.0e-3,
            shear_correction=1.0,
        )
        shear, _ = rod.segment_strains(state.positions, state.rotations)
        np.testing.assert_allclose(shear[:, :2], 0.0, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(state.rotations[0], np.eye(3), rtol=0.0, atol=1e-15)

    def test_first_frequency_scaling(self):
        base = euler_bernoulli_first_frequency(
            young_modulus=2e6, second_moment=3e-7, density=1200.0,
            area=4e-3, length=0.8,
        )
        doubled_modulus = euler_bernoulli_first_frequency(
            young_modulus=8e6, second_moment=3e-7, density=1200.0,
            area=4e-3, length=0.8,
        )
        doubled_length = euler_bernoulli_first_frequency(
            young_modulus=2e6, second_moment=3e-7, density=1200.0,
            area=4e-3, length=1.6,
        )
        self.assertAlmostEqual(doubled_modulus / base, 2.0, places=12)
        self.assertAlmostEqual(doubled_length / base, 0.25, places=12)

    def test_small_clamped_transient_runs_with_three_resolutions_and_two_steps(self):
        study = run_study(
            node_counts=(3, 4, 5),
            dts=(0.02, 0.01),
            final_time=0.04,
        )
        self.assertEqual(len(study["cases"]), 6)
        self.assertEqual(len(study["spatial_refinement_errors"]), 4)
        self.assertEqual(len(study["temporal_refinement_errors"]), 3)
        for case in study["cases"]:
            self.assertEqual(case["failure_count"], 0)
            self.assertEqual(case["steps_completed"], case["steps_requested"])
            self.assertEqual(case["fixed_nodes"], [0])
            self.assertLess(case["maximum_absolute_residual"], 1e-10)
            self.assertTrue(np.isfinite(case["modal_rms_error_m"]))
            self.assertTrue(np.isfinite(case["relative_mechanical_energy_change"]))
            self.assertAlmostEqual(
                case["history"][0]["modal_amplitude"],
                case["history"][0]["analytic_modal_amplitude"],
                places=14,
            )
            self.assertAlmostEqual(
                case["history"][0]["tip_displacement"],
                case["history"][0]["analytic_tip_displacement"],
                places=14,
            )
            self.assertTrue(np.isfinite(case["initial_shape_residual_rms_m"]))
            self.assertEqual(case["history"][-1]["time"], 0.04)
        for row in study["spatial_refinement_errors"] + study["temporal_refinement_errors"]:
            self.assertTrue(np.isfinite(row["modal_rms_difference_m"]))
            self.assertGreaterEqual(row["modal_rms_difference_m"], 0.0)


if __name__ == "__main__":
    unittest.main()
