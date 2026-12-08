import unittest

import numpy as np

from experiments.strand_dynamics.kirchhoff_beam_reference import (
    cosserat_cantilever_first_frequency,
    euler_bernoulli_cantilever_frequency,
    run_kirchhoff_cantilever_refinement,
)


class KirchhoffBeamReferenceTests(unittest.TestCase):
    def test_cantilever_frequency_matches_independent_euler_bernoulli_limit(self):
        study = run_kirchhoff_cantilever_refinement(
            node_counts=(5, 9, 17, 33)
        )
        errors = np.abs(np.asarray(study["relative_errors"], dtype=np.float64))
        self.assertTrue(np.all(np.diff(errors) < 0.0), errors)
        self.assertLess(float(errors[-1]), float(errors[0]))
        for row in study["results"]:
            self.assertGreater(row["cosserat_frequency"], 0.0)
            self.assertGreater(row["minimum_scaled_stiffness_eigenvalue"], 0.0)
            self.assertAlmostEqual(
                row["relative_frequency_error"],
                row["cosserat_frequency"] / row["euler_bernoulli_frequency"] - 1.0,
                places=12,
            )

    def test_section_radius_changes_the_discrete_bending_spectrum(self):
        slender = cosserat_cantilever_first_frequency(
            node_count=17,
            length=1.0,
            radius=0.02,
            density=1000.0,
            young_modulus=1e6,
            poisson_ratio=0.3,
        )
        less_slender = cosserat_cantilever_first_frequency(
            node_count=17,
            length=1.0,
            radius=0.08,
            density=1000.0,
            young_modulus=1e6,
            poisson_ratio=0.3,
        )
        self.assertNotAlmostEqual(
            slender.cosserat_frequency,
            less_slender.cosserat_frequency,
            delta=1e-8,
        )

    def test_euler_bernoulli_reference_has_expected_scaling(self):
        base = euler_bernoulli_cantilever_frequency(
            young_modulus=2e6,
            second_moment=3e-7,
            density=1200.0,
            area=4e-3,
            length=0.8,
        )
        doubled_modulus = euler_bernoulli_cantilever_frequency(
            young_modulus=8e6,
            second_moment=3e-7,
            density=1200.0,
            area=4e-3,
            length=0.8,
        )
        doubled_length = euler_bernoulli_cantilever_frequency(
            young_modulus=2e6,
            second_moment=3e-7,
            density=1200.0,
            area=4e-3,
            length=1.6,
        )
        self.assertAlmostEqual(doubled_modulus / base, 2.0, places=12)
        self.assertAlmostEqual(doubled_length / base, 0.25, places=12)

    def test_invalid_beam_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            euler_bernoulli_cantilever_frequency(
                young_modulus=-1.0,
                second_moment=1.0,
                density=1.0,
                area=1.0,
                length=1.0,
            )
        with self.assertRaises(ValueError):
            cosserat_cantilever_first_frequency(
                node_count=2,
                length=1.0,
                radius=0.02,
                density=1000.0,
                young_modulus=1e6,
                poisson_ratio=0.3,
            )


if __name__ == "__main__":
    unittest.main()
