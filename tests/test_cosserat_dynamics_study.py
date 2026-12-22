import unittest

import numpy as np

from experiments.strand_dynamics.run_cosserat_dynamics import run_study


class CosseratDynamicsStudyTests(unittest.TestCase):
    def test_study_reports_spatial_and_temporal_refinement_errors(self):
        result = run_study(
            node_counts=[3, 4],
            dts=[0.005, 0.01],
            final_time=0.01,
        )
        self.assertEqual(result["model"], "rooted_local_nodal_cosserat_rod")
        self.assertEqual(len(result["runs"]), 4)
        self.assertEqual(len(result["independent_strand_batch_runs"]), 2)
        self.assertEqual(
            [entry["strand_count"] for entry in result["independent_strand_batch_runs"]],
            [1, 4],
        )
        self.assertEqual(len(result["spatial_refinement_errors"]), 1)
        self.assertEqual(len(result["time_refinement_errors"]), 2)
        self.assertTrue(result["reference_run_completed"])
        self.assertTrue(result["reference_is_finest_successful_run_not_exact_solution"])
        self.assertEqual(result["reference_nodes"], 4)
        for entry in result["independent_strand_batch_runs"]:
            self.assertEqual(entry["failure_count"], 0)
            self.assertEqual(entry["execution"], "sequential_independent_reference")
            self.assertFalse(entry["inter_strand_contact"])
            self.assertTrue(np.isfinite(entry["strand_steps_per_second"]))
            self.assertGreater(entry["strand_steps_per_second"], 0.0)
        for section in (
            result["spatial_refinement_errors"],
            result["time_refinement_errors"],
            [result["combined_refinement_error"]],
        ):
            for row in section:
                for key, value in row.items():
                    if key.endswith("_error"):
                        self.assertTrue(np.isfinite(value), (key, value))
                        self.assertGreaterEqual(value, 0.0)


if __name__ == "__main__":
    unittest.main()
