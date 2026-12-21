import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.strand_dynamics.export_cosserat_dynamics import (
    build_coupled_variable_density_system,
    build_interior_fixed_node_system,
    build_iteration_limit_failure_system,
    write_failure_reference,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod
from experiments.strand_dynamics.export_cosserat_gn_system import (
    build_cosserat_block_system,
    write_system,
)


class CosseratBlockSystemExportTests(unittest.TestCase):
    def test_exported_system_is_spd_and_block_tridiagonal(self):
        for node_count in (2, 5, 8):
            with self.subTest(node_count=node_count):
                system = build_cosserat_block_system(node_count, 1729)
                block_count = node_count - 1
                self.assertEqual(system["block_size"], 6)
                self.assertEqual(system["block_count"], block_count)
                diagonal = system["diagonal_blocks"]
                lower = system["lower_blocks"]
                rhs = system["rhs"]
                reference = system["reference_solution"]
                self.assertEqual(diagonal.shape, (block_count, 6, 6))
                self.assertEqual(lower.shape, (max(0, block_count - 1), 6, 6))
                self.assertEqual(rhs.shape, (6 * block_count,))
                self.assertEqual(reference.shape, (6 * block_count,))
                matrix = np.zeros((6 * block_count, 6 * block_count))
                for i in range(block_count):
                    matrix[6*i:6*(i+1), 6*i:6*(i+1)] = diagonal[i]
                    if i + 1 < block_count:
                        matrix[6*(i+1):6*(i+2), 6*i:6*(i+1)] = lower[i]
                        matrix[6*i:6*(i+1), 6*(i+1):6*(i+2)] = lower[i].T
                np.linalg.cholesky(matrix)
                residual = matrix @ reference - rhs
                relative = np.linalg.norm(residual) / max(np.linalg.norm(rhs), 1e-30)
                self.assertLess(relative, 2e-12)

    def test_export_is_deterministic_and_serializable(self):
        first = build_cosserat_block_system(6, 1730)
        second = build_cosserat_block_system(6, 1730)
        np.testing.assert_array_equal(first["diagonal_blocks"], second["diagonal_blocks"])
        np.testing.assert_array_equal(first["lower_blocks"], second["lower_blocks"])
        np.testing.assert_array_equal(first["rhs"], second["rhs"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "system.txt"
            write_system(path, first)
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], "MORPHO_COSSERAT_BLOCK_SYSTEM 1")
            self.assertEqual(lines[1], "6 5")
            self.assertEqual(len(lines), 2 + 5 + 4 + 2)


    def test_coupled_variable_density_export_covers_rest_geometry_families(self):
        cases = (
            {
                "node_count": 7,
                "seed": 1743,
                "winding": 1.2,
                "twist_rate": -0.55,
                "density_gradient": -0.45,
            },
            {
                "node_count": 7,
                "seed": 1744,
                "winding": 0.0,
                "twist_rate": 0.0,
                "density_gradient": 0.0,
            },
            {
                "node_count": 8,
                "seed": 1745,
                "winding": 0.25,
                "twist_rate": 1.1,
                "density_gradient": 0.45,
            },
        )
        for parameters in cases:
            with self.subTest(parameters=parameters):
                system = build_coupled_variable_density_system(
                    dt=1.0 / 300.0,
                    **parameters,
                )
                rod = DiscreteCosseratRod(
                    system["rest_positions"],
                    system["rest_rotations"],
                    shear_stiffness=system["shear_stiffness"],
                    curvature_stiffness=system["curvature_stiffness"],
                )
                node_count = parameters["node_count"]
                self.assertEqual(len(rod.rest_positions), node_count)
                self.assertTrue(np.all(rod.rest_lengths > 0.0))
                self.assertTrue(np.all(system["masses"] > 0.0))
                self.assertTrue(np.all(np.isfinite(system["body_rotational_inertia"])))
                np.testing.assert_allclose(
                    np.swapaxes(system["rest_rotations"], 1, 2)
                    @ system["rest_rotations"],
                    np.broadcast_to(np.eye(3), (node_count, 3, 3)),
                    rtol=1e-12,
                    atol=1e-12,
                )
                shear, curvature = rod.segment_strains()
                np.testing.assert_allclose(shear, 0.0, rtol=0.0, atol=1e-12)
                np.testing.assert_allclose(curvature, 0.0, rtol=0.0, atol=1e-10)
                self.assertLess(rod.elastic_energy()["total"], 1e-20)
                self.assertTrue(np.all(np.isfinite(system["reference_solution"])))


    def test_interior_fixed_node_splits_reduced_path_and_preserves_anchor(self):
        system = build_interior_fixed_node_system()
        fixed_node = int(system["node_count"]) // 2
        self.assertEqual(system["fixed_nodes"].tolist(), [0, fixed_node])
        self.assertFalse(np.array_equal(
            system["positions"][fixed_node], system["rest_positions"][fixed_node]
        ))
        np.testing.assert_array_equal(
            system["linear_velocities"][fixed_node], np.zeros(3)
        )
        np.testing.assert_array_equal(
            system["angular_velocities"][fixed_node], np.zeros(3)
        )
        lower = np.asarray(system["lower_blocks"])
        self.assertEqual(lower.shape, (len(system["diagonal_blocks"]) - 1, 6, 6))
        np.testing.assert_array_equal(lower[2], np.zeros((6, 6)))
        dense = np.zeros((6 * len(system["diagonal_blocks"]),) * 2)
        for index, block in enumerate(system["diagonal_blocks"]):
            current = slice(6 * index, 6 * (index + 1))
            dense[current, current] = block
            if index < len(lower):
                following = slice(6 * (index + 1), 6 * (index + 2))
                dense[following, current] = lower[index]
                dense[current, following] = lower[index].T
        np.linalg.cholesky(dense)
        residual = dense @ system["reference_solution"] - system["rhs"]
        relative = np.linalg.norm(residual) / max(np.linalg.norm(system["rhs"]), 1e-30)
        self.assertLess(relative, 2e-11)

    def test_iteration_limit_failure_fixture_rolls_back_without_newton_updates(self):
        system = build_iteration_limit_failure_system()
        self.assertEqual(system["max_iterations"], 0)
        self.assertGreater(
            float(np.linalg.norm(np.asarray(system["rhs"]))),
            float(system["absolute_tolerance"])
            + float(system["relative_tolerance"]) * float(system["residual_scale"]),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "iteration-limit.failure"
            write_failure_reference(
                path,
                system,
                expected_status="nonlinear_iteration_limit",
            )
            self.assertEqual(
                path.read_text(encoding="utf-8").splitlines(),
                ["MORPHO_COSSERAT_FAILURE 1", "nonlinear_iteration_limit"],
            )


if __name__ == "__main__":
    unittest.main()
