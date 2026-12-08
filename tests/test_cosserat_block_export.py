import tempfile
import unittest
from pathlib import Path

import numpy as np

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


if __name__ == "__main__":
    unittest.main()
