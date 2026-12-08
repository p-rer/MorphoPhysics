import unittest

import numpy as np

from experiments.solver_baselines.analyze_lattice_spectrum import preconditioned_spectrum
from experiments.solver_baselines.lattice_2d import TriangularSpringLattice


class LatticeSpectrumTests(unittest.TestCase):
    def make_lattice(self) -> TriangularSpringLattice:
        count = 9
        positions = np.zeros((count, 2), dtype=np.float64)
        velocities = np.zeros_like(positions)
        return TriangularSpringLattice(
            3,
            3,
            np.geomspace(1.0, 5.0, count),
            np.geomspace(100.0, 1000.0, 16),
            positions,
            velocities,
            directional_stiffness=(1.0, 10.0, 100.0),
        )

    def test_all_preconditioned_spectra_are_positive_and_symmetric(self) -> None:
        lattice = self.make_lattice()
        matrix = lattice.dense_system_matrix(1.0 / 60.0)
        for preconditioner in ("none", "jacobi", "block_jacobi"):
            with self.subTest(preconditioner=preconditioner):
                result = preconditioned_spectrum(matrix, lattice.node_count, preconditioner)
                self.assertGreater(result["minimum_eigenvalue"], 0.0)
                self.assertGreaterEqual(result["condition_number"], 1.0)
                self.assertLess(result["relative_symmetry_error"], 1e-12)

    def test_invalid_preconditioner_is_rejected(self) -> None:
        lattice = self.make_lattice()
        with self.assertRaises(ValueError):
            preconditioned_spectrum(
                lattice.dense_system_matrix(1.0 / 60.0),
                lattice.node_count,
                "invalid",
            )


if __name__ == "__main__":
    unittest.main()
