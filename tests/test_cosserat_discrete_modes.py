import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_discrete_modes import first_bending_mode
from experiments.strand_dynamics.cosserat_dynamics import RodDynamicState
from experiments.strand_dynamics.kirchhoff_dynamic_reference import _build_cantilever


class CosseratDiscreteModeTests(unittest.TestCase):
    def test_first_bending_mode_solves_fixed_root_generalized_eigenproblem(self):
        for node_count in (5, 9, 17):
            with self.subTest(node_count=node_count):
                rod, mass, _, _, _, _ = _build_cantilever(
                    node_count,
                    length=1.0,
                    radius=0.02,
                    density=1000.0,
                    young_modulus=1.0e6,
                    poisson_ratio=0.3,
                    amplitude=1.0e-3,
                    shear_correction=1.0,
                )
                rest_state = RodDynamicState(
                    rod.rest_positions.copy(),
                    rod.rest_rotations.copy(),
                    np.zeros_like(rod.rest_positions),
                    np.zeros_like(rod.rest_positions),
                    0.0,
                )
                mode = first_bending_mode(rod, mass, rest_state, fixed_nodes=(0,))
                self.assertTrue(np.isfinite(mode.angular_frequency))
                self.assertGreater(mode.angular_frequency, 0.0)
                self.assertEqual(mode.eigenvalue_cluster_size, 2)
                self.assertLess(mode.relative_eigen_residual, 5e-8)
                self.assertAlmostEqual(mode.generalized_mode[-1, 0], 1.0, places=12)
                np.testing.assert_array_equal(mode.generalized_mode[0], np.zeros(6))
                self.assertGreater(mode.mass_norm, 0.0)
                self.assertTrue(np.all(np.isfinite(mode.generalized_mode)))


if __name__ == "__main__":
    unittest.main()
