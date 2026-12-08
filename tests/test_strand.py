import unittest

import numpy as np

from experiments.strand_dynamics import XPBDStrand


def make_strand(bend_compliance: float = 1e-3) -> XPBDStrand:
    positions = np.zeros((16, 3), dtype=np.float64)
    positions[:, 1] = -np.linspace(0.0, 1.0, len(positions))
    inverse_masses = np.ones(len(positions), dtype=np.float64)
    inverse_masses[0] = 0.0
    initial_velocities = np.zeros_like(positions)
    initial_velocities[:, 0] = np.linspace(0.0, 0.6, len(positions))
    return XPBDStrand(
        positions,
        inverse_masses,
        initial_velocities=initial_velocities,
        initial_dt=1.0 / 240.0,
        stretch_compliance=1e-8,
        bend_compliance=bend_compliance,
        damping=0.2,
    )


class XPBDStrandTests(unittest.TestCase):
    def test_fixed_endpoint_remains_unchanged(self) -> None:
        strand = make_strand()
        anchor = strand.positions[0].copy()
        for _ in range(90):
            strand.step(1.0 / 60.0)
        np.testing.assert_array_equal(strand.positions[0], anchor)

    def test_simulation_is_deterministic(self) -> None:
        first = make_strand()
        second = make_strand()
        for _ in range(30):
            first.step(1.0 / 60.0)
            second.step(1.0 / 60.0)
        np.testing.assert_array_equal(first.positions, second.positions)

    def test_positions_remain_finite_and_constraints_stay_bounded(self) -> None:
        strand = make_strand()
        for _ in range(90):
            strand.step(1.0 / 60.0)
        self.assertTrue(np.all(np.isfinite(strand.positions)))
        errors = strand.constraint_errors()
        self.assertLess(errors["max_stretch_error"], 0.02)
        self.assertLess(errors["max_bend_error"], 0.05)

    def test_initial_lateral_velocity_excites_the_strand(self) -> None:
        strand = make_strand()
        for _ in range(30):
            strand.step(1.0 / 60.0)
        self.assertGreater(abs(float(strand.positions[-1, 0])), 1e-3)

    def test_lower_bend_compliance_reduces_curvature_error(self) -> None:
        stiff = make_strand(1e-5)
        soft = make_strand(1e-2)
        for _ in range(30):
            stiff.step(1.0 / 60.0)
            soft.step(1.0 / 60.0)
        self.assertLess(
            stiff.constraint_errors()["max_bend_error"],
            soft.constraint_errors()["max_bend_error"],
        )

    def test_invalid_inverse_masses_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            XPBDStrand(np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), [-1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
