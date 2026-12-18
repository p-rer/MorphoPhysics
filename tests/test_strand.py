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


class XPBDComplianceScalingTests(unittest.TestCase):
    def test_stretch_compliance_linear_mesh_scaling_preserves_manufactured_energy(self):
        from experiments.strand_dynamics.run_xpbd_resolution_study import (
            LENGTH,
            continuum_scaled_compliances,
        )

        strain = 0.025
        energies = []
        for nodes in (16, 32, 64, 128):
            spacing = LENGTH / (nodes - 1)
            stretch_compliance, _ = continuum_scaled_compliances(nodes)
            constraint = spacing * strain
            energy = (nodes - 1) * constraint**2 / (2.0 * stretch_compliance)
            energies.append(energy)
        np.testing.assert_allclose(energies, energies[0], rtol=2e-14, atol=0.0)

    def test_bend_compliance_cubic_mesh_scaling_converges_to_continuum_energy(self):
        from experiments.strand_dynamics.run_xpbd_resolution_study import (
            LENGTH,
            REFERENCE_BEND_COMPLIANCE,
            continuum_scaled_compliances,
        )

        curvature = 0.4
        reference_spacing = LENGTH / 15.0
        continuum_energy = (
            curvature**2 * LENGTH * reference_spacing**3
            / (2.0 * REFERENCE_BEND_COMPLIANCE)
        )
        relative_errors = []
        for nodes in (16, 32, 64, 128):
            _, bend_compliance = continuum_scaled_compliances(nodes)
            arc = np.linspace(0.0, LENGTH, nodes)
            radius = 1.0 / curvature
            positions = np.column_stack((
                radius * (1.0 - np.cos(curvature * arc)),
                radius * np.sin(curvature * arc),
                np.zeros(nodes),
            ))
            second_difference = (
                positions[:-2] - 2.0 * positions[1:-1] + positions[2:]
            )
            discrete_energy = float(
                np.sum(second_difference * second_difference) / (2.0 * bend_compliance)
            )
            relative_errors.append(abs(discrete_energy - continuum_energy) / continuum_energy)
        self.assertTrue(all(
            later < earlier
            for earlier, later in zip(relative_errors, relative_errors[1:])
        ))

    def test_xpbd_study_uses_mesh_consistent_lumped_line_mass(self):
        from experiments.strand_dynamics.run_xpbd_resolution_study import (
            LENGTH,
            lumped_nodal_masses,
        )

        for nodes in (8, 16, 32, 64, 128):
            masses = lumped_nodal_masses(nodes)
            self.assertEqual(masses.shape, (nodes,))
            self.assertAlmostEqual(float(np.sum(masses)), LENGTH, places=14)
            self.assertAlmostEqual(masses[0], masses[-1], places=14)
            np.testing.assert_allclose(masses[1:-1], LENGTH / (nodes - 1))

    def test_xpbd_resolution_study_case_reports_finite_diagnostics(self):
        from experiments.strand_dynamics.run_xpbd_resolution_study import (
            continuum_scaled_compliances,
            run_case,
        )

        stretch, bend = continuum_scaled_compliances(8)
        metrics, trajectory = run_case(
            8, 1.0 / 60.0, 2, 4, 1.0 / 30.0, stretch, bend
        )
        self.assertEqual(metrics["frames"], 2)
        self.assertEqual(trajectory.shape, (3, 3))
        self.assertTrue(np.all(np.isfinite(trajectory)))
        self.assertTrue(np.isfinite(metrics["max_stretch_error"]))
        self.assertTrue(np.isfinite(metrics["max_bend_error"]))
        zero_velocity_metrics, zero_velocity_trajectory = run_case(
            8, 1.0 / 60.0, 2, 4, 1.0 / 30.0, stretch, bend,
            initial_lateral_velocity=0.0,
        )
        self.assertEqual(zero_velocity_metrics["initial_lateral_velocity"], 0.0)
        self.assertTrue(np.all(np.isfinite(zero_velocity_trajectory)))


if __name__ == "__main__":
    unittest.main()
