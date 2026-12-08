import unittest

import numpy as np

from experiments.solver_baselines import OscillatorBatch


class OscillatorBatchTests(unittest.TestCase):
    def test_implicit_euler_does_not_increase_energy(self) -> None:
        mass = np.geomspace(0.2, 5.0, 128)
        stiffness = np.geomspace(1.0, 1e6, 128)
        damping = 0.2 * np.sqrt(mass * stiffness)
        batch = OscillatorBatch(mass, stiffness, damping, np.ones(128), np.zeros(128))

        for _ in range(100):
            report = batch.step(1.0 / 30.0)
            self.assertLessEqual(report["max_energy_change"], 1e-12)
            self.assertTrue(np.all(np.isfinite(batch.positions)))
            self.assertTrue(np.all(np.isfinite(batch.velocities)))

    def test_exact_undamped_solution(self) -> None:
        batch = OscillatorBatch(1.0, 4.0, 0.0, np.array([1.0]), np.array([0.0]))
        x, v = batch.exact_state(np.pi / 4.0, np.array([1.0]), np.array([0.0]))
        np.testing.assert_allclose(x, [0.0], atol=1e-14)
        np.testing.assert_allclose(v, [-2.0], atol=1e-14)

    def test_exact_critically_damped_solution(self) -> None:
        batch = OscillatorBatch(1.0, 1.0, 2.0, np.array([1.0]), np.array([0.0]))
        time = 0.5
        x, v = batch.exact_state(time, np.array([1.0]), np.array([0.0]))
        np.testing.assert_allclose(x, [np.exp(-time) * (1.0 + time)], rtol=1e-14)
        np.testing.assert_allclose(v, [-time * np.exp(-time)], rtol=1e-14)

    def test_exact_overdamped_solution(self) -> None:
        batch = OscillatorBatch(1.0, 1.0, 4.0, np.array([1.0]), np.array([0.0]))
        x, v = batch.exact_state(1.0, np.array([1.0]), np.array([0.0]))
        self.assertTrue(np.all(np.isfinite(x)))
        self.assertTrue(np.all(np.isfinite(v)))
        self.assertLess(float(x[0]), 1.0)
        self.assertLess(float(v[0]), 0.0)

    def test_implicit_euler_equation_residual_is_small(self) -> None:
        batch = OscillatorBatch(
            np.array([0.5, 1.0, 3.0]),
            np.array([10.0, 100.0, 1000.0]),
            np.array([0.1, 1.0, 10.0]),
            np.array([1.0, -0.5, 0.25]),
            np.array([0.2, 1.0, -2.0]),
        )
        report = batch.step(0.01)
        self.assertIsNotNone(report["max_equation_residual"])
        self.assertLess(report["max_equation_residual"], 1e-12)
        self.assertLess(report["max_normalized_equation_residual"], 1e-12)

    def test_batch_matches_independent_scalar_steps(self) -> None:
        mass = np.array([0.5, 1.0, 2.0, 4.0])
        stiffness = np.array([3.0, 30.0, 300.0, 3000.0])
        damping = np.array([0.1, 0.2, 0.5, 1.0])
        positions = np.array([1.0, -0.5, 0.25, 2.0])
        velocities = np.array([0.0, 0.2, -1.0, 3.0])
        batch = OscillatorBatch(mass, stiffness, damping, positions, velocities)
        scalar = [
            OscillatorBatch(mass[i], stiffness[i], damping[i], positions[i:i + 1], velocities[i:i + 1])
            for i in range(len(mass))
        ]

        for _ in range(25):
            batch.step(1.0 / 120.0, "implicit_euler")
            for item in scalar:
                item.step(1.0 / 120.0, "implicit_euler")

        np.testing.assert_allclose(
            batch.positions,
            np.array([item.positions[0] for item in scalar]),
            rtol=1e-13,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            batch.velocities,
            np.array([item.velocities[0] for item in scalar]),
            rtol=1e-13,
            atol=1e-13,
        )

    def test_explicit_euler_gains_energy_for_large_stable_step(self) -> None:
        batch = OscillatorBatch(1.0, 100.0, 0.0, np.array([1.0]), np.array([0.0]))
        initial_energy = float(batch.energy()[0])
        for _ in range(5):
            batch.step(0.1, "explicit_euler")
        self.assertGreater(float(batch.energy()[0]), initial_energy)

    def test_failed_step_preserves_previous_state(self) -> None:
        batch = OscillatorBatch(1e-308, 1e-308, 0.0, np.array([1e308]), np.array([0.0]))
        previous_x = batch.positions.copy()
        previous_v = batch.velocities.copy()

        with self.assertRaises(FloatingPointError):
            batch.step(10.0, "explicit_euler")

        np.testing.assert_array_equal(batch.positions, previous_x)
        np.testing.assert_array_equal(batch.velocities, previous_v)
        self.assertEqual(batch.steps, 0)

    def test_invalid_parameters_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            OscillatorBatch(0.0, 1.0, 0.0, np.array([0.0]), np.array([0.0]))
        with self.assertRaises(ValueError):
            OscillatorBatch(1.0, -1.0, 0.0, np.array([0.0]), np.array([0.0]))

    def test_invalid_step_does_not_mutate_state(self) -> None:
        batch = OscillatorBatch(1.0, 10.0, 0.2, np.array([1.0]), np.array([0.0]))
        previous_x = batch.positions.copy()
        with self.assertRaises(ValueError):
            batch.step(0.0)
        np.testing.assert_array_equal(batch.positions, previous_x)
        self.assertEqual(batch.steps, 0)


if __name__ == "__main__":
    unittest.main()
