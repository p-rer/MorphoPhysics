import unittest

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    ImplicitEulerOptions,
    RodDynamicState,
    RodMassProperties,
    assemble_implicit_euler_newton_system,
)
from experiments.strand_dynamics.cosserat_implicit_exact_hessian import (
    assemble_exact_implicit_euler_hessian,
)
from experiments.strand_dynamics.cosserat_implicit_trust_region import (
    implicit_euler_exact_trust_region_reference_step,
)
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod, so3_exp


class CosseratImplicitTrustRegionHardCaseTests(unittest.TestCase):
    def test_nonlinear_rod_step_reaches_indefinite_hard_case_branch(self):
        parameter = np.linspace(0.0, 0.8, 3)
        rest_positions = np.column_stack((
            0.25 * np.cos(parameter),
            0.25 * np.sin(parameter),
            0.1 * parameter,
        ))
        rest_rotations = np.stack([
            so3_exp(np.array((0.04 * i, -0.025 * i, 0.03 * i)))
            for i in range(len(parameter))
        ])
        shear = np.array((
            (3.0, 0.2, 0.0),
            (0.2, 2.0, 0.1),
            (0.0, 0.1, 1.5),
        ))
        curvature = np.array((
            (2.5, 0.1, 0.0),
            (0.1, 1.8, 0.15),
            (0.0, 0.15, 2.2),
        ))
        stiffness_scale = 1e7
        rod = DiscreteCosseratRod(
            rest_positions,
            rest_rotations,
            shear_stiffness=stiffness_scale * shear,
            curvature_stiffness=stiffness_scale * curvature,
        )
        positions = rest_positions.copy()
        positions[1] += np.array((0.045, -0.028, 0.021))
        positions[2] += np.array((-0.018, 0.012, 0.009))
        rotations = rest_rotations.copy()
        rotations[1] = so3_exp(np.array((0.11, -0.075, 0.06))) @ rotations[1]
        rotations[2] = so3_exp(np.array((-0.065, 0.09, 0.08))) @ rotations[2]
        state = RodDynamicState(
            positions,
            rotations,
            np.zeros((3, 3)),
            np.zeros((3, 3)),
            0.0,
        )
        mass = RodMassProperties(
            np.array((0.08, 0.13, 0.09)),
            np.stack((
                np.diag((2.1e-3, 1.7e-3, 2.8e-3)),
                np.diag((2.5e-3, 2.0e-3, 3.0e-3)),
                np.diag((1.9e-3, 2.6e-3, 3.2e-3)),
            )),
        )
        dt = 0.1
        radius = 0.05
        options = ImplicitEulerOptions(
            max_iterations=4,
            relative_tolerance=1e-12,
            absolute_tolerance=1e-14,
            fixed_nodes=(),
        )
        zero_increment = np.zeros((3, 6))
        base = assemble_implicit_euler_newton_system(
            rod, state, mass, dt, options=options, increment=zero_increment
        )
        exact = assemble_exact_implicit_euler_hessian(
            rod, state, mass, dt, options=options, increment=zero_increment
        )
        hessian = np.asarray(exact["hessian"], dtype=np.float64)
        eigenvalues, eigenvectors = np.linalg.eigh(hessian)
        self.assertLess(float(eigenvalues[0]), 0.0)
        spectral_gap = float(eigenvalues[-1] - eigenvalues[0])
        self.assertGreater(spectral_gap, 0.0)

        # Construct a nonzero residual orthogonal to the minimum-eigenvalue
        # eigenspace. The regular shifted solution then lies strictly inside
        # the radius, so the global quadratic minimizer is a hard case.
        target_residual = (
            0.1 * radius * spectral_gap * eigenvectors[:, -1]
        )
        coordinate_scale = np.asarray(base["coordinate_scale"], dtype=np.float64)
        external_force = (
            np.asarray(base["residual"], dtype=np.float64)
            - target_residual.reshape(3, 6) / coordinate_scale[None, :]
        ) / dt**2

        # Correct the minimum-eigenspace component after force assembly to
        # account for finite-precision cancellation in the residual formula.
        minimum_mode = eigenvectors[:, 0]
        for _ in range(4):
            assembled = assemble_exact_implicit_euler_hessian(
                rod,
                state,
                mass,
                dt,
                external_force=external_force,
                options=options,
                increment=zero_increment,
            )
            residual = np.asarray(assembled["residual"], dtype=np.float64).reshape(-1)
            projection = float(np.dot(minimum_mode, residual))
            tolerance = (
                100.0 * np.finfo(np.float64).eps
                * max(1.0, float(np.linalg.norm(residual)))
            )
            if abs(projection) <= tolerance:
                break
            external_force += (
                projection * minimum_mode.reshape(3, 6)
                / coordinate_scale[None, :]
            ) / dt**2

        result = implicit_euler_exact_trust_region_reference_step(
            rod,
            state,
            mass,
            dt,
            external_force=external_force,
            options=options,
            initial_radius=radius,
            maximum_radius=radius,
            minimum_radius=radius * 1e-4,
        )
        history = result.diagnostics.iteration_history
        self.assertTrue(history, msg=result.diagnostics.status)
        self.assertTrue(
            history[0].get("hard_case"),
            msg=f"nonlinear trust-region step did not enter hard case: {history[0]}",
        )
        self.assertGreater(float(history[0]["predicted_reduction"]), 0.0)


if __name__ == "__main__":
    unittest.main()
