from __future__ import annotations

import math
from typing import Any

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
from experiments.strand_dynamics.cosserat_quadratic_trust_region import (
    solve_quadratic_trust_region,
)
from experiments.strand_dynamics.cosserat_rod import (
    DiscreteCosseratRod,
    so3_exp,
    so3_log,
)
from experiments.strand_dynamics.export_cosserat_dynamics import (
    build_coupled_variable_density_system,
)


def run_high_stiffness_residual_jacobian_sweep() -> dict[str, Any]:
    """Compare the exact scaled residual Jacobian with centered finite differences.

    Perturbations are expressed in the solver's dimensionless scaled coordinates:
    delta_increment_j = h * coordinate_scale_j. The matrix being checked is
    therefore the same congruence-scaled Hessian returned by the exact assembly.
    This is a derivative-accuracy experiment, not a convergence test.
    """
    values = build_coupled_variable_density_system(
        node_count=5, dt=0.1, seed=1741
    )
    rest_positions = np.asarray(values["rest_positions"], dtype=np.float64)
    rest_rotations = np.asarray(values["rest_rotations"], dtype=np.float64)
    shear_unit = np.array((
        (3.0, 0.2, 0.0),
        (0.2, 2.0, 0.1),
        (0.0, 0.1, 1.5),
    ))
    curvature_unit = np.array((
        (2.5, 0.1, 0.0),
        (0.1, 1.8, 0.15),
        (0.0, 0.15, 2.2),
    ))
    deformation_scale = 0.5
    positions = rest_positions + deformation_scale * (
        np.asarray(values["positions"], dtype=np.float64) - rest_positions
    )
    rotations = np.stack([
        so3_exp(
            deformation_scale
            * so3_log(
                np.asarray(values["rotations"], dtype=np.float64)[node]
                @ rest_rotations[node].T
            )
        ) @ rest_rotations[node]
        for node in range(5)
    ])
    state = RodDynamicState(
        positions,
        rotations,
        deformation_scale
        * np.asarray(values["linear_velocities"], dtype=np.float64),
        deformation_scale
        * np.asarray(values["angular_velocities"], dtype=np.float64),
        0.0,
    )
    mass = RodMassProperties(
        0.5 * np.asarray(values["masses"], dtype=np.float64),
        0.5 * np.asarray(values["body_rotational_inertia"], dtype=np.float64),
    )
    dt = 0.1
    gravity = np.array((0.0, -9.81, 0.0))
    options = ImplicitEulerOptions(
        max_iterations=100,
        relative_tolerance=1e-9,
        absolute_tolerance=1e-12,
        fixed_nodes=(),
    )
    step_sizes = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6)
    records: list[dict[str, Any]] = []

    for stiffness_scale in (1e3, 1e5, 1e6, 1e7):
        rod = DiscreteCosseratRod(
            rest_positions,
            rest_rotations,
            shear_stiffness=stiffness_scale * shear_unit,
            curvature_stiffness=stiffness_scale * curvature_unit,
        )

        def assemble(increment: np.ndarray) -> dict[str, Any]:
            return assemble_implicit_euler_newton_system(
                rod,
                state,
                mass,
                dt,
                gravity=gravity,
                options=options,
                increment=increment,
            )

        zero_increment = np.zeros((5, 6), dtype=np.float64)
        initial = assemble_exact_implicit_euler_hessian(
            rod,
            state,
            mass,
            dt,
            gravity=gravity,
            options=options,
            increment=zero_increment,
        )
        coordinate_scale = np.tile(
            np.asarray(initial["coordinate_scale"], dtype=np.float64), 5
        )
        first_step = solve_quadratic_trust_region(
            np.asarray(initial["hessian"], dtype=np.float64),
            np.asarray(initial["residual"], dtype=np.float64).reshape(-1),
            0.005,
        )
        first_increment = (
            first_step.step.reshape(5, 6)
            * np.asarray(initial["coordinate_scale"], dtype=np.float64)[None, :]
        )

        configurations = (
            ("initial", zero_increment),
            ("after_initial_exact_hessian_trust_region_step", first_increment),
        )
        for configuration_name, base_increment in configurations:
            exact_data = assemble_exact_implicit_euler_hessian(
                rod,
                state,
                mass,
                dt,
                gravity=gravity,
                options=options,
                increment=base_increment,
            )
            exact = np.asarray(exact_data["hessian"], dtype=np.float64)
            base = np.asarray(base_increment, dtype=np.float64).reshape(-1)
            step_records: list[dict[str, float]] = []
            for step_size in step_sizes:
                numerical = np.empty_like(exact)
                for column in range(base.size):
                    plus = base.copy()
                    minus = base.copy()
                    perturbation = step_size * coordinate_scale[column]
                    plus[column] += perturbation
                    minus[column] -= perturbation
                    residual_plus = np.asarray(
                        assemble(plus.reshape(5, 6))["residual"],
                        dtype=np.float64,
                    ).reshape(-1)
                    residual_minus = np.asarray(
                        assemble(minus.reshape(5, 6))["residual"],
                        dtype=np.float64,
                    ).reshape(-1)
                    numerical[:, column] = (
                        residual_plus - residual_minus
                    ) / (2.0 * step_size)

                difference = exact - numerical
                denominator = max(
                    float(np.linalg.norm(exact, ord="fro")),
                    float(np.linalg.norm(numerical, ord="fro")),
                    np.finfo(np.float64).tiny,
                )
                column_errors = [
                    float(np.linalg.norm(difference[:, column]))
                    / max(
                        float(np.linalg.norm(exact[:, column])),
                        float(np.linalg.norm(numerical[:, column])),
                        np.finfo(np.float64).tiny,
                    )
                    for column in range(base.size)
                ]
                step_records.append({
                    "step_size_scaled_coordinates": step_size,
                    "relative_frobenius_error": float(
                        np.linalg.norm(difference, ord="fro") / denominator
                    ),
                    "maximum_column_relative_error": max(column_errors),
                    "minimum_column_relative_error": min(column_errors),
                })

            best = min(
                step_records,
                key=lambda item: item["relative_frobenius_error"],
            )
            records.append({
                "stiffness_scale": stiffness_scale,
                "stiffness_to_mass_scale": stiffness_scale / 0.5,
                "configuration": configuration_name,
                "increment_norm_scaled_coordinates": float(
                    np.linalg.norm(
                        base_increment
                        / np.asarray(initial["coordinate_scale"])[None, :]
                    )
                ),
                "residual_norm": float(np.linalg.norm(exact_data["residual"])),
                "relative_residual": float(exact_data["relative_residual"]),
                "exact_hessian_relative_asymmetry": float(
                    exact_data["symmetry_diagnostics"][
                        "scaled_hessian_relative_asymmetry"
                    ]
                ),
                "exact_hessian_finite": bool(np.all(np.isfinite(exact))),
                "finite_difference_step_sweep": step_records,
                "best_step_size_scaled_coordinates": best[
                    "step_size_scaled_coordinates"
                ],
                "best_relative_frobenius_error": best[
                    "relative_frobenius_error"
                ],
                "best_maximum_column_relative_error": best[
                    "maximum_column_relative_error"
                ],
            })

    return {
        "scope": "5-node helical/twisted synthetic rod; stiffness scales 1e3 through 1e7; two increment states",
        "dt": dt,
        "mass_scale": 0.5,
        "deformation_scale": deformation_scale,
        "finite_difference": "centered differences of the assembled solver-scaled nonlinear residual",
        "coordinate_convention": "dimensionless scaled coordinates; increment perturbation h * coordinate_scale per column",
        "step_sizes_scaled_coordinates": list(step_sizes),
        "case_count": len(records),
        "records": records,
        "interpretation": (
            "finite-difference agreement is assessed over a perturbation-size sweep; "
            "the best observed step is empirical and does not establish a formal "
            "derivative error bound or solver convergence"
        ),
    }
