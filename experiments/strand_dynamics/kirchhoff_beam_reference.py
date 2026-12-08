from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from experiments.strand_dynamics.cosserat_dynamics import (
    circular_section_properties,
    lumped_mass_properties,
)
from experiments.strand_dynamics.cosserat_exact_hessian import assemble_exact_hessian
from experiments.strand_dynamics.cosserat_rod import DiscreteCosseratRod


_BETA_FIRST_CANTILEVER = 1.875104068711961


@dataclass(frozen=True)
class KirchhoffCantileverResult:
    node_count: int
    element_count: int
    beam_length: float
    radius: float
    density: float
    young_modulus: float
    poisson_ratio: float
    shear_correction: float
    euler_bernoulli_frequency: float
    cosserat_frequency: float
    relative_frequency_error: float
    minimum_scaled_stiffness_eigenvalue: float


def euler_bernoulli_cantilever_frequency(
    *,
    young_modulus: float,
    second_moment: float,
    density: float,
    area: float,
    length: float,
) -> float:
    """First bending angular frequency of a uniform Euler--Bernoulli cantilever."""
    values = (young_modulus, second_moment, density, area, length)
    if not all(np.isfinite(value) and value > 0.0 for value in values):
        raise ValueError("beam material, section, and length values must be finite and positive")
    bending_rigidity = young_modulus * second_moment
    line_density = density * area
    frequency = _BETA_FIRST_CANTILEVER**2 * math.sqrt(
        bending_rigidity / (line_density * length**4)
    )
    if not np.isfinite(frequency) or frequency <= 0.0:
        raise FloatingPointError("Euler--Bernoulli reference frequency is invalid")
    return frequency


def cosserat_cantilever_first_frequency(
    *,
    node_count: int,
    length: float,
    radius: float,
    density: float,
    young_modulus: float,
    poisson_ratio: float,
    shear_correction: float = 1.0,
) -> KirchhoffCantileverResult:
    """Linearized first cantilever frequency of the nodal shearable Cosserat rod.

    The beam is straight, circular, isotropic, clamped at node 0, and free at
    the opposite end. Its small-shear/rotary-inertia limit is compared with
    the independent Euler--Bernoulli/Kirchhoff cantilever eigenfrequency.
    This is a small-amplitude spectral benchmark, not a nonlinear trajectory
    comparison with the quasistatic-material-frame DER algorithm.
    """
    if not isinstance(node_count, int) or isinstance(node_count, bool) or node_count < 3:
        raise ValueError("node_count must be an integer >= 3")
    scalars = (length, radius, density, young_modulus, poisson_ratio, shear_correction)
    if not all(np.isfinite(value) for value in scalars):
        raise ValueError("beam parameters must be finite")
    if min(length, radius, density, young_modulus) <= 0.0:
        raise ValueError("length, radius, density, and Young's modulus must be positive")
    if not -1.0 < poisson_ratio < 0.5:
        raise ValueError("Poisson ratio must lie in (-1, 0.5)")
    if shear_correction <= 0.0:
        raise ValueError("shear_correction must be positive")

    parameter = np.linspace(0.0, length, node_count)
    rest_positions = np.column_stack((
        np.zeros(node_count),
        np.zeros(node_count),
        parameter,
    ))
    rest_rotations = np.broadcast_to(
        np.eye(3), (node_count, 3, 3)
    ).copy()
    area, (second_moment_1, second_moment_2) = circular_section_properties(radius)
    polar_moment = second_moment_1 + second_moment_2
    shear_modulus = young_modulus / (2.0 * (1.0 + poisson_ratio))

    shear_stiffness = np.diag((
        shear_correction * shear_modulus * area,
        shear_correction * shear_modulus * area,
        young_modulus * area,
    ))
    curvature_stiffness = np.diag((
        young_modulus * second_moment_1,
        young_modulus * second_moment_2,
        shear_modulus * polar_moment,
    ))
    rod = DiscreteCosseratRod(
        rest_positions,
        rest_rotations,
        shear_stiffness=shear_stiffness,
        curvature_stiffness=curvature_stiffness,
    )
    mass = lumped_mass_properties(
        rod,
        density=density,
        cross_section_area=area,
        second_moments=(second_moment_1, second_moment_2),
    )
    stiffness = assemble_exact_hessian(
        rod, rod.rest_positions, rod.rest_rotations
    )

    dof_count = 6 * node_count
    mass_diagonal = np.empty(dof_count, dtype=np.float64)
    for node in range(node_count):
        start = 6 * node
        mass_diagonal[start : start + 3] = mass.masses[node]
        mass_diagonal[start + 3 : start + 6] = np.diag(
            mass.body_rotational_inertia[node]
        )

    # Eliminate the six clamped DOFs exactly. The remaining mass matrix is
    # diagonal in the unrotated circular-section rest configuration.
    free = np.arange(6, dof_count)
    reduced_stiffness = stiffness[np.ix_(free, free)]
    reduced_mass = mass_diagonal[free]
    inverse_sqrt_mass = 1.0 / np.sqrt(reduced_mass)
    scaled_stiffness = (
        inverse_sqrt_mass[:, None]
        * reduced_stiffness
        * inverse_sqrt_mass[None, :]
    )
    scaled_stiffness = 0.5 * (scaled_stiffness + scaled_stiffness.T)
    eigenvalues = np.linalg.eigvalsh(scaled_stiffness)
    spectral_scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    if float(np.min(eigenvalues)) <= 1e-11 * spectral_scale:
        raise FloatingPointError(
            "clamped linearized Cosserat stiffness is not strictly positive "
            "on the free DOFs"
        )
    cosserat_frequency = math.sqrt(float(eigenvalues[0]))
    reference_frequency = euler_bernoulli_cantilever_frequency(
        young_modulus=young_modulus,
        second_moment=second_moment_1,
        density=density,
        area=area,
        length=length,
    )
    return KirchhoffCantileverResult(
        node_count=node_count,
        element_count=node_count - 1,
        beam_length=float(length),
        radius=float(radius),
        density=float(density),
        young_modulus=float(young_modulus),
        poisson_ratio=float(poisson_ratio),
        shear_correction=float(shear_correction),
        euler_bernoulli_frequency=reference_frequency,
        cosserat_frequency=cosserat_frequency,
        relative_frequency_error=(
            cosserat_frequency - reference_frequency
        ) / reference_frequency,
        minimum_scaled_stiffness_eigenvalue=float(np.min(eigenvalues)),
    )


def run_kirchhoff_cantilever_refinement(
    *,
    node_counts: tuple[int, ...] = (5, 9, 17, 33),
    length: float = 1.0,
    radius: float = 0.02,
    density: float = 1000.0,
    young_modulus: float = 1.0e6,
    poisson_ratio: float = 0.3,
) -> dict[str, object]:
    if len(node_counts) < 3 or len(set(node_counts)) != len(node_counts):
        raise ValueError("node_counts must contain at least three distinct resolutions")
    if tuple(sorted(node_counts)) != node_counts:
        raise ValueError("node_counts must be strictly increasing")
    results = [
        cosserat_cantilever_first_frequency(
            node_count=node_count,
            length=length,
            radius=radius,
            density=density,
            young_modulus=young_modulus,
            poisson_ratio=poisson_ratio,
        )
        for node_count in node_counts
    ]
    reference = results[0].euler_bernoulli_frequency
    return {
        "reference_model": "Euler-Bernoulli/Kirchhoff cantilever, first clamped-free bending mode",
        "cosserat_model": "linearized nodal shearable Cosserat energy Hessian with lumped translational and sectional rotary inertia",
        "scope": "small-amplitude spectral comparison; not a nonlinear DER trajectory comparison",
        "parameters": {
            "length": length,
            "radius": radius,
            "density": density,
            "young_modulus": young_modulus,
            "poisson_ratio": poisson_ratio,
        },
        "reference_frequency": reference,
        "results": [asdict(result) for result in results],
        "relative_errors": [
            result.relative_frequency_error for result in results
        ],
    }
