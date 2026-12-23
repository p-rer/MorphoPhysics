from __future__ import annotations

from decimal import Decimal, localcontext

import numpy as np


DECIMAL_REFERENCE_PRECISION = 120


def decimal_block_objective_reference(
    diagonal: np.ndarray,
    lower: np.ndarray,
    increment: np.ndarray,
    rhs_base: np.ndarray,
    dt: float,
    shear_energy_terms: np.ndarray,
    curvature_energy_terms: np.ndarray,
) -> dict[str, Decimal]:
    """Evaluate the assembled objective in high-precision decimal arithmetic.

    The block matrix is interpreted as symmetric block tridiagonal. The lower
    array stores block (i + 1, i). All input floats are converted exactly with
    Decimal.from_float. This independently evaluates the block matrix-vector
    product, quadratic/linear products, and scalar sums. Element energies and
    assembled matrix coefficients remain binary64 inputs.
    """
    blocks = np.asarray(diagonal, dtype=np.float64)
    off_diagonal = np.asarray(lower, dtype=np.float64)
    delta = np.asarray(increment, dtype=np.float64)
    rhs = np.asarray(rhs_base, dtype=np.float64)
    shear = np.asarray(shear_energy_terms, dtype=np.float64).reshape(-1)
    curvature = np.asarray(curvature_energy_terms, dtype=np.float64).reshape(-1)

    if blocks.ndim != 3 or blocks.shape[0] < 1 or blocks.shape[1] != blocks.shape[2]:
        raise ValueError("diagonal must have shape (node_count, block_size, block_size)")
    node_count, block_size, _ = blocks.shape
    if off_diagonal.shape != (node_count - 1, block_size, block_size):
        raise ValueError("lower blocks have an incompatible shape")
    if delta.shape != (node_count, block_size) or rhs.shape != delta.shape:
        raise ValueError("increment and rhs_base must match the reduced block system")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    arrays = (blocks, off_diagonal, delta, rhs, shear, curvature)
    if any(not np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("objective reference inputs must be finite")

    def to_decimal(value: float) -> Decimal:
        return Decimal.from_float(float(value))

    with localcontext() as context:
        context.prec = DECIMAL_REFERENCE_PRECISION
        decimal_delta = [
            [to_decimal(value) for value in row] for row in delta
        ]
        decimal_rhs = [
            [to_decimal(value) for value in row] for row in rhs
        ]
        decimal_diagonal = [
            [[to_decimal(value) for value in row] for row in node]
            for node in blocks
        ]
        decimal_lower = [
            [[to_decimal(value) for value in row] for row in node]
            for node in off_diagonal
        ]

        matrix_increment = [
            [Decimal(0) for _ in range(block_size)]
            for _ in range(node_count)
        ]
        for node in range(node_count):
            for row in range(block_size):
                terms = [
                    decimal_diagonal[node][row][column]
                    * decimal_delta[node][column]
                    for column in range(block_size)
                ]
                if node > 0:
                    terms.extend(
                        decimal_lower[node - 1][row][column]
                        * decimal_delta[node - 1][column]
                        for column in range(block_size)
                    )
                if node + 1 < node_count:
                    terms.extend(
                        decimal_lower[node][column][row]
                        * decimal_delta[node + 1][column]
                        for column in range(block_size)
                    )
                matrix_increment[node][row] = sum(terms, Decimal(0))

        quadratic = sum(
            (
                decimal_delta[node][row] * matrix_increment[node][row]
                for node in range(node_count)
                for row in range(block_size)
            ),
            Decimal(0),
        )
        linear = sum(
            (
                decimal_delta[node][row] * decimal_rhs[node][row]
                for node in range(node_count)
                for row in range(block_size)
            ),
            Decimal(0),
        )
        elastic = sum(
            (to_decimal(value) for value in shear),
            Decimal(0),
        ) + sum(
            (to_decimal(value) for value in curvature),
            Decimal(0),
        )
        dt_decimal = to_decimal(dt)
        inertial_term = Decimal("0.5") * quadratic
        rhs_term = -linear
        elastic_term = dt_decimal * dt_decimal * elastic
        objective = inertial_term + rhs_term + elastic_term
        return {
            "inertial_term": +inertial_term,
            "rhs_term": +rhs_term,
            "elastic_term": +elastic_term,
            "objective": +objective,
        }
