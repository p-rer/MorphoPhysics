import unittest

import numpy as np

from experiments.solver_baselines.block_banded_ldlt import (
    block_banded_matvec,
    block_banded_to_dense,
    factor_block_banded_ldlt,
)
from experiments.solver_baselines.linear_chain import conjugate_gradient


def make_spd_banded(block_count, block_size, bandwidth, seed):
    rng = np.random.default_rng(seed)
    lower = np.zeros(
        (bandwidth + 1, block_count, block_size, block_size),
        dtype=np.float64,
    )
    lower[0] = np.eye(block_size)
    diagonal = np.zeros((block_count, block_size, block_size))
    for index in range(block_count):
        raw = rng.normal(size=(block_size, block_size))
        diagonal[index] = raw.T @ raw + (1.0 + 0.05 * index) * np.eye(block_size)
        for offset in range(1, min(bandwidth, index) + 1):
            lower[offset, index - offset] = rng.normal(
                scale=0.08, size=(block_size, block_size)
            )

    dense_lower = np.zeros((block_count * block_size, block_count * block_size))
    dense_diagonal = np.zeros_like(dense_lower)
    for index in range(block_count):
        block = slice(index * block_size, (index + 1) * block_size)
        dense_lower[block, block] = np.eye(block_size)
        dense_diagonal[block, block] = diagonal[index]
        for offset in range(1, min(bandwidth, block_count - 1 - index) + 1):
            other = slice(
                (index + offset) * block_size,
                (index + offset + 1) * block_size,
            )
            dense_lower[other, block] = lower[offset, index]
    dense = dense_lower @ dense_diagonal @ dense_lower.T
    bands = np.zeros_like(lower)
    for row in range(block_count):
        row_slice = slice(row * block_size, (row + 1) * block_size)
        for offset in range(min(bandwidth, block_count - 1 - row) + 1):
            column = row + offset
            column_slice = slice(column * block_size, (column + 1) * block_size)
            bands[offset, row] = dense[row_slice, column_slice]
    return bands, dense


class BlockBandedLDLTTests(unittest.TestCase):
    def test_factorization_and_solve_match_dense_reference(self):
        for bandwidth in (1, 2, 3):
            with self.subTest(bandwidth=bandwidth):
                bands, dense = make_spd_banded(18, 3, bandwidth, 83 + bandwidth)
                factor = factor_block_banded_ldlt(bands)
                rhs = np.random.default_rng(89).normal(size=(18, 3))
                actual = factor.solve(rhs).reshape(-1)
                expected = np.linalg.solve(dense, rhs.reshape(-1))
                np.testing.assert_allclose(
                    actual, expected, rtol=1e-11, atol=1e-11
                )
                residual = dense @ actual - rhs.reshape(-1)
                self.assertLess(
                    np.linalg.norm(residual) / np.linalg.norm(rhs), 1e-12
                )

    def test_factorization_reconstructs_dense_matrix(self):
        bands, dense = make_spd_banded(10, 2, 2, 97)
        factor = factor_block_banded_ldlt(bands)
        lower_dense = np.zeros_like(dense)
        diagonal_dense = np.zeros_like(dense)
        for row in range(factor.block_count):
            block = slice(2 * row, 2 * row + 2)
            lower_dense[block, block] = np.eye(2)
            diagonal_dense[block, block] = factor.diagonal[row]
            for offset in range(1, min(factor.bandwidth, row) + 1):
                column = row - offset
                column_slice = slice(2 * column, 2 * column + 2)
                lower_dense[block, column_slice] = factor.lower[offset, column]
        np.testing.assert_allclose(
            lower_dense @ diagonal_dense @ lower_dense.T,
            dense,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_banded_matvec_matches_dense_reference(self):
        bands, dense = make_spd_banded(13, 4, 2, 101)
        vector = np.random.default_rng(103).normal(size=(13, 4))
        actual = block_banded_matvec(bands, vector).reshape(-1)
        np.testing.assert_allclose(actual, dense @ vector.reshape(-1))

    def test_cg_and_banded_ldlt_agree(self):
        bands, dense = make_spd_banded(24, 3, 2, 107)
        diagonal = bands[0].copy()
        inverse_blocks = np.linalg.inv(diagonal)
        rhs = np.random.default_rng(109).normal(size=72)

        def matvec(vector):
            return block_banded_matvec(bands, vector)

        def block_jacobi(residual):
            return np.einsum(
                "nij,nj->ni",
                inverse_blocks,
                residual.reshape(24, 3),
            ).reshape(-1)

        cg = conjugate_gradient(
            matvec,
            rhs,
            preconditioner_solve=block_jacobi,
            preconditioner_name="block_jacobi",
            tolerance=1e-11,
        )
        direct = factor_block_banded_ldlt(bands).solve(rhs)
        self.assertTrue(cg.converged)
        np.testing.assert_allclose(direct, cg.solution, rtol=1e-10, atol=1e-11)
        self.assertLess(
            np.linalg.norm(matvec(direct) - rhs) / np.linalg.norm(rhs),
            1e-12,
        )

    def test_non_positive_pivot_is_rejected(self):
        bands = np.zeros((2, 3, 2, 2))
        bands[0] = np.array([
            [[-1.0, 0.0], [0.0, -1.0]],
            [[2.0, 0.0], [0.0, 2.0]],
            [[2.0, 0.0], [0.0, 2.0]],
        ])
        with self.assertRaises(ArithmeticError):
            factor_block_banded_ldlt(bands)

    def test_invalid_shapes_and_non_finite_data_are_rejected(self):
        with self.assertRaises(ValueError):
            factor_block_banded_ldlt(np.zeros((2, 3, 2)))
        bands, _ = make_spd_banded(5, 2, 1, 113)
        bands[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            factor_block_banded_ldlt(bands)

    def test_flat_and_block_rhs_shapes_are_supported(self):
        bands, dense = make_spd_banded(7, 2, 1, 127)
        rhs = np.random.default_rng(131).normal(size=14)
        factor = factor_block_banded_ldlt(bands)
        np.testing.assert_allclose(
            factor.solve(rhs),
            np.linalg.solve(dense, rhs),
            rtol=1e-11,
            atol=1e-11,
        )


if __name__ == "__main__":
    unittest.main()
