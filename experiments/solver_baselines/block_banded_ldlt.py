from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class BlockBandedLDLT:
    """No-pivoting LDLᵀ factors for a symmetric positive-definite block-banded matrix."""

    lower: np.ndarray
    diagonal: np.ndarray
    bandwidth: int

    @property
    def block_count(self) -> int:
        return int(self.diagonal.shape[0])

    @property
    def block_size(self) -> int:
        return int(self.diagonal.shape[1])

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        values = np.asarray(rhs, dtype=np.float64)
        flat_input = values.ndim == 1
        if flat_input:
            if values.shape != (self.block_count * self.block_size,):
                raise ValueError("flat rhs must match the factor dimension")
            work = values.reshape(self.block_count, self.block_size).copy()
        elif values.shape == (self.block_count, self.block_size):
            work = values.copy()
        else:
            raise ValueError("rhs must have shape (blocks, block_size) or be a matching flat vector")
        if not np.all(np.isfinite(work)):
            raise ValueError("rhs must contain only finite values")

        for row in range(self.block_count):
            for offset in range(1, min(self.bandwidth, row) + 1):
                column = row - offset
                work[row] -= self.lower[offset, column] @ work[column]

        for block in range(self.block_count):
            work[block] = np.linalg.solve(self.diagonal[block], work[block])

        for row in range(self.block_count - 1, -1, -1):
            for offset in range(1, min(self.bandwidth, self.block_count - 1 - row) + 1):
                work[row] -= self.lower[offset, row].T @ work[row + offset]

        if not np.all(np.isfinite(work)):
            raise FloatingPointError("block-banded LDLT solve produced a non-finite result")
        return work.reshape(-1) if flat_input else work


def block_banded_matvec(upper_bands: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Apply a symmetric block-banded matrix from its upper block diagonals."""
    bands = np.asarray(upper_bands, dtype=np.float64)
    values = np.asarray(vector, dtype=np.float64)
    if bands.ndim != 4 or bands.shape[0] < 1 or bands.shape[1] < 1:
        raise ValueError("upper_bands must have shape (bandwidth+1, blocks, block_size, block_size)")
    bandwidth = bands.shape[0] - 1
    block_count = bands.shape[1]
    block_size = bands.shape[2]
    if bands.shape[3] != block_size:
        raise ValueError("matrix blocks must be square")
    if values.shape == (block_count * block_size,):
        work = values.reshape(block_count, block_size)
        flat_output = True
    elif values.shape == (block_count, block_size):
        work = values
        flat_output = False
    else:
        raise ValueError("vector shape does not match the block-banded matrix")
    if not np.all(np.isfinite(bands)) or not np.all(np.isfinite(work)):
        raise ValueError("matrix bands and vector must be finite")

    result = np.zeros_like(work)
    for row in range(block_count):
        result[row] += bands[0, row] @ work[row]
        for offset in range(1, min(bandwidth, block_count - 1 - row) + 1):
            upper = bands[offset, row]
            column = row + offset
            result[row] += upper @ work[column]
            result[column] += upper.T @ work[row]
    return result.reshape(-1) if flat_output else result


def block_banded_to_dense(upper_bands: np.ndarray) -> np.ndarray:
    bands = np.asarray(upper_bands, dtype=np.float64)
    if bands.ndim != 4 or bands.shape[0] < 1 or bands.shape[1] < 1:
        raise ValueError("upper_bands must have shape (bandwidth+1, blocks, block_size, block_size)")
    bandwidth = bands.shape[0] - 1
    block_count = bands.shape[1]
    block_size = bands.shape[2]
    if bands.shape[3] != block_size:
        raise ValueError("matrix blocks must be square")
    if not np.all(np.isfinite(bands)):
        raise ValueError("matrix bands must be finite")
    dense = np.zeros((block_count * block_size, block_count * block_size))
    for row in range(block_count):
        row_slice = slice(row * block_size, (row + 1) * block_size)
        for offset in range(min(bandwidth, block_count - 1 - row) + 1):
            column = row + offset
            column_slice = slice(column * block_size, (column + 1) * block_size)
            dense[row_slice, column_slice] = bands[offset, row]
            if offset:
                dense[column_slice, row_slice] = bands[offset, row].T
    return dense


def factor_block_banded_ldlt(upper_bands: np.ndarray) -> BlockBandedLDLT:
    """Factor an SPD symmetric block-banded matrix as L D Lᵀ.

    The input stores only upper block diagonals: upper_bands[d, i] is
    A[i, i+d]. The algorithm uses no pivoting; positive-definite pivots are
    checked by Cholesky before they are accepted.
    """
    bands = np.asarray(upper_bands, dtype=np.float64)
    if bands.ndim != 4 or bands.shape[0] < 1 or bands.shape[1] < 1:
        raise ValueError("upper_bands must have shape (bandwidth+1, blocks, block_size, block_size)")
    bandwidth = bands.shape[0] - 1
    block_count = bands.shape[1]
    block_size = bands.shape[2]
    if block_size < 1 or bands.shape[3] != block_size:
        raise ValueError("matrix blocks must be non-empty and square")
    if bandwidth >= block_count:
        raise ValueError("bandwidth must be smaller than the block count")
    if not np.all(np.isfinite(bands)):
        raise ValueError("matrix bands must contain only finite values")
    diagonal_blocks = bands[0]
    if not np.allclose(
        diagonal_blocks,
        np.swapaxes(diagonal_blocks, 1, 2),
        rtol=1e-12,
        atol=1e-14,
    ):
        raise ValueError("diagonal blocks must be symmetric")

    lower = np.zeros_like(bands)
    identity = np.eye(block_size)
    lower[0] = identity
    diagonal = np.zeros_like(diagonal_blocks)

    for pivot_index in range(block_count):
        pivot = diagonal_blocks[pivot_index].copy()
        first_previous = max(0, pivot_index - bandwidth)
        for previous in range(first_previous, pivot_index):
            offset = pivot_index - previous
            coupling = lower[offset, previous]
            pivot -= coupling @ diagonal[previous] @ coupling.T

        if not np.all(np.isfinite(pivot)):
            raise FloatingPointError("block LDLT pivot became non-finite")
        pivot = 0.5 * (pivot + pivot.T)
        try:
            np.linalg.cholesky(pivot)
        except np.linalg.LinAlgError as error:
            raise ArithmeticError(
                f"block LDLT encountered a non-positive-definite pivot at block {pivot_index}"
            ) from error
        diagonal[pivot_index] = pivot

        last_row = min(block_count - 1, pivot_index + bandwidth)
        for row in range(pivot_index + 1, last_row + 1):
            offset = row - pivot_index
            coupling = bands[offset, pivot_index].T.copy()
            first_previous = max(0, pivot_index - bandwidth, row - bandwidth)
            for previous in range(first_previous, pivot_index):
                row_offset = row - previous
                pivot_offset = pivot_index - previous
                coupling -= (
                    lower[row_offset, previous]
                    @ diagonal[previous]
                    @ lower[pivot_offset, previous].T
                )
            lower[offset, pivot_index] = np.linalg.solve(
                pivot, coupling.T
            ).T

    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(diagonal)):
        raise FloatingPointError("block LDLT factorization produced non-finite factors")
    return BlockBandedLDLT(lower, diagonal, bandwidth)
