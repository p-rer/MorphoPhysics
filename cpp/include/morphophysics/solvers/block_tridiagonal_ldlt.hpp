#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace morphophysics::solvers {

template <std::size_t BlockSize>
using DenseBlock = std::array<double, BlockSize * BlockSize>;

/**
 * Block LDL^T factorization of a symmetric positive-definite block-tridiagonal
 * matrix. Each diagonal Schur block is stored through its dense Cholesky
 * factor; lower contains the unit-lower block multipliers.
 *
 * No pivoting, diagonal shifts, or regularization are performed. A non-finite
 * value or non-positive Schur pivot is reported to the caller.
 */
template <std::size_t BlockSize>
struct BlockTridiagonalLDLT {
  static_assert(BlockSize > 0, "BlockSize must be positive");

  std::vector<DenseBlock<BlockSize>> diagonal_cholesky;
  std::vector<DenseBlock<BlockSize>> lower;

  [[nodiscard]] std::vector<double> solve(
      const std::vector<double>& rhs) const {
    constexpr std::size_t block_size = BlockSize;
    const std::size_t block_count = diagonal_cholesky.size();
    const std::size_t dof_count = block_count * block_size;
    if (block_count == 0 || lower.size() + 1 != block_count ||
        rhs.size() != dof_count) {
      throw std::invalid_argument("incompatible block-tridiagonal factor or rhs size");
    }

    for (std::size_t block = 0; block < block_count; ++block) {
      const auto& factor = diagonal_cholesky[block];
      for (double value : factor) {
        if (!std::isfinite(value)) {
          throw std::invalid_argument("diagonal Cholesky factors must be finite");
        }
      }
      for (std::size_t i = 0; i < block_size; ++i) {
        if (!(factor[i * block_size + i] > 0.0)) {
          throw std::domain_error("diagonal Cholesky factors must have positive pivots");
        }
      }
    }
    for (const auto& multiplier : lower) {
      for (double value : multiplier) {
        if (!std::isfinite(value)) {
          throw std::invalid_argument("block multipliers must be finite");
        }
      }
    }
    for (double value : rhs) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument("rhs must contain only finite values");
      }
    }

    std::vector<double> forward(dof_count);
    for (std::size_t block = 0; block < block_count; ++block) {
      for (std::size_t row = 0; row < block_size; ++row) {
        double value = rhs[block * block_size + row];
        if (block > 0) {
          for (std::size_t col = 0; col < block_size; ++col) {
            value = std::fma(
                -lower[block - 1][row * block_size + col],
                forward[(block - 1) * block_size + col], value);
          }
        }
        if (!std::isfinite(value)) {
          throw std::overflow_error("block forward substitution became non-finite");
        }
        forward[block * block_size + row] = value;
      }
    }

    std::vector<double> diagonal_solution(dof_count);
    for (std::size_t block = 0; block < block_count; ++block) {
      const auto solved = solve_cholesky(
          diagonal_cholesky[block], &forward[block * block_size]);
      for (std::size_t row = 0; row < block_size; ++row) {
        diagonal_solution[block * block_size + row] = solved[row];
      }
    }

    std::vector<double> solution = diagonal_solution;
    for (std::size_t block = block_count - 1; block > 0; --block) {
      for (std::size_t row = 0; row < block_size; ++row) {
        double value = solution[(block - 1) * block_size + row];
        for (std::size_t col = 0; col < block_size; ++col) {
          value = std::fma(
              -lower[block - 1][col * block_size + row],
              solution[block * block_size + col], value);
        }
        if (!std::isfinite(value)) {
          throw std::overflow_error("block back substitution became non-finite");
        }
        solution[(block - 1) * block_size + row] = value;
      }
    }
    return solution;
  }

 private:
  [[nodiscard]] static std::array<double, BlockSize> solve_cholesky(
      const DenseBlock<BlockSize>& factor,
      const double* rhs) {
    std::array<double, BlockSize> intermediate{};
    std::array<double, BlockSize> result{};
    for (std::size_t row = 0; row < BlockSize; ++row) {
      double value = rhs[row];
      for (std::size_t col = 0; col < row; ++col) {
        value = std::fma(
            -factor[row * BlockSize + col], intermediate[col], value);
      }
      intermediate[row] = value / factor[row * BlockSize + row];
      if (!std::isfinite(intermediate[row])) {
        throw std::overflow_error("block diagonal forward solve became non-finite");
      }
    }
    for (std::size_t reverse = BlockSize; reverse > 0; --reverse) {
      const std::size_t row = reverse - 1;
      double value = intermediate[row];
      for (std::size_t col = row + 1; col < BlockSize; ++col) {
        value = std::fma(
            -factor[col * BlockSize + row], result[col], value);
      }
      result[row] = value / factor[row * BlockSize + row];
      if (!std::isfinite(result[row])) {
        throw std::overflow_error("block diagonal back solve became non-finite");
      }
    }
    return result;
  }

  template <std::size_t B>
  friend BlockTridiagonalLDLT<B> factor_block_tridiagonal_ldlt(
      const std::vector<DenseBlock<B>>&,
      const std::vector<DenseBlock<B>>&,
      double);
};

/** Factor a dense symmetric positive-definite block using Cholesky. */
template <std::size_t BlockSize>
[[nodiscard]] inline DenseBlock<BlockSize> factor_spd_block(
    const DenseBlock<BlockSize>& matrix,
    std::size_t block_index) {
  DenseBlock<BlockSize> factor{};
  for (std::size_t row = 0; row < BlockSize; ++row) {
    for (std::size_t col = 0; col <= row; ++col) {
      double value = matrix[row * BlockSize + col];
      for (std::size_t k = 0; k < col; ++k) {
        value = std::fma(
            -factor[row * BlockSize + k],
            factor[col * BlockSize + k], value);
      }
      if (row == col) {
        if (!std::isfinite(value)) {
          throw std::overflow_error(
              "block LDLT produced a non-finite pivot in block " +
              std::to_string(block_index));
        }
        if (!(value > 0.0)) {
          throw std::domain_error(
              "block LDLT encountered a non-positive pivot in block " +
              std::to_string(block_index));
        }
        factor[row * BlockSize + col] = std::sqrt(value);
      } else {
        factor[row * BlockSize + col] =
            value / factor[col * BlockSize + col];
        if (!std::isfinite(factor[row * BlockSize + col])) {
          throw std::overflow_error("block Cholesky factor became non-finite");
        }
      }
    }
  }
  return factor;
}

/**
 * Factor A = L D L^T for a symmetric positive-definite block-tridiagonal
 * matrix. diagonal_blocks[i] is A(i,i); lower_blocks[i] is A(i+1,i).
 * Each diagonal block must be symmetric to symmetry_tolerance.
 */
template <std::size_t BlockSize>
[[nodiscard]] inline BlockTridiagonalLDLT<BlockSize>
factor_block_tridiagonal_ldlt(
    const std::vector<DenseBlock<BlockSize>>& diagonal_blocks,
    const std::vector<DenseBlock<BlockSize>>& lower_blocks,
    double symmetry_tolerance = 1e-12) {
  const std::size_t block_count = diagonal_blocks.size();
  if (block_count == 0 || lower_blocks.size() + 1 != block_count) {
    throw std::invalid_argument(
        "block-tridiagonal arrays must have sizes n and n-1, n >= 1");
  }
  if (!std::isfinite(symmetry_tolerance) || symmetry_tolerance < 0.0) {
    throw std::invalid_argument("symmetry tolerance must be finite and non-negative");
  }

  for (std::size_t block = 0; block < block_count; ++block) {
    const auto& diagonal = diagonal_blocks[block];
    for (double value : diagonal) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument("diagonal blocks must contain finite values");
      }
    }
    for (std::size_t row = 0; row < BlockSize; ++row) {
      for (std::size_t col = row + 1; col < BlockSize; ++col) {
        const double a = diagonal[row * BlockSize + col];
        const double b = diagonal[col * BlockSize + row];
        const double scale = std::max({1.0, std::abs(a), std::abs(b)});
        if (std::abs(a - b) > symmetry_tolerance * scale) {
          throw std::invalid_argument("diagonal blocks must be symmetric");
        }
      }
    }
  }
  for (const auto& block : lower_blocks) {
    for (double value : block) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument("lower blocks must contain finite values");
      }
    }
  }

  BlockTridiagonalLDLT<BlockSize> result;
  result.diagonal_cholesky.resize(block_count);
  result.lower.resize(block_count - 1);
  result.diagonal_cholesky[0] = factor_spd_block<BlockSize>(diagonal_blocks[0], 0);

  for (std::size_t block = 1; block < block_count; ++block) {
    const auto& previous_cholesky = result.diagonal_cholesky[block - 1];
    const auto& lower = lower_blocks[block - 1];

    DenseBlock<BlockSize> inverse_times_lower_transpose{};
    for (std::size_t col = 0; col < BlockSize; ++col) {
      std::array<double, BlockSize> rhs{};
      for (std::size_t row = 0; row < BlockSize; ++row) {
        rhs[row] = lower[col * BlockSize + row];
      }
      const auto solved =
          BlockTridiagonalLDLT<BlockSize>::solve_cholesky(
              previous_cholesky, rhs.data());
      for (std::size_t row = 0; row < BlockSize; ++row) {
        inverse_times_lower_transpose[row * BlockSize + col] = solved[row];
      }
    }

    auto& multiplier = result.lower[block - 1];
    for (std::size_t row = 0; row < BlockSize; ++row) {
      for (std::size_t col = 0; col < BlockSize; ++col) {
        multiplier[row * BlockSize + col] =
            inverse_times_lower_transpose[col * BlockSize + row];
      }
    }

    DenseBlock<BlockSize> schur = diagonal_blocks[block];
    for (std::size_t row = 0; row < BlockSize; ++row) {
      for (std::size_t col = 0; col <= row; ++col) {
        double value = schur[row * BlockSize + col];
        for (std::size_t k = 0; k < BlockSize; ++k) {
          value = std::fma(
              -multiplier[row * BlockSize + k],
              lower[col * BlockSize + k], value);
        }
        schur[row * BlockSize + col] = value;
        schur[col * BlockSize + row] = value;
      }
    }
    result.diagonal_cholesky[block] = factor_spd_block<BlockSize>(schur, block);
  }
  return result;
}

}  // namespace morphophysics::solvers
