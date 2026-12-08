#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace morphophysics::solvers {

struct TridiagonalLDLT {
  std::vector<double> diagonal;
  std::vector<double> lower;

  [[nodiscard]] std::vector<double> solve(
      const std::vector<double>& rhs) const {
    const std::size_t n = diagonal.size();
    if (n == 0 || lower.size() + 1 != n || rhs.size() != n) {
      throw std::invalid_argument("incompatible tridiagonal factor or rhs size");
    }
    for (double pivot : diagonal) {
      if (!std::isfinite(pivot) || !(pivot > 0.0)) {
        throw std::domain_error("factor must contain finite positive pivots");
      }
    }
    for (double multiplier : lower) {
      if (!std::isfinite(multiplier)) {
        throw std::invalid_argument("factor multipliers must be finite");
      }
    }

    std::vector<double> y(n);
    for (std::size_t i = 0; i < n; ++i) {
      if (!std::isfinite(rhs[i])) {
        throw std::invalid_argument("rhs must contain only finite values");
      }
      y[i] = rhs[i];
      if (i > 0) {
        y[i] = std::fma(-lower[i - 1], y[i - 1], y[i]);
      }
      if (!std::isfinite(y[i])) {
        throw std::overflow_error("forward substitution produced a non-finite value");
      }
    }

    std::vector<double> x(n);
    for (std::size_t i = 0; i < n; ++i) {
      x[i] = y[i] / diagonal[i];
      if (!std::isfinite(x[i])) {
        throw std::overflow_error("diagonal solve produced a non-finite value");
      }
    }

    for (std::size_t i = n - 1; i > 0; --i) {
      x[i - 1] = std::fma(-lower[i - 1], x[i], x[i - 1]);
      if (!std::isfinite(x[i - 1])) {
        throw std::overflow_error("back substitution produced a non-finite value");
      }
    }
    return x;
  }
};

/**
 * Factor a symmetric positive-definite tridiagonal matrix A as L D L^T.
 *
 * diagonal stores A(i,i), and off_diagonal stores A(i,i+1).
 * The factorization has O(n) time and storage. No pivoting, diagonal shifts,
 * or regularization are performed. Every computed pivot must be finite and
 * strictly positive; failure is reported to the caller.
 */
[[nodiscard]] inline TridiagonalLDLT factor_tridiagonal_ldlt(
    const std::vector<double>& diagonal,
    const std::vector<double>& off_diagonal) {
  const std::size_t n = diagonal.size();
  if (n == 0 || off_diagonal.size() + 1 != n) {
    throw std::invalid_argument("tridiagonal arrays must have sizes n and n-1, n >= 1");
  }

  for (double value : diagonal) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("diagonal must contain only finite values");
    }
  }
  for (double value : off_diagonal) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("off-diagonal must contain only finite values");
    }
  }

  TridiagonalLDLT factor;
  factor.diagonal.resize(n);
  factor.lower.resize(n - 1);
  factor.diagonal[0] = diagonal[0];
  if (!(factor.diagonal[0] > 0.0)) {
    throw std::domain_error("tridiagonal LDLT encountered a non-positive pivot at index 0");
  }

  for (std::size_t i = 0; i + 1 < n; ++i) {
    factor.lower[i] = off_diagonal[i] / factor.diagonal[i];
    if (!std::isfinite(factor.lower[i])) {
      throw std::overflow_error("tridiagonal LDLT multiplier became non-finite");
    }
    factor.diagonal[i + 1] =
        std::fma(-off_diagonal[i], factor.lower[i], diagonal[i + 1]);
    if (!std::isfinite(factor.diagonal[i + 1])) {
      throw std::overflow_error("tridiagonal LDLT pivot became non-finite");
    }
    if (!(factor.diagonal[i + 1] > 0.0)) {
      throw std::domain_error(
          "tridiagonal LDLT encountered a non-positive pivot at index " +
          std::to_string(i + 1));
    }
  }
  return factor;
}

}  // namespace morphophysics::solvers
