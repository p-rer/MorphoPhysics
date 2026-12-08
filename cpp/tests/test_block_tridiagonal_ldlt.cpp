#include "morphophysics/solvers/block_tridiagonal_ldlt.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using morphophysics::solvers::BlockTridiagonalLDLT;
using morphophysics::solvers::DenseBlock;
using morphophysics::solvers::factor_block_tridiagonal_ldlt;

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

template <std::size_t B>
DenseBlock<B> multiply(const DenseBlock<B>& a, const DenseBlock<B>& b) {
  DenseBlock<B> result{};
  for (std::size_t i = 0; i < B; ++i) {
    for (std::size_t j = 0; j < B; ++j) {
      for (std::size_t k = 0; k < B; ++k) {
        result[i * B + j] += a[i * B + k] * b[k * B + j];
      }
    }
  }
  return result;
}

template <std::size_t B>
DenseBlock<B> transpose(const DenseBlock<B>& a) {
  DenseBlock<B> result{};
  for (std::size_t i = 0; i < B; ++i) {
    for (std::size_t j = 0; j < B; ++j) {
      result[i * B + j] = a[j * B + i];
    }
  }
  return result;
}

template <std::size_t B>
DenseBlock<B> add(const DenseBlock<B>& a, const DenseBlock<B>& b) {
  DenseBlock<B> result{};
  for (std::size_t i = 0; i < B * B; ++i) result[i] = a[i] + b[i];
  return result;
}

template <std::size_t B>
std::vector<double> apply_block_tridiagonal(
    const std::vector<DenseBlock<B>>& diagonal,
    const std::vector<DenseBlock<B>>& lower,
    const std::vector<double>& x) {
  const std::size_t n = diagonal.size();
  std::vector<double> result(n * B, 0.0);
  for (std::size_t block = 0; block < n; ++block) {
    for (std::size_t row = 0; row < B; ++row) {
      for (std::size_t col = 0; col < B; ++col) {
        result[block * B + row] +=
            diagonal[block][row * B + col] * x[block * B + col];
        if (block > 0) {
          result[block * B + row] +=
              lower[block - 1][row * B + col] *
              x[(block - 1) * B + col];
        }
        if (block + 1 < n) {
          result[block * B + row] +=
              lower[block][col * B + row] *
              x[(block + 1) * B + col];
        }
      }
    }
  }
  return result;
}

template <std::size_t B>
void test_known_spd_system(std::size_t block_count) {
  std::vector<DenseBlock<B>> d(block_count);
  std::vector<DenseBlock<B>> l(block_count - 1);
  std::vector<DenseBlock<B>> diagonal(block_count);
  std::vector<DenseBlock<B>> lower(block_count - 1);

  for (std::size_t block = 0; block < block_count; ++block) {
    for (std::size_t row = 0; row < B; ++row) {
      d[block][row * B + row] = 1.5 + 0.2 * static_cast<double>(block + row);
      for (std::size_t col = 0; col < row; ++col) {
        const double value = 0.015 * static_cast<double>(1 + block + row + col);
        d[block][row * B + col] = value;
        d[block][col * B + row] = value;
      }
    }
  }
  for (std::size_t block = 0; block + 1 < block_count; ++block) {
    for (std::size_t row = 0; row < B; ++row) {
      for (std::size_t col = 0; col < B; ++col) {
        l[block][row * B + col] =
            0.025 * static_cast<double>(1 + row + 2 * col + block);
      }
    }
  }

  diagonal[0] = d[0];
  for (std::size_t block = 1; block < block_count; ++block) {
    lower[block - 1] = multiply<B>(l[block - 1], d[block - 1]);
    const auto contribution = multiply<B>(
        multiply<B>(l[block - 1], d[block - 1]), transpose<B>(l[block - 1]));
    diagonal[block] = add<B>(d[block], contribution);
  }

  std::vector<double> exact(block_count * B);
  for (std::size_t i = 0; i < exact.size(); ++i) {
    exact[i] = std::sin(0.13 * static_cast<double>(i)) +
               0.2 * std::cos(0.07 * static_cast<double>(i));
  }
  const auto rhs = apply_block_tridiagonal<B>(diagonal, lower, exact);
  const auto factor = factor_block_tridiagonal_ldlt<B>(diagonal, lower);
  const auto actual = factor.solve(rhs);

  double max_error = 0.0;
  long double residual_squared = 0.0L;
  long double rhs_squared = 0.0L;
  const auto applied = apply_block_tridiagonal<B>(diagonal, lower, actual);
  for (std::size_t i = 0; i < exact.size(); ++i) {
    max_error = std::max(max_error, std::abs(actual[i] - exact[i]));
    const long double residual =
        static_cast<long double>(applied[i] - rhs[i]);
    residual_squared += residual * residual;
    rhs_squared += static_cast<long double>(rhs[i]) * rhs[i];
  }
  const double relative_residual =
      std::sqrt(static_cast<double>(residual_squared / rhs_squared));
  require(max_error < 2e-12, "block LDLT known-solution error exceeded tolerance");
  require(relative_residual < 2e-14, "block LDLT true residual exceeded tolerance");
}

void test_single_block() {
  const DenseBlock<2> diagonal{4.0, 0.0, 0.0, 9.0};
  const auto factor = factor_block_tridiagonal_ldlt<2>({diagonal}, {});
  const auto x = factor.solve({10.0, 18.0});
  require(std::abs(x[0] - 2.5) < 1e-14, "single block first solve failed");
  require(std::abs(x[1] - 2.0) < 1e-14, "single block second solve failed");
}

void test_invalid_shapes_and_nonfinite_inputs() {
  bool threw = false;
  try {
    (void)factor_block_tridiagonal_ldlt<2>({}, {});
  } catch (const std::invalid_argument&) { threw = true; }
  require(threw, "empty block matrix was not rejected");

  threw = false;
  try {
    (void)factor_block_tridiagonal_ldlt<2>(
        {DenseBlock<2>{1.0, 0.0, 0.0, 1.0},
         DenseBlock<2>{1.0, 0.0, 0.0, 1.0}}, {});
  } catch (const std::invalid_argument&) { threw = true; }
  require(threw, "block off-diagonal size mismatch was not rejected");

  threw = false;
  try {
    (void)factor_block_tridiagonal_ldlt<2>(
        {DenseBlock<2>{1.0, std::numeric_limits<double>::infinity(),
                       0.0, 1.0}}, {});
  } catch (const std::invalid_argument&) { threw = true; }
  require(threw, "non-finite diagonal block was not rejected");

  threw = false;
  try {
    (void)factor_block_tridiagonal_ldlt<2>(
        {DenseBlock<2>{2.0, 0.5, 0.0, 2.0}}, {});
  } catch (const std::invalid_argument&) { threw = true; }
  require(threw, "non-symmetric diagonal block was not rejected");

  threw = false;
  try {
    const auto factor = factor_block_tridiagonal_ldlt<2>(
        {DenseBlock<2>{2.0, 0.0, 0.0, 2.0}}, {});
    (void)factor.solve({1.0});
  } catch (const std::invalid_argument&) { threw = true; }
  require(threw, "rhs size mismatch was not rejected");

  threw = false;
  try {
    const auto factor = factor_block_tridiagonal_ldlt<2>(
        {DenseBlock<2>{2.0, 0.0, 0.0, 2.0}}, {});
    (void)factor.solve({1.0, std::numeric_limits<double>::quiet_NaN()});
  } catch (const std::invalid_argument&) { threw = true; }
  require(threw, "non-finite rhs was not rejected");
}

void test_non_positive_pivots_are_rejected() {
  bool threw = false;
  try {
    (void)factor_block_tridiagonal_ldlt<2>(
        {DenseBlock<2>{-1.0, 0.0, 0.0, 1.0}}, {});
  } catch (const std::domain_error&) { threw = true; }
  require(threw, "non-positive first block pivot was not rejected");

  threw = false;
  try {
    (void)factor_block_tridiagonal_ldlt<2>(
        {DenseBlock<2>{1.0, 0.0, 0.0, 1.0},
         DenseBlock<2>{1.0, 0.0, 0.0, 1.0}},
        {DenseBlock<2>{2.0, 0.0, 0.0, 2.0}});
  } catch (const std::domain_error&) { threw = true; }
  require(threw, "non-positive Schur complement was not rejected");
}

}  // namespace

int main() {
  try {
    test_single_block();
    test_known_spd_system<2>(5);
    test_known_spd_system<6>(4);
    test_invalid_shapes_and_nonfinite_inputs();
    test_non_positive_pivots_are_rejected();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "All block-tridiagonal LDLT tests passed.\n";
  return 0;
}
