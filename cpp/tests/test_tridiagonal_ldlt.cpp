#include "morphophysics/solvers/tridiagonal_ldlt.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using morphophysics::solvers::factor_tridiagonal_ldlt;

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

double relative_residual(
    const std::vector<double>& diagonal,
    const std::vector<double>& off_diagonal,
    const std::vector<double>& x,
    const std::vector<double>& rhs) {
  long double residual_squared = 0.0L;
  long double rhs_squared = 0.0L;
  for (std::size_t i = 0; i < diagonal.size(); ++i) {
    double value = diagonal[i] * x[i];
    if (i > 0) value += off_diagonal[i - 1] * x[i - 1];
    if (i + 1 < diagonal.size()) value += off_diagonal[i] * x[i + 1];
    const long double residual = static_cast<long double>(value - rhs[i]);
    residual_squared += residual * residual;
    rhs_squared += static_cast<long double>(rhs[i]) * rhs[i];
  }
  return std::sqrt(static_cast<double>(residual_squared / rhs_squared));
}

void test_single_unknown() {
  const auto factor = factor_tridiagonal_ldlt({4.0}, {});
  const auto x = factor.solve({10.0});
  require(std::abs(x[0] - 2.5) < 1e-14, "single-unknown solve failed");
}

void test_known_spd_systems() {
  for (std::size_t n : {2U, 3U, 30U, 254U, 1022U, 4094U}) {
    std::vector<double> diagonal(n);
    std::vector<double> off_diagonal(n - 1);
    std::vector<double> exact(n);
    for (std::size_t i = 0; i < n; ++i) {
      if (i > 0) off_diagonal[i - 1] = 0.2 * std::sin(0.17 * static_cast<double>(i));
      if (i + 1 < n) off_diagonal[i] = 0.2 * std::sin(0.17 * static_cast<double>(i + 1));
      const double left = i > 0 ? std::abs(off_diagonal[i - 1]) : 0.0;
      const double right = i + 1 < n ? std::abs(off_diagonal[i]) : 0.0;
      diagonal[i] = 1.0 + left + right;
      exact[i] = std::sin(0.013 * static_cast<double>(i)) +
                 0.25 * std::cos(0.031 * static_cast<double>(i));
    }

    std::vector<double> rhs(n);
    for (std::size_t i = 0; i < n; ++i) {
      rhs[i] = diagonal[i] * exact[i];
      if (i > 0) rhs[i] += off_diagonal[i - 1] * exact[i - 1];
      if (i + 1 < n) rhs[i] += off_diagonal[i] * exact[i + 1];
    }

    const auto factor = factor_tridiagonal_ldlt(diagonal, off_diagonal);
    const auto actual = factor.solve(rhs);
    double max_error = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      max_error = std::max(max_error, std::abs(actual[i] - exact[i]));
    }
    require(max_error < 2e-12, "known-solution error exceeded tolerance");
    require(relative_residual(diagonal, off_diagonal, actual, rhs) < 2e-14,
            "true relative residual exceeded tolerance");
  }
}

void test_invalid_shapes_and_nonfinite_inputs() {
  bool threw = false;
  try { (void)factor_tridiagonal_ldlt({}, {}); }
  catch (const std::invalid_argument&) { threw = true; }
  require(threw, "empty matrix was not rejected");

  threw = false;
  try { (void)factor_tridiagonal_ldlt({1.0, 1.0}, {}); }
  catch (const std::invalid_argument&) { threw = true; }
  require(threw, "off-diagonal size mismatch was not rejected");

  threw = false;
  try {
    (void)factor_tridiagonal_ldlt(
        {1.0, std::numeric_limits<double>::infinity()}, {0.0});
  } catch (const std::invalid_argument&) { threw = true; }
  require(threw, "non-finite diagonal was not rejected");

  threw = false;
  try {
    (void)factor_tridiagonal_ldlt(
        {2.0, 2.0}, {std::numeric_limits<double>::quiet_NaN()});
  } catch (const std::invalid_argument&) { threw = true; }
  require(threw, "non-finite off-diagonal was not rejected");

  const auto factor = factor_tridiagonal_ldlt({2.0, 2.0}, {0.25});
  threw = false;
  try { (void)factor.solve({1.0}); }
  catch (const std::invalid_argument&) { threw = true; }
  require(threw, "rhs size mismatch was not rejected");

  threw = false;
  try {
    (void)factor.solve({1.0, std::numeric_limits<double>::quiet_NaN()});
  } catch (const std::invalid_argument&) { threw = true; }
  require(threw, "non-finite rhs was not rejected");

  morphophysics::solvers::TridiagonalLDLT invalid_factor{{1.0, 0.0}, {0.0}};
  threw = false;
  try { (void)invalid_factor.solve({1.0, 1.0}); }
  catch (const std::domain_error&) { threw = true; }
  require(threw, "manually constructed non-positive factor was not rejected");
}

void test_non_positive_pivots_are_rejected() {
  bool threw = false;
  try { (void)factor_tridiagonal_ldlt({1.0, 1.0}, {2.0}); }
  catch (const std::domain_error&) { threw = true; }
  require(threw, "negative second pivot was not rejected");

  threw = false;
  try { (void)factor_tridiagonal_ldlt({1.0, 1.0}, {1.0}); }
  catch (const std::domain_error&) { threw = true; }
  require(threw, "zero second pivot was not rejected");

  threw = false;
  try { (void)factor_tridiagonal_ldlt({0.0}, {}); }
  catch (const std::domain_error&) { threw = true; }
  require(threw, "zero first pivot was not rejected");
}

}  // namespace

int main() {
  try {
    test_single_unknown();
    test_known_spd_systems();
    test_invalid_shapes_and_nonfinite_inputs();
    test_non_positive_pivots_are_rejected();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "All tridiagonal LDLT tests passed.\n";
  return 0;
}
