#include "morphophysics/solvers/batch_tridiagonal_ldlt.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using morphophysics::solvers::TridiagonalSystem;
using morphophysics::solvers::solve_tridiagonal_batch;

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

TridiagonalSystem make_system(std::size_t n, double phase) {
  TridiagonalSystem system;
  system.diagonal.resize(n);
  system.off_diagonal.resize(n - 1);
  system.rhs.resize(n);
  std::vector<double> exact(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (i + 1 < n) {
      system.off_diagonal[i] =
          0.1 * std::sin(phase + 0.13 * static_cast<double>(i));
    }
    const double left = i > 0 ? std::abs(system.off_diagonal[i - 1]) : 0.0;
    const double right = i + 1 < n ? std::abs(system.off_diagonal[i]) : 0.0;
    system.diagonal[i] = 1.0 + left + right;
    exact[i] = std::sin(phase + 0.07 * static_cast<double>(i));
  }
  for (std::size_t i = 0; i < n; ++i) {
    system.rhs[i] = system.diagonal[i] * exact[i];
    if (i > 0) system.rhs[i] += system.off_diagonal[i - 1] * exact[i - 1];
    if (i + 1 < n) system.rhs[i] += system.off_diagonal[i] * exact[i + 1];
  }
  return system;
}

double relative_residual(
    const TridiagonalSystem& system,
    const std::vector<double>& x) {
  long double residual_squared = 0.0L;
  long double rhs_squared = 0.0L;
  for (std::size_t i = 0; i < x.size(); ++i) {
    double value = system.diagonal[i] * x[i];
    if (i > 0) value += system.off_diagonal[i - 1] * x[i - 1];
    if (i + 1 < x.size()) value += system.off_diagonal[i] * x[i + 1];
    const long double residual = static_cast<long double>(value - system.rhs[i]);
    residual_squared += residual * residual;
    rhs_squared += static_cast<long double>(system.rhs[i]) * system.rhs[i];
  }
  return std::sqrt(static_cast<double>(residual_squared / rhs_squared));
}

void test_batch_matches_independent_solves() {
  std::vector<TridiagonalSystem> systems;
  for (std::size_t i = 0; i < 128; ++i) {
    systems.push_back(make_system(4 + (i % 29), 0.01 * static_cast<double>(i)));
  }
  const auto batch = solve_tridiagonal_batch(systems);
  require(batch.all_succeeded(), "valid batch reported a failure");
  require(batch.solutions.size() == systems.size(), "batch result count mismatch");
  for (std::size_t i = 0; i < systems.size(); ++i) {
    require(relative_residual(systems[i], batch.solutions[i]) < 2e-14,
            "batch solution true residual exceeded tolerance");
  }
}

void test_failure_isolation() {
  std::vector<TridiagonalSystem> systems;
  systems.push_back(make_system(12, 0.2));
  systems.push_back({{1.0, 1.0}, {2.0}, {1.0, 1.0}});
  systems.push_back(make_system(19, 0.7));

  const auto batch = solve_tridiagonal_batch(systems);
  require(!batch.all_succeeded(), "invalid member did not fail the batch status");
  require(batch.errors[0].empty(), "valid system before failure did not solve");
  require(!batch.errors[1].empty(), "non-SPD member failure was not recorded");
  require(batch.errors[2].empty(), "valid system after failure did not solve");
  require(relative_residual(systems[0], batch.solutions[0]) < 2e-14,
          "first valid system residual exceeded tolerance");
  require(relative_residual(systems[2], batch.solutions[2]) < 2e-14,
          "last valid system residual exceeded tolerance");
}

void test_empty_batch() {
  const auto batch = solve_tridiagonal_batch({});
  require(batch.all_succeeded(), "empty batch should succeed");
  require(batch.solutions.empty(), "empty batch returned unexpected solutions");
  require(batch.errors.empty(), "empty batch returned unexpected errors");
}

}  // namespace

int main() {
  try {
    test_batch_matches_independent_solves();
    test_failure_isolation();
    test_empty_batch();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "All batched tridiagonal LDLT tests passed.\n";
  return 0;
}
