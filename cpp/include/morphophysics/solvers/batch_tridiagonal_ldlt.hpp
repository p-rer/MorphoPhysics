#pragma once

#include "morphophysics/solvers/tridiagonal_ldlt.hpp"

#include <cstddef>
#include <exception>
#include <string>
#include <vector>

namespace morphophysics::solvers {

struct TridiagonalSystem {
  std::vector<double> diagonal;
  std::vector<double> off_diagonal;
  std::vector<double> rhs;
};

struct TridiagonalBatchResult {
  std::vector<std::vector<double>> solutions;
  std::vector<std::string> errors;

  [[nodiscard]] bool all_succeeded() const {
    for (const auto& error : errors) {
      if (!error.empty()) return false;
    }
    return true;
  }
};

/**
 * Solve independent SPD tridiagonal systems in parallel when OpenMP is
 * available. Each strand is factored and solved independently; one failed
 * system is reported in its own result slot and does not abort other strands.
 *
 * Work and storage are O(sum_s n_s). Without OpenMP this function remains a
 * correct serial fallback with the same result and failure semantics.
 */
[[nodiscard]] inline TridiagonalBatchResult solve_tridiagonal_batch(
    const std::vector<TridiagonalSystem>& systems) {
  TridiagonalBatchResult result;
  result.solutions.resize(systems.size());
  result.errors.resize(systems.size());

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (std::ptrdiff_t index = 0;
       index < static_cast<std::ptrdiff_t>(systems.size()); ++index) {
    const auto& system = systems[static_cast<std::size_t>(index)];
    try {
      const auto factor = factor_tridiagonal_ldlt(
          system.diagonal, system.off_diagonal);
      result.solutions[static_cast<std::size_t>(index)] =
          factor.solve(system.rhs);
    } catch (const std::exception& error) {
      result.errors[static_cast<std::size_t>(index)] = error.what();
    } catch (...) {
      result.errors[static_cast<std::size_t>(index)] =
          "unknown exception while solving tridiagonal system";
    }
  }
  return result;
}

}  // namespace morphophysics::solvers
