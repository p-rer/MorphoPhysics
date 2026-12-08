#include "morphophysics/solvers/batch_tridiagonal_ldlt.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace fs = std::filesystem;
using morphophysics::solvers::TridiagonalSystem;
using morphophysics::solvers::factor_tridiagonal_ldlt;
using morphophysics::solvers::solve_tridiagonal_batch;

namespace {

struct RodPhaseSystem {
  TridiagonalSystem system;
  std::vector<double> reference;
};

std::vector<double> read_vector(std::istream& input, std::size_t count) {
  std::vector<double> values(count);
  for (double& value : values) {
    if (!(input >> value) || !std::isfinite(value)) {
      throw std::runtime_error("invalid or truncated rod phase system file");
    }
  }
  return values;
}

RodPhaseSystem read_system(const fs::path& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot open " + path.string());
  std::size_t n = 0;
  if (!(input >> n) || n == 0) {
    throw std::runtime_error("invalid dimension in " + path.string());
  }
  RodPhaseSystem result;
  result.system.diagonal = read_vector(input, n);
  result.system.off_diagonal = read_vector(input, n - 1);
  result.system.rhs = read_vector(input, n);
  result.reference = read_vector(input, n);
  return result;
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
  return std::sqrt(static_cast<double>(
      residual_squared / std::max(rhs_squared, std::numeric_limits<long double>::min())));
}

double relative_solution_error(
    const std::vector<double>& x,
    const std::vector<double>& reference) {
  long double error_squared = 0.0L;
  long double reference_squared = 0.0L;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const long double error = static_cast<long double>(x[i] - reference[i]);
    error_squared += error * error;
    reference_squared += static_cast<long double>(reference[i]) * reference[i];
  }
  return std::sqrt(static_cast<double>(
      error_squared / std::max(reference_squared, std::numeric_limits<long double>::min())));
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2;
  return values.size() % 2 == 0
      ? 0.5 * (values[middle - 1] + values[middle])
      : values[middle];
}

std::vector<std::vector<double>> solve_serial(
    const std::vector<TridiagonalSystem>& systems) {
  std::vector<std::vector<double>> solutions(systems.size());
  for (std::size_t i = 0; i < systems.size(); ++i) {
    const auto factor = factor_tridiagonal_ldlt(
        systems[i].diagonal, systems[i].off_diagonal);
    solutions[i] = factor.solve(systems[i].rhs);
  }
  return solutions;
}

void validate_solutions(
    const std::vector<RodPhaseSystem>& base,
    const std::vector<std::vector<double>>& solutions,
    std::size_t replicas,
    double& maximum_residual,
    double& maximum_reference_error) {
  if (solutions.size() != base.size() * replicas) {
    throw std::runtime_error("batch solver returned an incorrect solution count");
  }
  for (std::size_t i = 0; i < solutions.size(); ++i) {
    const auto& system = base[i % base.size()];
    maximum_residual = std::max(
        maximum_residual, relative_residual(system.system, solutions[i]));
    maximum_reference_error = std::max(
        maximum_reference_error,
        relative_solution_error(solutions[i], system.reference));
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    fs::path input_dir;
    fs::path output_path;
    std::size_t replicas = 256;
    std::size_t samples = 7;
    for (int i = 1; i < argc; ++i) {
      const std::string argument = argv[i];
      if (argument == "--input-dir" && i + 1 < argc) {
        input_dir = argv[++i];
      } else if (argument == "--output" && i + 1 < argc) {
        output_path = argv[++i];
      } else if (argument == "--replicas" && i + 1 < argc) {
        replicas = static_cast<std::size_t>(std::stoull(argv[++i]));
      } else if (argument == "--samples" && i + 1 < argc) {
        samples = static_cast<std::size_t>(std::stoull(argv[++i]));
      } else {
        throw std::invalid_argument("unknown or incomplete argument: " + argument);
      }
    }
    if (input_dir.empty() || replicas == 0 || samples == 0 || !fs::is_directory(input_dir)) {
      throw std::invalid_argument("valid --input-dir, positive --replicas and --samples are required");
    }

    std::vector<fs::path> paths;
    for (const auto& entry : fs::directory_iterator(input_dir)) {
      if (entry.is_regular_file() && entry.path().extension() == ".txt") {
        paths.push_back(entry.path());
      }
    }
    std::sort(paths.begin(), paths.end());
    if (paths.empty()) throw std::runtime_error("no rod phase systems found");

    std::vector<RodPhaseSystem> base;
    std::vector<TridiagonalSystem> systems;
    std::size_t total_dofs = 0;
    for (const auto& path : paths) {
      base.push_back(read_system(path));
      total_dofs += base.back().system.diagonal.size();
    }
    systems.reserve(base.size() * replicas);
    for (std::size_t replica = 0; replica < replicas; ++replica) {
      for (const auto& item : base) systems.push_back(item.system);
    }

    const auto serial_warmup = solve_serial(systems);
    const auto parallel_warmup = solve_tridiagonal_batch(systems);
    if (!parallel_warmup.all_succeeded()) {
      throw std::runtime_error("parallel warm-up failed");
    }
    (void)serial_warmup;

    std::vector<double> serial_times;
    std::vector<double> parallel_times;
    serial_times.reserve(samples);
    parallel_times.reserve(samples);
    for (std::size_t sample = 0; sample < samples; ++sample) {
      auto start = std::chrono::steady_clock::now();
      const auto serial_solutions = solve_serial(systems);
      auto stop = std::chrono::steady_clock::now();
      serial_times.push_back(
          std::chrono::duration<double, std::milli>(stop - start).count());

      start = std::chrono::steady_clock::now();
      const auto parallel_result = solve_tridiagonal_batch(systems);
      stop = std::chrono::steady_clock::now();
      if (!parallel_result.all_succeeded()) {
        throw std::runtime_error("parallel batch solve reported a failed system");
      }
      parallel_times.push_back(
          std::chrono::duration<double, std::milli>(stop - start).count());

      double serial_residual = 0.0;
      double serial_error = 0.0;
      double parallel_residual = 0.0;
      double parallel_error = 0.0;
      validate_solutions(base, serial_solutions, replicas,
                         serial_residual, serial_error);
      validate_solutions(base, parallel_result.solutions, replicas,
                         parallel_residual, parallel_error);
      if (parallel_residual > 1e-11 || parallel_error > 1e-10 ||
          serial_residual > 1e-11 || serial_error > 1e-10) {
        throw std::runtime_error("batch benchmark accuracy check failed");
      }
    }

    const double serial_median = median(serial_times);
    const double parallel_median = median(parallel_times);
    std::size_t thread_count = 1;
#ifdef _OPENMP
    thread_count = static_cast<std::size_t>(omp_get_max_threads());
#endif
    std::ofstream file_output;
    std::ostream* output = &std::cout;
    if (!output_path.empty()) {
      file_output.open(output_path);
      if (!file_output) throw std::runtime_error("cannot open output file");
      output = &file_output;
    }
    *output << "base_systems,replicas,total_systems,total_phase_dofs,threads,"
               "serial_median_ms,parallel_median_ms,speedup\n";
    *output << base.size() << ',' << replicas << ',' << systems.size() << ','
            << total_dofs * replicas << ',' << thread_count << ','
            << std::setprecision(10) << serial_median << ','
            << parallel_median << ','
            << serial_median / parallel_median << '\n';
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
