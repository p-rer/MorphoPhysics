#include "morphophysics/solvers/tridiagonal_ldlt.hpp"

#include <algorithm>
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

namespace fs = std::filesystem;
using morphophysics::solvers::factor_tridiagonal_ldlt;

namespace {

struct RodPhaseSystem {
  std::vector<double> diagonal;
  std::vector<double> off_diagonal;
  std::vector<double> rhs;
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
  RodPhaseSystem system;
  system.diagonal = read_vector(input, n);
  system.off_diagonal = read_vector(input, n - 1);
  system.rhs = read_vector(input, n);
  system.reference = read_vector(input, n);
  return system;
}

double relative_residual(
    const RodPhaseSystem& system,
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
  if (values.size() % 2 == 0) {
    return 0.5 * (values[middle - 1] + values[middle]);
  }
  return values[middle];
}

void benchmark_file(
    const fs::path& path,
    std::size_t repeats,
    std::size_t samples,
    std::ostream& output) {
  const RodPhaseSystem system = read_system(path);
  const auto factor = factor_tridiagonal_ldlt(
      system.diagonal, system.off_diagonal);
  const auto solution = factor.solve(system.rhs);
  const double residual = relative_residual(system, solution);
  const double solution_error = relative_solution_error(solution, system.reference);
  if (!std::isfinite(residual) || !std::isfinite(solution_error) ||
      residual > 1e-11 || solution_error > 1e-10) {
    throw std::runtime_error("native LDLT failed accuracy check for " + path.string());
  }

  double checksum = 0.0;
  for (std::size_t i = 0; i < 16; ++i) {
    const auto warm_factor = factor_tridiagonal_ldlt(
        system.diagonal, system.off_diagonal);
    const auto warm_solution = warm_factor.solve(system.rhs);
    checksum += warm_solution[i % warm_solution.size()];
  }

  std::vector<double> sample_times;
  sample_times.reserve(samples);
  for (std::size_t sample = 0; sample < samples; ++sample) {
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t repeat = 0; repeat < repeats; ++repeat) {
      const auto current_factor = factor_tridiagonal_ldlt(
          system.diagonal, system.off_diagonal);
      const auto current_solution = current_factor.solve(system.rhs);
      checksum += current_solution[repeat % current_solution.size()];
    }
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed_us =
        std::chrono::duration<double, std::micro>(stop - start).count();
    sample_times.push_back(elapsed_us / static_cast<double>(repeats));
  }

  const std::size_t n = system.diagonal.size();
  const std::size_t storage_bytes =
      (system.diagonal.size() + system.off_diagonal.size()) * sizeof(double);
  output << path.filename().string() << ',' << n << ',' << repeats << ','
         << samples << ',' << std::setprecision(10) << median(sample_times) << ','
         << residual << ',' << solution_error << ',' << storage_bytes << '\n';
  if (!std::isfinite(checksum)) throw std::runtime_error("benchmark checksum became non-finite");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    fs::path input_dir;
    fs::path output_path;
    std::size_t repeats = 1000;
    std::size_t samples = 7;
    for (int i = 1; i < argc; ++i) {
      const std::string argument = argv[i];
      if (argument == "--input-dir" && i + 1 < argc) {
        input_dir = argv[++i];
      } else if (argument == "--output" && i + 1 < argc) {
        output_path = argv[++i];
      } else if (argument == "--repeats" && i + 1 < argc) {
        repeats = static_cast<std::size_t>(std::stoull(argv[++i]));
      } else if (argument == "--samples" && i + 1 < argc) {
        samples = static_cast<std::size_t>(std::stoull(argv[++i]));
      } else {
        throw std::invalid_argument("unknown or incomplete argument: " + argument);
      }
    }
    if (input_dir.empty() || repeats == 0 || samples == 0 || !fs::is_directory(input_dir)) {
      throw std::invalid_argument("valid --input-dir, positive --repeats and --samples are required");
    }

    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(input_dir)) {
      if (entry.is_regular_file() && entry.path().extension() == ".txt") {
        files.push_back(entry.path());
      }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) throw std::runtime_error("no rod phase system files found");

    std::ofstream file_output;
    std::ostream* output = &std::cout;
    if (!output_path.empty()) {
      file_output.open(output_path);
      if (!file_output) throw std::runtime_error("cannot open output file");
      output = &file_output;
    }
    *output << "case,phase_dofs,repeats,samples,median_microseconds,"
               "true_relative_residual,relative_solution_error,storage_bytes\n";
    for (const auto& path : files) {
      benchmark_file(path, repeats, samples, *output);
    }
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
