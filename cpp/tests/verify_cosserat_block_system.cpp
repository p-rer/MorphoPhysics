#include "morphophysics/solvers/block_tridiagonal_ldlt.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kBlockSize = 6;
using Block = morphophysics::solvers::DenseBlock<kBlockSize>;

struct System {
  std::vector<Block> diagonal;
  std::vector<Block> lower;
  std::vector<double> rhs;
  std::vector<double> reference;
};

System read_system(const std::filesystem::path& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("failed to open " + path.string());
  std::string magic;
  int version = 0;
  std::size_t block_size = 0;
  std::size_t block_count = 0;
  if (!(stream >> magic >> version) || magic != "MORPHO_COSSERAT_BLOCK_SYSTEM" ||
      version != 1) {
    throw std::runtime_error("invalid Cosserat block-system header: " + path.string());
  }
  if (!(stream >> block_size >> block_count) ||
      block_size != kBlockSize || block_count == 0) {
    throw std::runtime_error("invalid block-system dimensions: " + path.string());
  }

  System system;
  system.diagonal.resize(block_count);
  system.lower.resize(block_count - 1);
  system.rhs.resize(block_count * kBlockSize);
  system.reference.resize(block_count * kBlockSize);
  for (auto& block : system.diagonal) {
    for (double& value : block) {
      if (!(stream >> value)) throw std::runtime_error("truncated diagonal blocks");
    }
  }
  for (auto& block : system.lower) {
    for (double& value : block) {
      if (!(stream >> value)) throw std::runtime_error("truncated lower blocks");
    }
  }
  for (double& value : system.rhs) {
    if (!(stream >> value)) throw std::runtime_error("truncated rhs");
  }
  for (double& value : system.reference) {
    if (!(stream >> value)) throw std::runtime_error("truncated dense reference solution");
  }
  std::string trailing;
  if (stream >> trailing) throw std::runtime_error("unexpected trailing data");
  return system;
}

std::vector<double> apply(
    const System& system,
    const std::vector<double>& x) {
  const std::size_t count = system.diagonal.size();
  std::vector<double> result(count * kBlockSize, 0.0);
  for (std::size_t block = 0; block < count; ++block) {
    for (std::size_t row = 0; row < kBlockSize; ++row) {
      for (std::size_t col = 0; col < kBlockSize; ++col) {
        result[block * kBlockSize + row] +=
            system.diagonal[block][row * kBlockSize + col] *
            x[block * kBlockSize + col];
        if (block > 0) {
          result[block * kBlockSize + row] +=
              system.lower[block - 1][row * kBlockSize + col] *
              x[(block - 1) * kBlockSize + col];
        }
        if (block + 1 < count) {
          result[block * kBlockSize + row] +=
              system.lower[block][col * kBlockSize + row] *
              x[(block + 1) * kBlockSize + col];
        }
      }
    }
  }
  return result;
}

void verify_file(const std::filesystem::path& path) {
  const System system = read_system(path);
  const auto factor = morphophysics::solvers::factor_block_tridiagonal_ldlt<kBlockSize>(
      system.diagonal, system.lower);
  const auto solution = factor.solve(system.rhs);
  const auto applied = apply(system, solution);

  long double residual_squared = 0.0L;
  long double rhs_squared = 0.0L;
  long double error_squared = 0.0L;
  long double reference_squared = 0.0L;
  for (std::size_t i = 0; i < solution.size(); ++i) {
    const long double residual =
        static_cast<long double>(applied[i]) - system.rhs[i];
    const long double error =
        static_cast<long double>(solution[i]) - system.reference[i];
    residual_squared += residual * residual;
    rhs_squared += static_cast<long double>(system.rhs[i]) * system.rhs[i];
    error_squared += error * error;
    reference_squared +=
        static_cast<long double>(system.reference[i]) * system.reference[i];
  }
  const double relative_residual = std::sqrt(static_cast<double>(
      residual_squared / std::max(rhs_squared, 1e-60L)));
  const double relative_error = std::sqrt(static_cast<double>(
      error_squared / std::max(reference_squared, 1e-60L)));
  if (!std::isfinite(relative_residual) || !std::isfinite(relative_error) ||
      relative_residual > 2e-10 || relative_error > 2e-8) {
    throw std::runtime_error(
        "C++ Cosserat solve disagrees with dense reference for " + path.string() +
        " (relative residual=" + std::to_string(relative_residual) +
        ", relative error=" + std::to_string(relative_error) + ")");
  }
  std::cout << path.filename().string()
            << " blocks=" << system.diagonal.size()
            << " relative_residual=" << relative_residual
            << " relative_error=" << relative_error << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 3 || std::string(argv[1]) != "--input-dir") {
      throw std::invalid_argument(
          "usage: verify_cosserat_block_system --input-dir DIRECTORY");
    }
    const std::filesystem::path directory(argv[2]);
    if (!std::filesystem::is_directory(directory)) {
      throw std::invalid_argument("input directory does not exist");
    }
    std::size_t verified = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
      if (entry.is_regular_file() && entry.path().extension() == ".txt" &&
          entry.path().filename().string().rfind("cosserat_", 0) == 0) {
        verify_file(entry.path());
        ++verified;
      }
    }
    if (verified == 0) throw std::runtime_error("no Cosserat system files found");
    std::cout << "Verified " << verified << " exported Cosserat block systems.\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
