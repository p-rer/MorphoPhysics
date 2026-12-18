#include "morphophysics/dynamics/cosserat_dynamics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using morphophysics::geometry::Mat3;
using morphophysics::geometry::Vec3;
using morphophysics::rod::DiscreteCosseratRod;
using morphophysics::rod::Vec6;
using morphophysics::dynamics::Block6;

struct ExportedSystem {
  std::vector<Block6> diagonal;
  std::vector<Block6> lower;
  std::vector<double> rhs;
  std::vector<double> reference;
};

template <typename T>
std::vector<T> read_values(std::istream& stream, std::size_t count, const char* label) {
  std::vector<T> values(count);
  for (T& value : values) {
    if (!(stream >> value)) throw std::runtime_error(std::string("truncated ") + label);
  }
  return values;
}

std::vector<Vec3> read_vec3s(std::istream& stream, std::size_t count, const char* label) {
  const auto values = read_values<double>(stream, 3 * count, label);
  std::vector<Vec3> result(count);
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t j = 0; j < 3; ++j) result[i][j] = values[3 * i + j];
  }
  return result;
}

std::vector<Mat3> read_mat3s(std::istream& stream, std::size_t count, const char* label) {
  const auto values = read_values<double>(stream, 9 * count, label);
  std::vector<Mat3> result(count);
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t j = 0; j < 9; ++j) result[i][j] = values[9 * i + j];
  }
  return result;
}

std::vector<Vec6> read_vec6s(std::istream& stream, std::size_t count, const char* label) {
  const auto values = read_values<double>(stream, 6 * count, label);
  std::vector<Vec6> result(count);
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t j = 0; j < 6; ++j) result[i][j] = values[6 * i + j];
  }
  return result;
}

struct NativeInput {
  DiscreteCosseratRod model;
  morphophysics::dynamics::RodDynamicState state;
  morphophysics::dynamics::RodMassProperties mass;
  morphophysics::dynamics::ImplicitEulerOptions options;
  std::vector<Vec6> force;
  std::vector<Vec6> increment;
  double dt = 0.0;
};

NativeInput read_native_input(const std::filesystem::path& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("failed to open " + path.string());
  std::string magic;
  int version = 0;
  if (!(stream >> magic >> version) ||
      magic != "MORPHO_COSSERAT_NATIVE_INPUT" || version != 1) {
    throw std::runtime_error("invalid native-input header: " + path.string());
  }
  std::size_t count = 0;
  std::size_t max_iterations = 0;
  std::size_t max_line_search_iterations = 0;
  double relative_tolerance = 0.0;
  double absolute_tolerance = 0.0;
  double armijo = 0.0;
  double backtracking = 0.0;
  double mass_damping = 0.0;
  double stiffness_damping = 0.0;
  double rotation_chart_limit = 0.0;
  double rotation_length_scale = -1.0;
  NativeInput input;
  if (!(stream >> count >> input.dt >> max_iterations >> max_line_search_iterations >>
        relative_tolerance >> absolute_tolerance >> armijo >> backtracking >>
        mass_damping >> stiffness_damping >> rotation_chart_limit >>
        rotation_length_scale) || count < 2) {
    throw std::runtime_error("invalid native-input metadata: " + path.string());
  }
  std::size_t fixed_count = 0;
  if (!(stream >> fixed_count)) throw std::runtime_error("missing fixed-node count");
  input.options.fixed_nodes = read_values<std::size_t>(stream, fixed_count, "fixed nodes");
  input.options.max_iterations = max_iterations;
  input.options.max_line_search_iterations = max_line_search_iterations;
  input.options.relative_tolerance = relative_tolerance;
  input.options.absolute_tolerance = absolute_tolerance;
  input.options.armijo = armijo;
  input.options.backtracking = backtracking;
  input.options.mass_damping = mass_damping;
  input.options.stiffness_damping = stiffness_damping;
  input.options.rotation_chart_limit = rotation_chart_limit;
  if (rotation_length_scale > 0.0) input.options.rotation_length_scale = rotation_length_scale;

  input.model.rest_positions = read_vec3s(stream, count, "rest positions");
  input.model.rest_rotations = read_mat3s(stream, count, "rest rotations");
  input.model.rest_lengths = read_values<double>(stream, count - 1, "rest lengths");
  input.model.rest_shear = read_vec3s(stream, count - 1, "rest shear");
  input.model.rest_relative_rotations = read_mat3s(stream, count - 1, "rest relative rotations");
  const auto shear = read_values<double>(stream, 9, "shear stiffness");
  const auto curvature = read_values<double>(stream, 9, "curvature stiffness");
  for (std::size_t i = 0; i < 9; ++i) {
    input.model.shear_stiffness[i] = shear[i];
    input.model.curvature_stiffness[i] = curvature[i];
  }
  input.mass.masses = read_values<double>(stream, count, "nodal masses");
  input.mass.body_rotational_inertia = read_mat3s(stream, count, "body rotational inertia");
  input.state.positions = read_vec3s(stream, count, "positions");
  input.state.rotations = read_mat3s(stream, count, "rotations");
  input.state.linear_velocities = read_vec3s(stream, count, "linear velocities");
  input.state.angular_velocities = read_vec3s(stream, count, "angular velocities");
  input.force = read_vec6s(stream, count, "external forces");
  input.increment = read_vec6s(stream, count, "increments");
  std::string trailing;
  if (stream >> trailing) throw std::runtime_error("unexpected trailing native-input data");
  input.model.validate();
  input.mass.validate(count);
  input.options.validate();
  return input;
}

ExportedSystem read_exported_system(const std::filesystem::path& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("failed to open " + path.string());
  std::string magic;
  int version = 0;
  std::size_t block_size = 0;
  std::size_t block_count = 0;
  if (!(stream >> magic >> version) ||
      magic != "MORPHO_COSSERAT_BLOCK_SYSTEM" || version != 1 ||
      !(stream >> block_size >> block_count) || block_size != 6 || block_count == 0) {
    throw std::runtime_error("invalid expected block-system file: " + path.string());
  }
  ExportedSystem result;
  result.diagonal.resize(block_count);
  result.lower.resize(block_count - 1);
  result.rhs.resize(6 * block_count);
  for (auto& block : result.diagonal) {
    for (double& value : block) {
      if (!(stream >> value)) throw std::runtime_error("truncated expected diagonal");
    }
  }
  for (auto& block : result.lower) {
    for (double& value : block) {
      if (!(stream >> value)) throw std::runtime_error("truncated expected lower band");
    }
  }
  for (double& value : result.rhs) {
    if (!(stream >> value)) throw std::runtime_error("truncated expected rhs");
  }
  result.reference = read_values<double>(stream, 6 * block_count, "dense reference solution");
  std::string trailing;
  if (stream >> trailing) throw std::runtime_error("unexpected trailing expected-system data");
  return result;
}

double relative_error(const std::vector<double>& actual,
                      const std::vector<double>& expected) {
  if (actual.size() != expected.size()) {
    throw std::runtime_error("native and Python oracle arrays have different dimensions");
  }
  long double error_squared = 0.0L;
  long double expected_squared = 0.0L;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const long double difference = static_cast<long double>(actual[i]) - expected[i];
    error_squared += difference * difference;
    expected_squared += static_cast<long double>(expected[i]) * expected[i];
  }
  return std::sqrt(static_cast<double>(
      error_squared / std::max(expected_squared, 1e-60L)));
}

std::vector<double> flatten_blocks(const std::vector<Block6>& blocks) {
  std::vector<double> result;
  result.reserve(blocks.size() * 36);
  for (const auto& block : blocks) result.insert(result.end(), block.begin(), block.end());
  return result;
}


struct ExpectedTrajectoryStep {
  morphophysics::dynamics::RodDynamicState state;
  morphophysics::dynamics::StepDiagnostics diagnostics;
};

std::vector<ExpectedTrajectoryStep> read_trajectory(
    const std::filesystem::path& path, std::size_t node_count) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("failed to open " + path.string());
  std::string magic;
  int version = 0;
  std::size_t step_count = 0;
  if (!(stream >> magic >> version) ||
      magic != "MORPHO_COSSERAT_TRAJECTORY" || version != 1 ||
      !(stream >> step_count) || step_count == 0) {
    throw std::runtime_error("invalid trajectory header: " + path.string());
  }
  std::vector<ExpectedTrajectoryStep> result(step_count);
  for (auto& expected : result) {
    expected.state.positions = read_vec3s(stream, node_count, "trajectory positions");
    expected.state.rotations = read_mat3s(stream, node_count, "trajectory rotations");
    expected.state.linear_velocities =
        read_vec3s(stream, node_count, "trajectory linear velocities");
    expected.state.angular_velocities =
        read_vec3s(stream, node_count, "trajectory angular velocities");
    if (!(stream >> expected.state.time)) {
      throw std::runtime_error("truncated trajectory time");
    }
    auto& diagnostics = expected.diagnostics;
    diagnostics.status = "converged";
    if (!(stream >> diagnostics.iterations >> diagnostics.initial_residual >>
          diagnostics.final_residual >> diagnostics.final_relative_residual >>
          diagnostics.maximum_linear_relative_residual >>
          diagnostics.line_search_trials >> diagnostics.elastic_energy_before >>
          diagnostics.elastic_energy_after >> diagnostics.kinetic_energy_before >>
          diagnostics.kinetic_energy_after >> diagnostics.damping_dissipation_estimate >>
          diagnostics.external_work_estimate >> diagnostics.mechanical_energy_change)) {
      throw std::runtime_error("truncated trajectory diagnostics");
    }
  }
  std::string trailing;
  if (stream >> trailing) throw std::runtime_error("unexpected trailing trajectory data");
  return result;
}

void compare_values(const std::vector<double>& actual,
                    const std::vector<double>& expected,
                    double absolute_tolerance, double relative_tolerance,
                    const std::string& label) {
  if (actual.size() != expected.size()) {
    throw std::runtime_error(label + " dimensions differ");
  }
  double maximum_difference = 0.0;
  double maximum_reference = 0.0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    maximum_difference = std::max(maximum_difference, std::abs(actual[i] - expected[i]));
    maximum_reference = std::max(maximum_reference, std::abs(expected[i]));
  }
  if (!std::isfinite(maximum_difference) ||
      maximum_difference > absolute_tolerance + relative_tolerance * maximum_reference) {
    throw std::runtime_error(label + " exceeds trajectory parity tolerance (max error=" +
                             std::to_string(maximum_difference) + ")");
  }
}

std::vector<double> flatten_vec3s(const std::vector<Vec3>& values) {
  std::vector<double> result;
  result.reserve(values.size() * 3);
  for (const auto& value : values) result.insert(result.end(), value.begin(), value.end());
  return result;
}

std::vector<double> flatten_mat3s(const std::vector<Mat3>& values) {
  std::vector<double> result;
  result.reserve(values.size() * 9);
  for (const auto& value : values) result.insert(result.end(), value.begin(), value.end());
  return result;
}

bool close_scalar(double actual, double expected,
                  double absolute_tolerance, double relative_tolerance) {
  return std::isfinite(actual) && std::isfinite(expected) &&
      std::abs(actual - expected) <=
          absolute_tolerance + relative_tolerance *
              std::max(std::abs(actual), std::abs(expected));
}

void verify_trajectory(const NativeInput& input,
                       const std::filesystem::path& trajectory_path) {
  const auto expected_steps = read_trajectory(
      trajectory_path, input.state.positions.size());
  auto state = input.state;
  for (std::size_t index = 0; index < expected_steps.size(); ++index) {
    const auto actual = morphophysics::dynamics::implicit_euler_step(
        input.model, state, input.mass, input.dt, input.force, input.options);
    if (!actual.success) {
      throw std::runtime_error("native trajectory step failed: " +
                               actual.diagnostics.status);
    }
    const auto& expected = expected_steps[index];
    compare_values(flatten_vec3s(actual.state.positions),
                   flatten_vec3s(expected.state.positions), 2e-9, 2e-7,
                   "trajectory positions");
    compare_values(flatten_mat3s(actual.state.rotations),
                   flatten_mat3s(expected.state.rotations), 2e-9, 2e-7,
                   "trajectory rotations");
    compare_values(flatten_vec3s(actual.state.linear_velocities),
                   flatten_vec3s(expected.state.linear_velocities), 2e-7, 2e-5,
                   "trajectory linear velocities");
    compare_values(flatten_vec3s(actual.state.angular_velocities),
                   flatten_vec3s(expected.state.angular_velocities), 2e-7, 2e-5,
                   "trajectory angular velocities");
    if (!close_scalar(actual.state.time, expected.state.time, 1e-14, 1e-13)) {
      throw std::runtime_error("trajectory time differs from Python reference");
    }
    const auto& a = actual.diagnostics;
    const auto& e = expected.diagnostics;
    if (std::abs(static_cast<long long>(a.iterations) -
                 static_cast<long long>(e.iterations)) > 1 ||
        std::abs(static_cast<long long>(a.line_search_trials) -
                 static_cast<long long>(e.line_search_trials)) > 2 ||
        !close_scalar(a.final_relative_residual, e.final_relative_residual, 2e-11, 2e-4) ||
        !close_scalar(a.elastic_energy_after, e.elastic_energy_after, 1e-10, 2e-5) ||
        !close_scalar(a.kinetic_energy_after, e.kinetic_energy_after, 1e-10, 2e-5) ||
        !close_scalar(a.damping_dissipation_estimate,
                      e.damping_dissipation_estimate, 1e-10, 2e-5)) {
      throw std::runtime_error("trajectory diagnostics differ from Python reference");
    }
    state = actual.state;
  }
  std::cout << trajectory_path.filename().string()
            << " steps=" << expected_steps.size()
            << " state_and_diagnostics=within_tolerance\n";
}

void verify_failure(
    const NativeInput& input, const std::filesystem::path& failure_path) {
  std::ifstream stream(failure_path);
  if (!stream) throw std::runtime_error("failed to open " + failure_path.string());
  std::string magic;
  std::string expected_status;
  int version = 0;
  if (!(stream >> magic >> version >> expected_status) ||
      magic != "MORPHO_COSSERAT_FAILURE" || version != 1) {
    throw std::runtime_error("invalid failure reference: " + failure_path.string());
  }
  std::string trailing;
  if (stream >> trailing) {
    throw std::runtime_error("unexpected trailing failure-reference data");
  }
  const auto actual = morphophysics::dynamics::implicit_euler_step(
      input.model, input.state, input.mass, input.dt, input.force, input.options);
  if (actual.success || actual.diagnostics.status != expected_status) {
    throw std::runtime_error(
        "native failure status differs from Python reference: expected " +
        expected_status + ", received " + actual.diagnostics.status);
  }
  if (actual.state.positions != input.state.positions ||
      actual.state.rotations != input.state.rotations ||
      actual.state.linear_velocities != input.state.linear_velocities ||
      actual.state.angular_velocities != input.state.angular_velocities ||
      actual.state.time != input.state.time) {
    throw std::runtime_error("native failed step did not preserve the complete input state");
  }
  std::cout << failure_path.filename().string()
            << " status=" << actual.diagnostics.status
            << " rollback=preserved\\n";
}

void verify_native_input(const std::filesystem::path& native_path) {
  NativeInput input = read_native_input(native_path);
  std::filesystem::path expected_path = native_path;
  expected_path.replace_extension(".txt");
  const ExportedSystem expected = read_exported_system(expected_path);
  const auto actual = morphophysics::dynamics::assemble_implicit_euler_newton_system(
      input.model, input.state, input.mass, input.dt, input.force,
      input.options, input.increment);
  if (actual.diagonal.size() != expected.diagonal.size() ||
      actual.lower.size() != expected.lower.size()) {
    throw std::runtime_error("native and Python oracle block counts differ for " +
                             native_path.string());
  }
  const double diagonal_error =
      relative_error(flatten_blocks(actual.diagonal), flatten_blocks(expected.diagonal));
  const double lower_error =
      relative_error(flatten_blocks(actual.lower), flatten_blocks(expected.lower));
  const double rhs_error = relative_error(actual.rhs, expected.rhs);
  const auto factor = morphophysics::solvers::factor_block_tridiagonal_ldlt<6>(
      actual.diagonal, actual.lower);
  const auto native_solution = factor.solve(actual.rhs);
  const double dense_solution_error =
      relative_error(native_solution, expected.reference);
  constexpr double tolerance = 3e-8;
  if (!std::isfinite(diagonal_error) || !std::isfinite(lower_error) ||
      !std::isfinite(rhs_error) || !std::isfinite(dense_solution_error) ||
      diagonal_error > tolerance || lower_error > tolerance ||
      rhs_error > tolerance || dense_solution_error > tolerance) {
    throw std::runtime_error(
        "native Cosserat assembly disagrees with Python oracle for " +
        native_path.filename().string() + " (diag=" + std::to_string(diagonal_error) +
        ", lower=" + std::to_string(lower_error) +
        ", rhs=" + std::to_string(rhs_error) +
        ", dense_solution=" + std::to_string(dense_solution_error) + ")");
  }
  std::cout << native_path.filename().string()
            << " blocks=" << actual.diagonal.size()
            << " diag_rel_error=" << diagonal_error
            << " lower_rel_error=" << lower_error
            << " rhs_rel_error=" << rhs_error
            << " dense_solution_rel_error=" << dense_solution_error << '\n';
  std::filesystem::path trajectory_path = native_path;
  trajectory_path.replace_extension(".trajectory");
  if (std::filesystem::exists(trajectory_path)) {
    verify_trajectory(input, trajectory_path);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if ((argc != 3 && argc != 5 && argc != 7) ||
        std::string(argv[1]) != "--input-dir" ||
        (argc >= 5 && std::string(argv[3]) != "--expected-trajectory-count") ||
        (argc == 7 && std::string(argv[5]) != "--expected-failure-count")) {
      throw std::invalid_argument(
          "usage: verify_cosserat_native_assembly --input-dir DIRECTORY "
          "[--expected-trajectory-count COUNT [--expected-failure-count COUNT]]");
    }
    std::size_t expected_trajectory_count = 0;
    std::size_t expected_failure_count = 0;
    if (argc >= 5) {
      std::size_t parsed_length = 0;
      const auto parsed_count = std::stoull(argv[4], &parsed_length);
      if (parsed_length != std::string(argv[4]).size()) {
        throw std::invalid_argument("expected trajectory count must be an integer");
      }
      expected_trajectory_count = static_cast<std::size_t>(parsed_count);
    }
    if (argc == 7) {
      std::size_t parsed_length = 0;
      const auto parsed_count = std::stoull(argv[6], &parsed_length);
      if (parsed_length != std::string(argv[6]).size()) {
        throw std::invalid_argument("expected failure count must be an integer");
      }
      expected_failure_count = static_cast<std::size_t>(parsed_count);
    }
    const std::filesystem::path directory(argv[2]);
    if (!std::filesystem::is_directory(directory)) {
      throw std::invalid_argument("input directory does not exist");
    }
    std::size_t verified = 0;
    std::size_t verified_trajectories = 0;
    std::size_t verified_failures = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
      if (entry.is_regular_file() && entry.path().extension() == ".native") {
        verify_native_input(entry.path());
        auto trajectory_path = entry.path();
        trajectory_path.replace_extension(".trajectory");
        if (std::filesystem::exists(trajectory_path)) ++verified_trajectories;
        auto failure_path = entry.path();
        failure_path.replace_extension(".failure");
        if (std::filesystem::exists(failure_path)) {
          verify_failure(read_native_input(entry.path()), failure_path);
          ++verified_failures;
        }
        ++verified;
      }
    }
    if (verified == 0) throw std::runtime_error("no native Cosserat input files found");
    if (argc >= 5 && verified_trajectories != expected_trajectory_count) {
      throw std::runtime_error(
          "expected " + std::to_string(expected_trajectory_count) +
          " trajectory fixtures, found " + std::to_string(verified_trajectories));
    }
    if (argc == 7 && verified_failures != expected_failure_count) {
      throw std::runtime_error(
          "expected " + std::to_string(expected_failure_count) +
          " failure fixtures, found " + std::to_string(verified_failures));
    }
    std::cout << "Verified " << verified << " native Cosserat assemblies, "
              << verified_trajectories << " trajectories, and "
              << verified_failures << " failure rollbacks against Python.\\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\\n';
    return 1;
  }
  return 0;
}
