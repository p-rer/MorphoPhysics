#include "morphophysics/dynamics/cosserat_dynamics.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sys/resource.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using morphophysics::geometry::Vec3;
using morphophysics::rod::DiscreteCosseratRod;
using morphophysics::dynamics::RodBatchInput;

DiscreteCosseratRod make_rod(std::size_t node_count) {
  DiscreteCosseratRod model;
  model.rest_positions.resize(node_count);
  model.rest_rotations.assign(node_count, morphophysics::geometry::identity3());
  for (std::size_t node = 0; node < node_count; ++node) {
    const double t = static_cast<double>(node) / static_cast<double>(node_count - 1);
    model.rest_positions[node] = {
        0.015 * std::sin(1.7 * t), 0.01 * std::sin(2.1 * t),
        0.45 * t};
  }
  const std::size_t edge_count = node_count - 1;
  model.rest_lengths.resize(edge_count);
  model.rest_shear.resize(edge_count);
  model.rest_relative_rotations.resize(edge_count);
  for (std::size_t edge = 0; edge < edge_count; ++edge) {
    const Vec3 delta = morphophysics::rod::subtract(
        model.rest_positions[edge + 1], model.rest_positions[edge]);
    model.rest_lengths[edge] = morphophysics::geometry::norm(delta);
    model.rest_shear[edge] = delta;
    for (double& value : model.rest_shear[edge]) value /= model.rest_lengths[edge];
    model.rest_relative_rotations[edge] = morphophysics::geometry::identity3();
  }
  model.shear_stiffness = {18.0,0,0, 0,18.0,0, 0,0,24.0};
  model.curvature_stiffness = {0.04,0,0, 0,0.04,0, 0,0,0.02};
  model.validate();
  return model;
}

RodBatchInput make_strand(const DiscreteCosseratRod& model, double phase) {
  RodBatchInput input;
  input.model = model;
  input.mass = morphophysics::dynamics::lumped_mass_properties(
      model, 950.0, 1.5e-4, {1.2e-9, 1.2e-9});
  const std::size_t count = model.rest_positions.size();
  input.state.positions = model.rest_positions;
  input.state.rotations.resize(count);
  input.state.linear_velocities.resize(count);
  input.state.angular_velocities.resize(count);
  for (std::size_t node = 0; node < count; ++node) {
    const double t = static_cast<double>(node) / static_cast<double>(count - 1);
    input.state.positions[node][0] += 1.0e-4 * std::sin(phase + 2.0 * t);
    input.state.positions[node][1] += 1.2e-4 * std::cos(phase + 1.3 * t);
    input.state.rotations[node] = morphophysics::geometry::multiply(
        morphophysics::geometry::exp_so3({
            8.0e-4 * std::sin(phase + t),
            7.0e-4 * std::cos(phase + 0.7 * t),
            5.0e-4 * std::sin(phase + 1.4 * t)}),
        model.rest_rotations[node]);
    input.state.linear_velocities[node] = {
        0.004 * std::sin(phase + t), 0.003 * std::cos(phase + 0.5 * t),
        0.002 * std::sin(phase + 1.2 * t)};
    input.state.angular_velocities[node] = {
        0.008 * std::sin(phase + t), 0.006 * std::cos(phase + t),
        0.005 * std::sin(phase + 0.3 * t)};
  }
  input.state.linear_velocities[0] = {0,0,0};
  input.state.angular_velocities[0] = {0,0,0};
  input.external_force = morphophysics::dynamics::gravity_forces(input.mass, {0,-9.81,0});
  input.options.mass_damping = 0.02;
  input.options.stiffness_damping = 0.0005;
  input.options.relative_tolerance = 1e-8;
  input.options.absolute_tolerance = 0.0;
  input.options.fixed_nodes = {0};
  return input;
}

std::size_t peak_rss_kb() {
#ifdef __linux__
  struct rusage usage {};
  if (getrusage(RUSAGE_SELF, &usage) == 0) {
    return static_cast<std::size_t>(usage.ru_maxrss);
  }
#endif
  return 0;
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2;
  return values.size() % 2 == 0
      ? 0.5 * (values[middle - 1] + values[middle])
      : values[middle];
}

void validate_batch(const std::vector<RodBatchInput>& inputs,
                    const std::vector<morphophysics::dynamics::RodStepResult>& results,
                    double& maximum_relative_residual,
                    double& maximum_linear_relative_residual,
                    double& maximum_state_error) {
  if (results.size() != inputs.size()) {
    throw std::runtime_error("dynamic batch returned an incorrect result count");
  }
  for (std::size_t strand = 0; strand < results.size(); ++strand) {
    if (!results[strand].success) {
      throw std::runtime_error("dynamic batch strand failed: " +
                               results[strand].diagnostics.status);
    }
    maximum_relative_residual = std::max(
        maximum_relative_residual,
        results[strand].diagnostics.final_relative_residual);
    maximum_linear_relative_residual = std::max(
        maximum_linear_relative_residual,
        results[strand].diagnostics.maximum_linear_relative_residual);
    if (!std::isfinite(results[strand].diagnostics.final_relative_residual) ||
        results[strand].diagnostics.final_relative_residual > 1e-8 ||
        results[strand].diagnostics.maximum_linear_relative_residual > 5e-9) {
      throw std::runtime_error("dynamic batch residual exceeded benchmark tolerance");
    }
    const auto& initial = inputs[strand].state;
    const auto& updated = results[strand].state;
    for (std::size_t node = 0; node < initial.positions.size(); ++node) {
      for (std::size_t axis = 0; axis < 3; ++axis) {
        maximum_state_error = std::max(
            maximum_state_error,
            std::abs(updated.positions[node][axis] - initial.positions[node][axis]));
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::size_t strand_count = 32;
    std::size_t node_count = 16;
    std::size_t samples = 7;
    std::filesystem::path output_path;
    for (int i = 1; i < argc; ++i) {
      const std::string argument = argv[i];
      if (argument == "--strands" && i + 1 < argc) {
        strand_count = static_cast<std::size_t>(std::stoull(argv[++i]));
      } else if (argument == "--nodes" && i + 1 < argc) {
        node_count = static_cast<std::size_t>(std::stoull(argv[++i]));
      } else if (argument == "--samples" && i + 1 < argc) {
        samples = static_cast<std::size_t>(std::stoull(argv[++i]));
      } else if (argument == "--output" && i + 1 < argc) {
        output_path = argv[++i];
      } else {
        throw std::invalid_argument("unknown or incomplete argument: " + argument);
      }
    }
    if (strand_count == 0 || node_count < 2 || samples == 0) {
      throw std::invalid_argument("strands/samples must be positive and nodes >= 2");
    }

    const auto model = make_rod(node_count);
    std::vector<RodBatchInput> inputs;
    inputs.reserve(strand_count);
    for (std::size_t strand = 0; strand < strand_count; ++strand) {
      const double phase = 6.283185307179586 * static_cast<double>(strand) /
                           static_cast<double>(strand_count);
      inputs.push_back(make_strand(model, phase));
    }
    constexpr double dt = 1.0 / 120.0;
    const auto serial_warmup =
        morphophysics::dynamics::implicit_euler_batch(inputs, dt, false);
    const auto parallel_warmup =
        morphophysics::dynamics::implicit_euler_batch(inputs, dt, true);
    double warmup_residual = 0.0;
    double warmup_linear_residual = 0.0;
    double warmup_state_error = 0.0;
    validate_batch(inputs, serial_warmup, warmup_residual,
                   warmup_linear_residual, warmup_state_error);
    validate_batch(inputs, parallel_warmup, warmup_residual,
                   warmup_linear_residual, warmup_state_error);

    std::vector<double> serial_times;
    std::vector<double> parallel_times;
    std::vector<double> serial_assembly, parallel_assembly;
    std::vector<double> serial_factorization, parallel_factorization;
    std::vector<double> serial_linear_solve, parallel_linear_solve;
    std::vector<double> serial_line_search, parallel_line_search;
    std::vector<double> serial_step_total, parallel_step_total;
    serial_times.reserve(samples);
    parallel_times.reserve(samples);
    double maximum_relative_residual = 0.0;
    double maximum_linear_relative_residual = 0.0;
    double maximum_state_error = 0.0;
    std::size_t failure_count = 0;
    std::size_t total_newton_iterations = 0;
    std::size_t maximum_newton_iterations = 0;
    std::size_t measured_strand_steps = 0;
    for (std::size_t sample = 0; sample < samples; ++sample) {
      std::vector<morphophysics::dynamics::RodStepResult> serial;
      std::vector<morphophysics::dynamics::RodStepResult> parallel;
      const auto measure = [&](bool parallel_mode, std::vector<double>& timings,
                                std::vector<double>& assembly_timings,
                                std::vector<double>& factorization_timings,
                                std::vector<double>& linear_solve_timings,
                                std::vector<double>& line_search_timings,
                                std::vector<double>& step_timings) {
        const auto start = std::chrono::steady_clock::now();
        auto results = morphophysics::dynamics::implicit_euler_batch(
            inputs, dt, parallel_mode);
        const auto stop = std::chrono::steady_clock::now();
        timings.push_back(
            std::chrono::duration<double, std::milli>(stop - start).count());
        validate_batch(inputs, results, maximum_relative_residual,
                       maximum_linear_relative_residual, maximum_state_error);
        for (const auto& result : results) {
          failure_count += result.success ? 0U : 1U;
          total_newton_iterations += result.diagnostics.iterations;
          maximum_newton_iterations = std::max(
              maximum_newton_iterations, result.diagnostics.iterations);
          ++measured_strand_steps;
        }
        double assembly = 0.0;
        double factorization = 0.0;
        double linear_solve = 0.0;
        double line_search = 0.0;
        double step_total = 0.0;
        for (const auto& result : results) {
          assembly += result.diagnostics.assembly_time_seconds;
          factorization += result.diagnostics.factorization_time_seconds;
          linear_solve += result.diagnostics.linear_solve_time_seconds;
          line_search += result.diagnostics.line_search_time_seconds;
          step_total += result.diagnostics.total_time_seconds;
        }
        const double inverse_count = 1.0 / static_cast<double>(results.size());
        assembly_timings.push_back(1000.0 * assembly * inverse_count);
        factorization_timings.push_back(1000.0 * factorization * inverse_count);
        linear_solve_timings.push_back(1000.0 * linear_solve * inverse_count);
        line_search_timings.push_back(1000.0 * line_search * inverse_count);
        step_timings.push_back(1000.0 * step_total * inverse_count);
        return results;
      };
      if (sample % 2 == 0) {
        serial = measure(false, serial_times, serial_assembly, serial_factorization,
                         serial_linear_solve, serial_line_search, serial_step_total);
        parallel = measure(true, parallel_times, parallel_assembly, parallel_factorization,
                           parallel_linear_solve, parallel_line_search, parallel_step_total);
      } else {
        parallel = measure(true, parallel_times, parallel_assembly, parallel_factorization,
                           parallel_linear_solve, parallel_line_search, parallel_step_total);
        serial = measure(false, serial_times, serial_assembly, serial_factorization,
                         serial_linear_solve, serial_line_search, serial_step_total);
      }
      for (std::size_t strand = 0; strand < strand_count; ++strand) {
        if (serial[strand].success != parallel[strand].success ||
            serial[strand].diagnostics.status != parallel[strand].diagnostics.status) {
          throw std::runtime_error("serial and parallel dynamic batch statuses differ");
        }
        for (std::size_t node = 0; node < node_count; ++node) {
          for (std::size_t axis = 0; axis < 3; ++axis) {
            const double position_error = std::abs(
                serial[strand].state.positions[node][axis] -
                parallel[strand].state.positions[node][axis]);
            const double linear_error = std::abs(
                serial[strand].state.linear_velocities[node][axis] -
                parallel[strand].state.linear_velocities[node][axis]);
            const double angular_error = std::abs(
                serial[strand].state.angular_velocities[node][axis] -
                parallel[strand].state.angular_velocities[node][axis]);
            if (position_error > 2e-10 || linear_error > 2e-8 ||
                angular_error > 2e-8) {
              throw std::runtime_error("serial and parallel dynamic batch states differ");
            }
          }
          for (std::size_t entry = 0; entry < 9; ++entry) {
            const double rotation_error = std::abs(
                serial[strand].state.rotations[node][entry] -
                parallel[strand].state.rotations[node][entry]);
            if (rotation_error > 2e-10) {
              throw std::runtime_error("serial and parallel batch rotations differ");
            }
          }
        }
      }
    }

    std::size_t thread_count = 1;
#ifdef _OPENMP
    thread_count = static_cast<std::size_t>(omp_get_max_threads());
#endif
    const std::size_t hardware_threads = std::thread::hardware_concurrency();
    const double serial_median = median(serial_times);
    const double parallel_median = median(parallel_times);
    if (!(parallel_median > 0.0)) {
      throw std::runtime_error("parallel benchmark time is not positive");
    }
    std::ofstream file_output;
    std::ostream* output = &std::cout;
    if (!output_path.empty()) {
      file_output.open(output_path);
      if (!file_output) throw std::runtime_error("cannot open benchmark output");
      output = &file_output;
    }
    *output << "compiler_version,hardware_threads,omp_threads,strands,nodes,dofs,"
               "peak_rss_kb,serial_batch_median_ms,parallel_batch_median_ms,speedup,"
               "serial_mean_assembly_ms,parallel_mean_assembly_ms,"
               "serial_mean_factorization_ms,parallel_mean_factorization_ms,"
               "serial_mean_linear_solve_ms,parallel_mean_linear_solve_ms,"
               "serial_mean_line_search_ms,parallel_mean_line_search_ms,"
               "serial_mean_step_total_ms,parallel_mean_step_total_ms,"
               "mean_newton_iterations,max_newton_iterations,failure_count,"
               "max_nonlinear_relative_residual,max_linear_relative_residual,"
               "max_position_change\\n";
    *output << '"' << __VERSION__ << '"' << ',' << hardware_threads << ','
            << thread_count << ',' << strand_count << ',' << node_count << ','
            << strand_count * node_count * 6 << ',' << peak_rss_kb() << ','
            << std::setprecision(10) << serial_median << ','
            << parallel_median << ',' << serial_median / parallel_median << ','
            << median(serial_assembly) << ',' << median(parallel_assembly) << ','
            << median(serial_factorization) << ',' << median(parallel_factorization) << ','
            << median(serial_linear_solve) << ',' << median(parallel_linear_solve) << ','
            << median(serial_line_search) << ',' << median(parallel_line_search) << ','
            << median(serial_step_total) << ',' << median(parallel_step_total) << ','
            << (measured_strand_steps == 0 ? 0.0 :
                static_cast<double>(total_newton_iterations) /
                    static_cast<double>(measured_strand_steps)) << ','
            << maximum_newton_iterations << ',' << failure_count << ','
            << maximum_relative_residual << ','
            << maximum_linear_relative_residual << ','
            << maximum_state_error << '\\n';
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
