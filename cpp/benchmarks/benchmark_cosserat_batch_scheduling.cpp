#include "morphophysics/dynamics/cosserat_dynamics.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using morphophysics::geometry::Vec3;
using morphophysics::rod::DiscreteCosseratRod;
using morphophysics::dynamics::RodBatchInput;
using morphophysics::dynamics::RodStepResult;

DiscreteCosseratRod make_rod(std::size_t count) {
  DiscreteCosseratRod model;
  model.rest_positions.resize(count);
  model.rest_rotations.assign(count, morphophysics::geometry::identity3());
  for (std::size_t node = 0; node < count; ++node) {
    const double s = static_cast<double>(node) / static_cast<double>(count - 1);
    model.rest_positions[node] = {0.01 * std::sin(2.0 * s), 0.0, 0.5 * s};
  }
  model.rest_lengths.resize(count - 1);
  model.rest_shear.resize(count - 1);
  model.rest_relative_rotations.assign(
      count - 1, morphophysics::geometry::identity3());
  for (std::size_t edge = 0; edge + 1 < count; ++edge) {
    const Vec3 edge_vector = morphophysics::rod::subtract(
        model.rest_positions[edge + 1], model.rest_positions[edge]);
    model.rest_lengths[edge] = morphophysics::geometry::norm(edge_vector);
    model.rest_shear[edge] = edge_vector;
    for (double& value : model.rest_shear[edge]) {
      value /= model.rest_lengths[edge];
    }
  }
  model.shear_stiffness = {18.0,0,0, 0,18.0,0, 0,0,24.0};
  model.curvature_stiffness = {0.04,0,0, 0,0.04,0, 0,0,0.02};
  model.validate();
  return model;
}

RodBatchInput make_input(std::size_t count, std::size_t index) {
  RodBatchInput input;
  input.model = make_rod(count);
  const double area = 1.5e-4;
  const double density = 950.0;
  const double moment = 1.2e-9;
  input.mass = morphophysics::dynamics::lumped_mass_properties(
      input.model, density, area, {moment, moment});
  input.state.positions = input.model.rest_positions;
  input.state.rotations = input.model.rest_rotations;
  input.state.linear_velocities.resize(count);
  input.state.angular_velocities.resize(count);
  const double phase = 0.31 * static_cast<double>(index);
  for (std::size_t node = 0; node < count; ++node) {
    const double s = static_cast<double>(node) / static_cast<double>(count - 1);
    input.state.positions[node][1] += 1e-5 * std::sin(phase + 2.0 * s);
    input.state.linear_velocities[node] = {
        2e-3 * std::sin(phase + s), 1e-3 * std::cos(phase + s), 0.0};
    input.state.angular_velocities[node] = {
        2e-3 * std::cos(phase + s), 1e-3 * std::sin(phase + 2.0 * s), 0.0};
  }
  input.state.linear_velocities[0] = {0.0, 0.0, 0.0};
  input.state.angular_velocities[0] = {0.0, 0.0, 0.0};
  input.external_force = morphophysics::dynamics::gravity_forces(
      input.mass, {0.0, -9.81, 0.0});
  input.options.fixed_nodes = {0};
  input.options.mass_damping = 0.02;
  input.options.stiffness_damping = 0.0005;
  input.options.relative_tolerance = 1e-8;
  input.options.absolute_tolerance = 0.0;
  return input;
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2;
  return values[middle];
}

std::vector<RodStepResult> run(
    const std::vector<RodBatchInput>& inputs, bool parallel, bool dynamic) {
  auto results = morphophysics::dynamics::implicit_euler_batch(
      inputs, 1.0 / 240.0, parallel, dynamic);
  for (const auto& result : results) {
    if (!result.success ||
        !std::isfinite(result.diagnostics.final_relative_residual) ||
        result.diagnostics.final_relative_residual > 1e-8 ||
        result.diagnostics.maximum_linear_relative_residual > 5e-9) {
      throw std::runtime_error(
          "batch solve failed its convergence checks: " +
          result.diagnostics.status);
    }
  }
  return results;
}

void compare(const std::vector<RodStepResult>& reference,
             const std::vector<RodStepResult>& candidate) {
  if (reference.size() != candidate.size()) {
    throw std::runtime_error("batch result count differs");
  }
  for (std::size_t strand = 0; strand < reference.size(); ++strand) {
    if (reference[strand].success != candidate[strand].success ||
        reference[strand].diagnostics.status != candidate[strand].diagnostics.status) {
      throw std::runtime_error("batch status differs between schedules");
    }
    for (std::size_t node = 0; node < reference[strand].state.positions.size(); ++node) {
      for (std::size_t axis = 0; axis < 3; ++axis) {
        if (std::abs(reference[strand].state.positions[node][axis] -
                     candidate[strand].state.positions[node][axis]) > 2e-10 ||
            std::abs(reference[strand].state.linear_velocities[node][axis] -
                     candidate[strand].state.linear_velocities[node][axis]) > 2e-8 ||
            std::abs(reference[strand].state.angular_velocities[node][axis] -
                     candidate[strand].state.angular_velocities[node][axis]) > 2e-8) {
          throw std::runtime_error("batch state differs between schedules");
        }
      }
      for (std::size_t entry = 0; entry < 9; ++entry) {
        if (std::abs(reference[strand].state.rotations[node][entry] -
                     candidate[strand].state.rotations[node][entry]) > 2e-10) {
          throw std::runtime_error("batch rotation differs between schedules");
        }
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::size_t strand_count = 40;
    std::size_t samples = 7;
    for (int i = 1; i < argc; ++i) {
      const std::string argument = argv[i];
      if (argument == "--strands" && i + 1 < argc) {
        strand_count = static_cast<std::size_t>(std::stoull(argv[++i]));
      } else if (argument == "--samples" && i + 1 < argc) {
        samples = static_cast<std::size_t>(std::stoull(argv[++i]));
      } else {
        throw std::invalid_argument("unknown or incomplete argument: " + argument);
      }
    }
    if (strand_count == 0 || samples == 0) {
      throw std::invalid_argument("strands and samples must be positive");
    }

    std::vector<RodBatchInput> inputs;
    inputs.reserve(strand_count);
    std::size_t total_nodes = 0;
    std::size_t minimum_nodes = 0;
    std::size_t maximum_nodes = 0;
    for (std::size_t strand = 0; strand < strand_count; ++strand) {
      const std::size_t count = 8 + 4 * (strand % 7);
      inputs.push_back(make_input(count, strand));
      total_nodes += count;
      minimum_nodes = minimum_nodes == 0 ? count : std::min(minimum_nodes, count);
      maximum_nodes = std::max(maximum_nodes, count);
    }

    const auto serial_reference = run(inputs, false, false);
    const auto static_reference = run(inputs, true, false);
    const auto dynamic_reference = run(inputs, true, true);
    compare(serial_reference, static_reference);
    compare(serial_reference, dynamic_reference);

    std::vector<double> serial_times;
    std::vector<double> static_times;
    std::vector<double> dynamic_times;
    for (std::size_t sample = 0; sample < samples; ++sample) {
      const auto measure = [&](bool parallel, bool dynamic,
                               std::vector<double>& timings) {
        const auto start = std::chrono::steady_clock::now();
        const auto result = run(inputs, parallel, dynamic);
        const auto stop = std::chrono::steady_clock::now();
        compare(serial_reference, result);
        timings.push_back(std::chrono::duration<double, std::milli>(
            stop - start).count());
      };
      if (sample % 2 == 0) {
        measure(false, false, serial_times);
        measure(true, false, static_times);
        measure(true, true, dynamic_times);
      } else {
        measure(true, true, dynamic_times);
        measure(true, false, static_times);
        measure(false, false, serial_times);
      }
    }

    std::cout << "strands,min_nodes,max_nodes,total_nodes,dofs,samples,"
                 "serial_median_ms,static_parallel_median_ms,"
                 "dynamic_parallel_median_ms,static_speedup,dynamic_speedup\n";
    const double serial = median(serial_times);
    const double statik = median(static_times);
    const double dynamic = median(dynamic_times);
    std::cout << strand_count << ',' << minimum_nodes << ',' << maximum_nodes
              << ',' << total_nodes << ',' << 6 * total_nodes << ',' << samples
              << ',' << std::setprecision(10) << serial << ',' << statik << ','
              << dynamic << ',' << serial / statik << ',' << serial / dynamic
              << '\n';
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
