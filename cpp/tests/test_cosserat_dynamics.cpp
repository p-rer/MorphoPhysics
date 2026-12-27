#include "morphophysics/dynamics/cosserat_dynamics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using namespace morphophysics;
using rod::DiscreteCosseratRod;
using rod::Vec6;
using geometry::Mat3;
using geometry::Vec3;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

Mat3 diagonal3(double a, double b, double c) {
  return {a,0,0, 0,b,0, 0,0,c};
}

DiscreteCosseratRod make_rod() {
  DiscreteCosseratRod model;
  model.rest_positions = {{0,0,0}, {0.7,0.1,0.0}, {1.25,0.35,0.15}, {1.8,0.42,0.25}};
  model.rest_rotations = {
      geometry::exp_so3({0.05,-0.02,0.01}), geometry::exp_so3({0.12,0.04,-0.03}),
      geometry::exp_so3({0.18,-0.01,0.07}), geometry::exp_so3({0.21,0.03,0.1})};
  const std::size_t edges = model.rest_positions.size() - 1;
  model.rest_lengths.resize(edges);
  model.rest_shear.resize(edges);
  model.rest_relative_rotations.resize(edges);
  for (std::size_t edge = 0; edge < edges; ++edge) {
    const Vec3 delta = rod::subtract(model.rest_positions[edge + 1], model.rest_positions[edge]);
    model.rest_lengths[edge] = geometry::norm(delta);
    model.rest_shear[edge] = rod::multiply(geometry::transpose(model.rest_rotations[edge]), delta);
    for (double& value : model.rest_shear[edge]) value /= model.rest_lengths[edge];
    model.rest_relative_rotations[edge] = geometry::multiply(
        geometry::transpose(model.rest_rotations[edge]), model.rest_rotations[edge + 1]);
  }
  model.shear_stiffness = diagonal3(12.0, 9.0, 15.0);
  model.curvature_stiffness = diagonal3(0.8, 1.1, 0.6);
  model.validate();
  return model;
}

DiscreteCosseratRod make_straight_rod(std::size_t count, double length) {
  DiscreteCosseratRod model;
  constexpr double pi = 3.14159265358979323846;
  constexpr double radius = 0.004;
  constexpr double young = 2.0e6;
  constexpr double poisson = 0.35;
  const double shear = young / (2.0 * (1.0 + poisson));
  const double shear_correction = 6.0 / 7.0;
  const double area = pi * radius * radius;
  const double moment = pi * std::pow(radius, 4) / 4.0;
  const double spacing = length / static_cast<double>(count - 1);
  model.rest_positions.resize(count);
  model.rest_rotations.assign(count, geometry::exp_so3({0.0, 0.0, 0.0}));
  model.rest_lengths.assign(count - 1, spacing);
  model.rest_shear.assign(count - 1, Vec3{0.0, 0.0, 1.0});
  model.rest_relative_rotations.assign(
      count - 1, geometry::exp_so3({0.0, 0.0, 0.0}));
  for (std::size_t node = 0; node < count; ++node) {
    const double coordinate = spacing * static_cast<double>(node);
    model.rest_positions[node] = {0.0, 0.0, coordinate};
  }
  model.shear_stiffness = diagonal3(
      shear_correction * shear * area,
      shear_correction * shear * area,
      young * area);
  model.curvature_stiffness = diagonal3(
      young * moment, young * moment, shear * 2.0 * moment);
  model.validate();
  return model;
}

dynamics::RodMassProperties make_mass(std::size_t count) {
  dynamics::RodMassProperties mass;
  mass.masses.assign(count, 0.2);
  mass.body_rotational_inertia.assign(count, diagonal3(0.003, 0.004, 0.005));
  mass.validate(count);
  return mass;
}

dynamics::RodDynamicState make_state(const DiscreteCosseratRod& model) {
  dynamics::RodDynamicState state;
  state.positions = model.rest_positions;
  state.rotations = model.rest_rotations;
  state.linear_velocities.resize(model.rest_positions.size());
  state.angular_velocities.resize(model.rest_positions.size());
  for (std::size_t node = 0; node < state.positions.size(); ++node) {
    state.positions[node][1] += 0.012 * static_cast<double>(node * node);
    state.positions[node][2] -= 0.004 * static_cast<double>(node);
    state.rotations[node] = geometry::multiply(
        geometry::exp_so3({0.006 * node, -0.009 * node, 0.004 * node}),
        state.rotations[node]);
    state.linear_velocities[node] = {0.01 * node, -0.02 * node, 0.005 * node};
    state.angular_velocities[node] = {0.03 * node, -0.01 * node, 0.02 * node};
  }
  state.linear_velocities[0] = {0,0,0};
  state.angular_velocities[0] = {0,0,0};
  return state;
}

void test_newton_system_and_block_solve() {
  const auto model = make_rod();
  const auto state = make_state(model);
  const auto mass = make_mass(state.positions.size());
  dynamics::ImplicitEulerOptions options;
  options.mass_damping = 0.015;
  options.stiffness_damping = 0.0008;
  options.fixed_nodes = {0};
  std::vector<Vec6> force(state.positions.size());
  for (std::size_t node = 0; node < force.size(); ++node) {
    force[node] = {0.0, -0.3, 0.02, 0.001, -0.002, 0.0005};
  }
  std::vector<Vec6> increment(state.positions.size());
  increment[1] = {0.001,-0.002,0.0005,0.0002,-0.0001,0.0003};
  increment[2] = {-0.001,0.001,0.0003,-0.0001,0.0002,-0.0002};
  increment[3] = {0.0005,-0.0004,0.0002,0.0001,0.0001,-0.0001};
  const auto system = dynamics::assemble_implicit_euler_newton_system(
      model, state, mass, 0.004, force, options, increment);
  require(system.diagonal.size() == 3 && system.lower.size() == 2,
          "fixed-node reduction produced incorrect path dimensions");
  require(system.rhs.size() == 18 && system.residual.size() == 18,
          "Newton residual dimensions are incorrect");
  require(std::isfinite(system.objective_roundoff_estimate) &&
          system.objective_roundoff_estimate > 0.0,
          "objective roundoff estimate is invalid");
  for (const auto& block : system.diagonal) {
    for (std::size_t row = 0; row < 6; ++row) {
      for (std::size_t col = 0; col < 6; ++col) {
        require(std::abs(block[6 * row + col] - block[6 * col + row]) < 2e-10,
                "Newton diagonal block is not symmetric");
      }
    }
  }
  const auto factor = solvers::factor_block_tridiagonal_ldlt<6>(
      system.diagonal, system.lower);
  const auto solution = factor.solve(system.rhs);
  std::vector<Vec6> shaped(3);
  for (std::size_t node = 0; node < 3; ++node) {
    for (std::size_t dof = 0; dof < 6; ++dof) shaped[node][dof] = solution[6 * node + dof];
  }
  const auto applied = dynamics::block_tridiagonal_matvec(
      system.diagonal, system.lower, shaped);
  long double residual_squared = 0.0L;
  long double rhs_squared = 0.0L;
  for (std::size_t node = 0; node < 3; ++node) {
    for (std::size_t dof = 0; dof < 6; ++dof) {
      const double residual = applied[node][dof] - system.rhs[6 * node + dof];
      residual_squared += static_cast<long double>(residual) * residual;
      rhs_squared += static_cast<long double>(system.rhs[6 * node + dof]) *
                     system.rhs[6 * node + dof];
    }
  }
  const double relative_residual = std::sqrt(static_cast<double>(
      residual_squared / std::max(rhs_squared, 1e-60L)));
  require(std::isfinite(relative_residual) && relative_residual < 2e-9,
          "native Newton block solve failed its recomputed true residual");
}

void test_fixed_node_separation_and_invalid_mass() {
  const auto model = make_rod();
  auto state = make_state(model);
  const auto mass = make_mass(state.positions.size());
  state.linear_velocities[1] = {0,0,0};
  state.angular_velocities[1] = {0,0,0};
  dynamics::ImplicitEulerOptions options;
  options.fixed_nodes = {1};
  std::vector<Vec6> force(state.positions.size());
  std::vector<Vec6> increment(state.positions.size());
  const auto system = dynamics::assemble_implicit_euler_newton_system(
      model, state, mass, 0.005, force, options, increment);
  require(system.free_nodes == std::vector<std::size_t>({0,2,3}),
          "fixed-node path reduction returned incorrect free-node ordering");
  require(system.lower.size() == 2, "fixed-node path reduction lost a reduced link");
  double gap_norm = 0.0;
  for (double value : system.lower[0]) gap_norm += value * value;
  require(gap_norm == 0.0, "reduced path must have a zero link across a fixed node");
  auto invalid_mass = mass;
  invalid_mass.body_rotational_inertia[2] = diagonal3(0.003, -0.004, 0.005);
  bool rejected = false;
  try {
    (void)dynamics::assemble_implicit_euler_newton_system(
        model, state, invalid_mass, 0.005, force, options, increment);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "non-SPD rotational inertia was accepted");
}


void test_step_commit_and_transactional_rollback() {
  const auto model = make_rod();
  const auto mass = make_mass(model.rest_positions.size());
  dynamics::RodDynamicState rest_state;
  rest_state.positions = model.rest_positions;
  rest_state.rotations = model.rest_rotations;
  rest_state.linear_velocities.resize(model.rest_positions.size());
  rest_state.angular_velocities.resize(model.rest_positions.size());
  std::vector<Vec6> force(model.rest_positions.size());
  dynamics::ImplicitEulerOptions options;
  options.fixed_nodes = {0};
  const auto committed = dynamics::implicit_euler_step(
      model, rest_state, mass, 0.004, force, options);
  require(committed.success && committed.diagnostics.status == "converged",
          "rest-state implicit step did not converge");
  require(std::abs(committed.state.time - 0.004) < 1e-15,
          "successful step did not advance simulation time");
  require(committed.state.positions == rest_state.positions &&
          committed.state.rotations == rest_state.rotations,
          "zero-load rest step changed the configuration");

  const auto perturbed = make_state(model);
  options.max_iterations = 0;
  const auto rolled_back = dynamics::implicit_euler_step(
      model, perturbed, mass, 0.004, force, options);
  require(!rolled_back.success &&
          rolled_back.diagnostics.status == "nonlinear_iteration_limit",
          "iteration exhaustion did not report a failed step");
  require(rolled_back.state.time == perturbed.time &&
          rolled_back.state.positions == perturbed.positions &&
          rolled_back.state.rotations == perturbed.rotations &&
          rolled_back.state.linear_velocities == perturbed.linear_velocities &&
          rolled_back.state.angular_velocities == perturbed.angular_velocities,
          "failed implicit step did not preserve the original state");
}


void test_lumped_mass_gravity_and_uniform_translation() {
  const auto model = make_rod();
  constexpr double density = 950.0;
  constexpr double area = 2.0e-4;
  const std::array<double, 2> moments{1.0e-8, 1.5e-8};
  const auto mass = dynamics::lumped_mass_properties(model, density, area, moments);
  const double total_length = std::accumulate(
      model.rest_lengths.begin(), model.rest_lengths.end(), 0.0);
  const double total_mass = std::accumulate(
      mass.masses.begin(), mass.masses.end(), 0.0);
  require(std::abs(total_mass - density * area * total_length) < 1e-13,
          "lumped nodal masses do not conserve total line mass");
  const auto gravity = dynamics::gravity_forces(mass, {0.0,-9.81,0.0});
  dynamics::RodDynamicState state;
  state.positions = model.rest_positions;
  state.rotations = model.rest_rotations;
  state.linear_velocities.assign(model.rest_positions.size(), Vec3{0.02,-0.01,0.03});
  state.angular_velocities.resize(model.rest_positions.size());
  dynamics::ImplicitEulerOptions options;
  const double dt = 0.01;
  const auto result = dynamics::implicit_euler_step(
      model, state, mass, dt, gravity, options);
  require(result.success, "uniform gravity step failed");
  for (std::size_t node = 0; node < state.positions.size(); ++node) {
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const double expected_velocity =
          state.linear_velocities[node][axis] + (axis == 1 ? -9.81 * dt : 0.0);
      const double expected_position =
          state.positions[node][axis] + dt * expected_velocity;
      require(std::abs(result.state.linear_velocities[node][axis] - expected_velocity) < 2e-9,
              "uniform gravity did not produce the expected free translational velocity");
      require(std::abs(result.state.positions[node][axis] - expected_position) < 2e-10,
              "uniform gravity did not produce the expected backward-Euler translation");
    }
    require(result.state.rotations[node] == state.rotations[node],
            "uniform gravity changed an unconstrained node orientation");
  }
  require(result.diagnostics.damping_dissipation_estimate >= 0.0,
          "damping dissipation estimate must be non-negative");
}

void test_variable_density_mass_quadrature() {
  const auto model = make_rod();
  constexpr double density = 950.0;
  constexpr double area = 2.0e-4;
  const std::array<double, 2> moments{1.0e-8, 1.5e-8};
  const auto uniform = dynamics::lumped_mass_properties(
      model, density, area, moments);
  const auto uniform_density = std::vector<double>(model.rest_positions.size(), density);
  const auto integrated_uniform = dynamics::lumped_mass_properties_variable_density(
      model, uniform_density, area, moments);
  require(uniform.masses.size() == integrated_uniform.masses.size(),
          "constant-density quadrature changed the node count");
  for (std::size_t node = 0; node < uniform.masses.size(); ++node) {
    require(std::abs(uniform.masses[node] - integrated_uniform.masses[node]) < 1e-14,
            "constant-density quadrature differs from dual-length lumping");
    for (std::size_t entry = 0; entry < 9; ++entry) {
      require(std::abs(uniform.body_rotational_inertia[node][entry] -
                       integrated_uniform.body_rotational_inertia[node][entry]) < 1e-20,
              "constant-density rotary inertia differs from dual-length lumping");
    }
  }

  std::vector<double> coordinate(model.rest_positions.size(), 0.0);
  for (std::size_t edge = 0; edge < model.rest_lengths.size(); ++edge) {
    coordinate[edge + 1] = coordinate[edge] + model.rest_lengths[edge];
  }
  const double total_length = coordinate.back();
  std::vector<double> density_values(coordinate.size());
  for (std::size_t node = 0; node < coordinate.size(); ++node) {
    const double normalized = 2.0 * coordinate[node] / total_length - 1.0;
    density_values[node] = density * (1.0 + 0.5 * normalized);
  }
  const auto variable = dynamics::lumped_mass_properties_variable_density(
      model, density_values, area, moments);
  const double total_mass = std::accumulate(
      variable.masses.begin(), variable.masses.end(), 0.0);
  require(std::abs(total_mass - density * area * total_length) < 1e-13,
          "linear-density quadrature did not preserve integrated mass");
  std::array<double, 9> total_inertia{};
  for (const auto& node_inertia : variable.body_rotational_inertia) {
    for (std::size_t entry = 0; entry < 9; ++entry) {
      total_inertia[entry] += node_inertia[entry];
    }
  }
  require(std::abs(total_inertia[0] - density * total_length * moments[0]) < 1e-20 &&
          std::abs(total_inertia[4] - density * total_length * moments[1]) < 1e-20 &&
          std::abs(total_inertia[8] - density * total_length *
              (moments[0] + moments[1])) < 1e-20,
          "linear-density quadrature did not preserve integrated sectional inertia");
  require(variable.masses.back() > variable.masses.front(),
          "increasing line density did not increase distal nodal mass");
}

void test_batch_failure_isolation_and_parallel_parity() {
  const auto model = make_rod();
  const auto mass = make_mass(model.rest_positions.size());
  dynamics::RodDynamicState rest;
  rest.positions = model.rest_positions;
  rest.rotations = model.rest_rotations;
  rest.linear_velocities.resize(model.rest_positions.size());
  rest.angular_velocities.resize(model.rest_positions.size());
  std::vector<Vec6> zero_force(model.rest_positions.size());
  dynamics::ImplicitEulerOptions good_options;
  dynamics::ImplicitEulerOptions failing_options;
  failing_options.max_iterations = 0;
  std::vector<dynamics::RodBatchInput> inputs;
  inputs.push_back({model, rest, mass, zero_force, good_options});
  inputs.push_back({model, make_state(model), mass, zero_force, failing_options});
  const auto serial = dynamics::implicit_euler_batch(inputs, 0.004, false);
  const auto parallel = dynamics::implicit_euler_batch(inputs, 0.004, true);
  const auto dynamic = dynamics::implicit_euler_batch(inputs, 0.004, true, true);
  require(serial.size() == 2 && parallel.size() == 2 && dynamic.size() == 2,
          "batch step returned an incorrect number of strand results");
  require(serial[0].success && !serial[1].success,
          "one strand's nonlinear failure was not isolated");
  for (std::size_t index = 0; index < serial.size(); ++index) {
    for (const auto* scheduled : {&parallel[index], &dynamic[index]}) {
      require(serial[index].success == scheduled->success &&
              serial[index].diagnostics.status == scheduled->diagnostics.status,
              "serial and parallel batch statuses differ");
      require(serial[index].state.positions == scheduled->state.positions &&
              serial[index].state.rotations == scheduled->state.rotations &&
              serial[index].state.linear_velocities == scheduled->state.linear_velocities &&
              serial[index].state.angular_velocities == scheduled->state.angular_velocities &&
              serial[index].state.time == scheduled->state.time,
              "serial and scheduled independent-strand results differ");
    }
  }
  auto malformed = inputs;
  malformed[1].external_force.clear();
  bool rejected = false;
  try {
    (void)dynamics::implicit_euler_batch(malformed, 0.004, true);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "malformed batch input was not rejected before execution");
}


void test_roundoff_residual_merit_fallback_matches_python_case() {
  constexpr std::size_t node_count = 33;
  constexpr double length = 0.8;
  constexpr double density = 1200.0;
  constexpr double radius = 0.004;
  constexpr double pi = 3.14159265358979323846;
  constexpr double dt = 1.0 / 240.0;
  const double area = pi * radius * radius;
  const double moment = pi * std::pow(radius, 4) / 4.0;
  const auto model = make_straight_rod(node_count, length);
  const auto mass = dynamics::lumped_mass_properties(
      model, density, area, {moment, moment});
  dynamics::RodDynamicState state;
  state.positions = model.rest_positions;
  state.rotations = model.rest_rotations;
  state.linear_velocities.resize(node_count);
  state.angular_velocities.resize(node_count);
  for (std::size_t node = 0; node < node_count; ++node) {
    const double normalized = static_cast<double>(node) /
                              static_cast<double>(node_count - 1);
    state.linear_velocities[node] = {
        0.08 * std::sin(pi * normalized), 0.0, 0.0};
  }
  state.linear_velocities[0] = {0.0, 0.0, 0.0};
  const auto force = dynamics::gravity_forces(mass, {0.0, -9.81, 0.0});
  dynamics::ImplicitEulerOptions options;
  options.max_iterations = 35;
  options.relative_tolerance = 2e-9;
  options.absolute_tolerance = 1e-14;
  options.mass_damping = 0.03;
  options.stiffness_damping = 0.001;
  options.fixed_nodes = {0};

  std::size_t fallback_count = 0;
  for (std::size_t step = 0; step < 8; ++step) {
    const auto result = dynamics::implicit_euler_step(
        model, state, mass, dt, force, options);
    if (!result.success) {
      std::cerr << "C++ reference fallback step=" << (step + 1)
                << " status=" << result.diagnostics.status
                << " residual=" << result.diagnostics.final_residual
                << " relative_residual=" << result.diagnostics.final_relative_residual
                << " linear_relative_residual="
                << result.diagnostics.maximum_linear_relative_residual
                << " line_search_trials=" << result.diagnostics.line_search_trials
                << " fallbacks="
                << result.diagnostics.roundoff_residual_fallback_count
                << " objective_ulp=" << result.diagnostics.last_objective_ulp
                << " objective_roundoff_estimate="
                << result.diagnostics.last_objective_roundoff_estimate
                << " predicted_reduction=" << result.diagnostics.last_predicted_reduction
                << " objective_difference=" << result.diagnostics.last_objective_difference
                << " objective_difference_error="
                << result.diagnostics.last_objective_difference_error
                << " candidate_residual="
                << result.diagnostics.last_candidate_residual_norm
                << " residual_merit_bound="
                << result.diagnostics.last_residual_merit_bound
                << " step_length=" << result.diagnostics.last_step_length
                << " directional_derivative="
                << result.diagnostics.last_directional_derivative << '\n';
      throw std::runtime_error(
          "C++ residual-merit fallback failed the Python reference case");
    }
    fallback_count += result.diagnostics.roundoff_residual_fallback_count;
    state = result.state;
  }
  require(std::abs(state.time - 8.0 * dt) < 1e-14,
          "C++ fallback reference case did not advance all frames");
  require(fallback_count >= 1,
          "C++ fallback did not activate on the precision-limited reference case");
}

void test_line_search_failure_and_non_finite_input() {
  const auto model = make_rod();
  const auto mass = make_mass(model.rest_positions.size());
  dynamics::RodDynamicState state;
  state.positions = model.rest_positions;
  state.rotations = model.rest_rotations;
  state.linear_velocities.resize(model.rest_positions.size());
  state.angular_velocities.resize(model.rest_positions.size());
  state.angular_velocities[1] = {100.0,0.0,0.0};
  const auto original = state;
  std::vector<Vec6> force(model.rest_positions.size());
  dynamics::ImplicitEulerOptions options;
  options.fixed_nodes = {0};
  options.rotation_chart_limit = 1e-4;
  options.max_line_search_iterations = 1;
  const auto failed = dynamics::implicit_euler_step(
      model, state, mass, 0.004, force, options);
  require(!failed.success && failed.diagnostics.status == "line_search_failed",
          "chart-boundary rejection did not produce a line-search failure");
  require(failed.state.positions == original.positions &&
          failed.state.rotations == original.rotations &&
          failed.state.angular_velocities == original.angular_velocities &&
          failed.state.time == original.time,
          "line-search failure did not roll back the complete state");

  auto invalid_state = original;
  invalid_state.positions[1][0] = std::numeric_limits<double>::quiet_NaN();
  bool rejected = false;
  try {
    (void)dynamics::implicit_euler_step(
        model, invalid_state, mass, 0.004, force, options);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "non-finite state input was not rejected");

  auto malformed_state = original;
  malformed_state.positions.pop_back();
  rejected = false;
  try {
    (void)dynamics::implicit_euler_step(
        model, malformed_state, mass, 0.004, force, options);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "malformed state dimensions were not rejected");

  auto malformed_model = model;
  malformed_model.rest_lengths.pop_back();
  rejected = false;
  try {
    (void)dynamics::implicit_euler_step(
        malformed_model, original, mass, 0.004, force, options);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "malformed rod dimensions were not rejected");
}

}  // namespace

int main() {
  try {
    test_newton_system_and_block_solve();
    test_fixed_node_separation_and_invalid_mass();
    test_step_commit_and_transactional_rollback();
    test_lumped_mass_gravity_and_uniform_translation();
    test_variable_density_mass_quadrature();
    test_batch_failure_isolation_and_parallel_parity();
    test_roundoff_residual_merit_fallback_matches_python_case();
    test_line_search_failure_and_non_finite_input();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "Implicit Cosserat Newton assembly tests passed.\n";
  return 0;
}
