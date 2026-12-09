#pragma once

#include "morphophysics/rod/cosserat_analytic.hpp"
#include "morphophysics/solvers/block_tridiagonal_ldlt.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace morphophysics::dynamics {
using rod::DiscreteCosseratRod;
using rod::Mat12;
using rod::Mat6;
using rod::Vec3;
using rod::Vec6;
using geometry::Mat3;

using Block6 = solvers::DenseBlock<6>;

struct RodMassProperties {
  std::vector<double> masses;
  std::vector<Mat3> body_rotational_inertia;

  void validate(std::size_t node_count) const {
    if (masses.size() != node_count || body_rotational_inertia.size() != node_count) {
      throw std::invalid_argument("mass properties must match the rod node count");
    }
    for (std::size_t node = 0; node < node_count; ++node) {
      if (!std::isfinite(masses[node]) || !(masses[node] > 0.0)) {
        throw std::invalid_argument("nodal masses must be finite and positive");
      }
      const auto& inertia = body_rotational_inertia[node];
      for (double value : inertia) {
        if (!std::isfinite(value)) throw std::invalid_argument("rotational inertia must be finite");
      }
      for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t col = row + 1; col < 3; ++col) {
          const double a = inertia[3 * row + col];
          const double b = inertia[3 * col + row];
          if (std::abs(a - b) > 1e-12 * std::max({1.0, std::abs(a), std::abs(b)})) {
            throw std::invalid_argument("rotational inertia must be symmetric");
          }
        }
      }
      const double l00 = inertia[0];
      if (!(l00 > 0.0)) throw std::invalid_argument("rotational inertia must be positive definite");
      const double l10 = inertia[3] / std::sqrt(l00);
      const double l20 = inertia[6] / std::sqrt(l00);
      const double d11 = inertia[4] - l10 * l10;
      if (!(d11 > 0.0) || !std::isfinite(d11)) {
        throw std::invalid_argument("rotational inertia must be positive definite");
      }
      const double l21 = (inertia[7] - l20 * l10) / std::sqrt(d11);
      const double d22 = inertia[8] - l20 * l20 - l21 * l21;
      if (!(d22 > 0.0) || !std::isfinite(d22)) {
        throw std::invalid_argument("rotational inertia must be positive definite");
      }
    }
  }
};

struct RodDynamicState {
  std::vector<Vec3> positions;
  std::vector<Mat3> rotations;
  std::vector<Vec3> linear_velocities;
  std::vector<Vec3> angular_velocities;
  double time = 0.0;
};

struct ImplicitEulerOptions {
  std::size_t max_iterations = 30;
  double relative_tolerance = 1e-9;
  double absolute_tolerance = 1e-11;
  double armijo = 1e-4;
  double backtracking = 0.5;
  std::size_t max_line_search_iterations = 24;
  double mass_damping = 0.0;
  double stiffness_damping = 0.0;
  double rotation_chart_limit = 3.14159265358979323846 - 1e-5;
  double rotation_length_scale = 0.0;
  std::vector<std::size_t> fixed_nodes;

  void validate() const {
    const double values[] = {relative_tolerance, absolute_tolerance, armijo,
                             backtracking, mass_damping, stiffness_damping,
                             rotation_chart_limit, rotation_length_scale};
    for (double value : values) {
      if (!std::isfinite(value)) throw std::invalid_argument("solver options must be finite");
    }
    if (relative_tolerance < 0.0 || absolute_tolerance < 0.0 ||
        !(armijo > 0.0 && armijo < 0.5) ||
        !(backtracking > 0.0 && backtracking < 1.0) ||
        mass_damping < 0.0 || stiffness_damping < 0.0 ||
        !(rotation_chart_limit > 0.0 && rotation_chart_limit < 3.14159265358979323846) ||
        rotation_length_scale < 0.0 || max_line_search_iterations == 0) {
      throw std::invalid_argument("invalid implicit-Euler solver options");
    }
    for (std::size_t i = 0; i < fixed_nodes.size(); ++i) {
      if (i > 0 && fixed_nodes[i] <= fixed_nodes[i - 1]) {
        throw std::invalid_argument("fixed nodes must be unique and sorted");
      }
    }
  }
};

struct ElasticBands {
  std::vector<Block6> diagonal;
  std::vector<Block6> lower;
  std::vector<Vec6> gradient;
};

struct StepTerms {
  std::vector<Block6> mass_diagonal;
  std::vector<Block6> system_diagonal;
  std::vector<Block6> system_lower;
  std::vector<Vec6> rhs_base;
  std::vector<Block6> damping_diagonal;
  std::vector<Block6> damping_lower;
};

struct NewtonSystem {
  std::vector<Block6> diagonal;
  std::vector<Block6> lower;
  std::vector<double> rhs;
  std::vector<double> residual;
  std::vector<std::size_t> free_nodes;
  Vec6 coordinate_scale{};
  double objective = 0.0;
  double scale = 0.0;
  double relative_residual = 0.0;
};

inline Block6 identity6() {
  Block6 result{};
  for (std::size_t i = 0; i < 6; ++i) result[6 * i + i] = 1.0;
  return result;
}

inline Block6 transpose6(const Block6& matrix) {
  Block6 result{};
  for (std::size_t row = 0; row < 6; ++row) {
    for (std::size_t col = 0; col < 6; ++col) {
      result[6 * row + col] = matrix[6 * col + row];
    }
  }
  return result;
}

inline Block6 multiply6(const Block6& a, const Block6& b) {
  Block6 result{};
  for (std::size_t row = 0; row < 6; ++row) {
    for (std::size_t col = 0; col < 6; ++col) {
      for (std::size_t k = 0; k < 6; ++k) {
        result[6 * row + col] += a[6 * row + k] * b[6 * k + col];
      }
    }
  }
  return result;
}

inline Block6 transform6(const Block6& map_left, const Block6& matrix,
                         const Block6& map_right) {
  return multiply6(multiply6(transpose6(map_left), matrix), map_right);
}

inline Vec6 multiply6(const Block6& matrix, const Vec6& vector) {
  Vec6 result{};
  for (std::size_t row = 0; row < 6; ++row) {
    for (std::size_t col = 0; col < 6; ++col) {
      result[row] += matrix[6 * row + col] * vector[col];
    }
  }
  return result;
}

inline void add_scaled(Block6& target, const Block6& source, double scale) {
  for (std::size_t i = 0; i < 36; ++i) target[i] += scale * source[i];
}

inline Vec6 pack_velocity(const RodDynamicState& state, std::size_t node) {
  return {state.linear_velocities[node][0], state.linear_velocities[node][1],
          state.linear_velocities[node][2], state.angular_velocities[node][0],
          state.angular_velocities[node][1], state.angular_velocities[node][2]};
}

inline void validate_state(const DiscreteCosseratRod& rod,
                           const RodDynamicState& state) {
  const std::size_t count = rod.rest_positions.size();
  if (state.positions.size() != count || state.rotations.size() != count ||
      state.linear_velocities.size() != count || state.angular_velocities.size() != count ||
      !std::isfinite(state.time)) {
    throw std::invalid_argument("dynamic state dimensions or time are invalid");
  }
  for (std::size_t node = 0; node < count; ++node) {
    for (double value : state.positions[node]) {
      if (!std::isfinite(value)) throw std::invalid_argument("positions must be finite");
    }
    for (double value : state.linear_velocities[node]) {
      if (!std::isfinite(value)) throw std::invalid_argument("linear velocities must be finite");
    }
    for (double value : state.angular_velocities[node]) {
      if (!std::isfinite(value)) throw std::invalid_argument("angular velocities must be finite");
    }
    if (!geometry::is_rotation(state.rotations[node])) {
      throw std::invalid_argument("state rotations must be proper rotations");
    }
  }
}

inline std::vector<Block6> mass_blocks(const RodDynamicState& state,
                                      const RodMassProperties& mass) {
  const std::size_t count = mass.masses.size();
  std::vector<Block6> result(count);
  for (std::size_t node = 0; node < count; ++node) {
    const Mat3 world_inertia = geometry::multiply(
        geometry::multiply(state.rotations[node], mass.body_rotational_inertia[node]),
        geometry::transpose(state.rotations[node]));
    for (std::size_t axis = 0; axis < 3; ++axis) {
      result[node][6 * axis + axis] = mass.masses[node];
      for (std::size_t col = 0; col < 3; ++col) {
        result[node][6 * (3 + axis) + 3 + col] = world_inertia[3 * axis + col];
      }
    }
  }
  return result;
}

inline std::vector<Block6> chart_maps(const std::vector<Vec6>& increment) {
  std::vector<Block6> result(increment.size(), identity6());
  for (std::size_t node = 0; node < increment.size(); ++node) {
    const Vec3 rotation_increment{increment[node][3], increment[node][4], increment[node][5]};
    const double angle = geometry::norm(rotation_increment);
    if (!std::isfinite(angle)) throw std::overflow_error("rotation increment norm overflowed");
    const Mat3 jacobian = geometry::left_jacobian_so3(rotation_increment);
    for (std::size_t row = 0; row < 3; ++row) {
      for (std::size_t col = 0; col < 3; ++col) {
        result[node][6 * (3 + row) + 3 + col] = jacobian[3 * row + col];
      }
    }
  }
  return result;
}

inline ElasticBands assemble_gauss_newton_bands(
    const DiscreteCosseratRod& model, const std::vector<Vec3>& positions,
    const std::vector<Mat3>& rotations, const std::vector<Vec6>& increment) {
  const auto gradient_world = rod::analytic_energy_gradient(model, positions, rotations);
  const auto elements = rod::gauss_newton_element_hessians(model, positions, rotations);
  if (increment.size() != model.rest_positions.size()) {
    throw std::invalid_argument("increment dimensions do not match rod");
  }
  const auto maps = chart_maps(increment);
  const std::size_t count = model.rest_positions.size();
  ElasticBands result;
  result.diagonal.resize(count);
  result.lower.resize(count - 1);
  result.gradient.resize(count);
  for (std::size_t node = 0; node < count; ++node) {
    Vec6 world_gradient = gradient_world.nodal[node];
    result.gradient[node] = multiply6(transpose6(maps[node]), world_gradient);
  }
  for (std::size_t edge = 0; edge < elements.elements.size(); ++edge) {
    const Mat12& element = elements.elements[edge];
    Block6 h00{}, h01{}, h10{}, h11{};
    for (std::size_t row = 0; row < 6; ++row) {
      for (std::size_t col = 0; col < 6; ++col) {
        h00[6 * row + col] = element[12 * row + col];
        h01[6 * row + col] = element[12 * row + 6 + col];
        h10[6 * row + col] = element[12 * (6 + row) + col];
        h11[6 * row + col] = element[12 * (6 + row) + 6 + col];
      }
    }
    add_scaled(result.diagonal[edge],
               transform6(maps[edge], h00, maps[edge]), 1.0);
    add_scaled(result.lower[edge],
               transform6(maps[edge + 1], h10, maps[edge]), 1.0);
    add_scaled(result.diagonal[edge + 1],
               transform6(maps[edge + 1], h11, maps[edge + 1]), 1.0);
  }
  return result;
}

inline StepTerms prepare_step_terms(
    const DiscreteCosseratRod& model, const RodDynamicState& state,
    const RodMassProperties& mass, double dt, const std::vector<Vec6>& force,
    const ImplicitEulerOptions& options) {
  const std::size_t count = model.rest_positions.size();
  if (force.size() != count) throw std::invalid_argument("external force dimensions do not match rod");
  std::vector<Vec6> zero(count);
  const ElasticBands stiffness = assemble_gauss_newton_bands(
      model, state.positions, state.rotations, zero);
  StepTerms result;
  result.mass_diagonal = mass_blocks(state, mass);
  result.system_diagonal.resize(count);
  result.system_lower.resize(count - 1);
  result.rhs_base.resize(count);
  result.damping_diagonal.resize(count);
  result.damping_lower.resize(count - 1);
  for (std::size_t node = 0; node < count; ++node) {
    result.system_diagonal[node] = result.mass_diagonal[node];
    for (double& value : result.system_diagonal[node]) value *= (1.0 + dt * options.mass_damping);
    add_scaled(result.system_diagonal[node], stiffness.diagonal[node],
               dt * options.stiffness_damping);
    result.damping_diagonal[node] = result.mass_diagonal[node];
    for (double& value : result.damping_diagonal[node]) value *= options.mass_damping;
    add_scaled(result.damping_diagonal[node], stiffness.diagonal[node],
               options.stiffness_damping);
    const Vec6 velocity = pack_velocity(state, node);
    Vec6 momentum = multiply6(result.mass_diagonal[node], velocity);
    for (std::size_t dof = 0; dof < 6; ++dof) {
      result.rhs_base[node][dof] = dt * momentum[dof] + dt * dt * force[node][dof];
    }
  }
  for (std::size_t edge = 0; edge + 1 < count; ++edge) {
    result.system_lower[edge] = stiffness.lower[edge];
    result.damping_lower[edge] = stiffness.lower[edge];
    for (double& value : result.system_lower[edge]) value *= dt * options.stiffness_damping;
    for (double& value : result.damping_lower[edge]) value *= options.stiffness_damping;
  }
  return result;
}

inline std::vector<std::size_t> free_node_indices(
    const ImplicitEulerOptions& options, std::size_t node_count) {
  std::vector<bool> fixed(node_count, false);
  for (std::size_t node : options.fixed_nodes) {
    if (node >= node_count) throw std::invalid_argument("fixed node index exceeds rod node count");
    fixed[node] = true;
  }
  std::vector<std::size_t> free;
  for (std::size_t node = 0; node < node_count; ++node) {
    if (!fixed[node]) free.push_back(node);
  }
  if (free.empty()) throw std::invalid_argument("at least one rod node must remain unconstrained");
  return free;
}

inline std::pair<std::vector<Block6>, std::vector<Block6>> restrict_path_bands(
    const std::vector<Block6>& diagonal, const std::vector<Block6>& lower,
    const std::vector<std::size_t>& free_nodes) {
  std::vector<Block6> reduced_diagonal(free_nodes.size());
  std::vector<Block6> reduced_lower(free_nodes.size() - 1);
  for (std::size_t i = 0; i < free_nodes.size(); ++i) {
    reduced_diagonal[i] = diagonal[free_nodes[i]];
    if (i > 0 && free_nodes[i] == free_nodes[i - 1] + 1) {
      reduced_lower[i - 1] = lower[free_nodes[i - 1]];
    }
  }
  return {std::move(reduced_diagonal), std::move(reduced_lower)};
}

inline std::vector<Vec6> block_tridiagonal_matvec(
    const std::vector<Block6>& diagonal, const std::vector<Block6>& lower,
    const std::vector<Vec6>& vector) {
  const std::size_t count = diagonal.size();
  if (count == 0 || lower.size() + 1 != count || vector.size() != count) {
    throw std::invalid_argument("incompatible block-tridiagonal matrix dimensions");
  }
  std::vector<Vec6> result(count);
  for (std::size_t node = 0; node < count; ++node) {
    result[node] = multiply6(diagonal[node], vector[node]);
    if (node > 0) {
      const Vec6 contribution = multiply6(transpose6(lower[node - 1]), vector[node - 1]);
      for (std::size_t dof = 0; dof < 6; ++dof) result[node][dof] += contribution[dof];
    }
    if (node + 1 < count) {
      const Vec6 contribution = multiply6(lower[node], vector[node + 1]);
      for (std::size_t dof = 0; dof < 6; ++dof) result[node][dof] += contribution[dof];
    }
  }
  return result;
}

inline double norm2(const std::vector<Vec6>& values) {
  long double sum = 0.0L;
  for (const auto& block : values) {
    for (double value : block) sum += static_cast<long double>(value) * value;
  }
  return std::sqrt(static_cast<double>(sum));
}

inline Vec6 coordinate_scale(const DiscreteCosseratRod& model,
                             const ImplicitEulerOptions& options) {
  double length = options.rotation_length_scale;
  if (length == 0.0) {
    for (double value : model.rest_lengths) length += value;
  }
  if (!std::isfinite(length) || !(length > 0.0)) {
    throw std::invalid_argument("rotation coordinate scale must be finite and positive");
  }
  return {1.0, 1.0, 1.0, 1.0 / length, 1.0 / length, 1.0 / length};
}

inline NewtonSystem assemble_newton_system(
    const DiscreteCosseratRod& model, const RodDynamicState& state,
    const std::vector<Vec6>& increment, double dt, const StepTerms& terms,
    const ImplicitEulerOptions& options, const std::vector<std::size_t>& free_nodes) {
  const std::size_t count = model.rest_positions.size();
  if (increment.size() != count) throw std::invalid_argument("increment dimensions do not match rod");
  std::vector<Vec3> positions(count);
  std::vector<Mat3> rotations(count);
  for (std::size_t node = 0; node < count; ++node) {
    const double angle = geometry::norm({increment[node][3], increment[node][4], increment[node][5]});
    if (!std::isfinite(angle) || angle >= options.rotation_chart_limit) {
      throw std::invalid_argument("rotation increment approaches the SO(3) chart boundary");
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
      positions[node][axis] = state.positions[node][axis] + increment[node][axis];
    }
    const Vec3 rotation_increment{increment[node][3], increment[node][4], increment[node][5]};
    rotations[node] = geometry::multiply(
        geometry::exp_so3(rotation_increment), state.rotations[node]);
  }
  const ElasticBands elastic = assemble_gauss_newton_bands(model, positions, rotations, increment);
  std::vector<Block6> full_diagonal = terms.system_diagonal;
  std::vector<Block6> full_lower = terms.system_lower;
  for (std::size_t node = 0; node < count; ++node) {
    add_scaled(full_diagonal[node], elastic.diagonal[node], dt * dt);
  }
  for (std::size_t edge = 0; edge + 1 < count; ++edge) {
    add_scaled(full_lower[edge], elastic.lower[edge], dt * dt);
  }
  const auto reduced_full = restrict_path_bands(full_diagonal, full_lower, free_nodes);
  const auto reduced_system = restrict_path_bands(
      terms.system_diagonal, terms.system_lower, free_nodes);
  std::vector<Vec6> reduced_increment(free_nodes.size());
  std::vector<Vec6> reduced_rhs(free_nodes.size());
  std::vector<Vec6> reduced_gradient(free_nodes.size());
  for (std::size_t i = 0; i < free_nodes.size(); ++i) {
    reduced_increment[i] = increment[free_nodes[i]];
    reduced_rhs[i] = terms.rhs_base[free_nodes[i]];
    reduced_gradient[i] = elastic.gradient[free_nodes[i]];
  }
  const auto inertial_product = block_tridiagonal_matvec(
      reduced_system.first, reduced_system.second, reduced_increment);
  std::vector<Vec6> residual_physical(free_nodes.size());
  for (std::size_t node = 0; node < free_nodes.size(); ++node) {
    for (std::size_t dof = 0; dof < 6; ++dof) {
      residual_physical[node][dof] =
          inertial_product[node][dof] - reduced_rhs[node][dof] +
          dt * dt * reduced_gradient[node][dof];
    }
  }
  const Vec6 scale = coordinate_scale(model, options);
  NewtonSystem result;
  result.free_nodes = free_nodes;
  result.coordinate_scale = scale;
  result.diagonal = reduced_full.first;
  result.lower = reduced_full.second;
  result.rhs.resize(free_nodes.size() * 6);
  result.residual.resize(free_nodes.size() * 6);
  std::vector<Vec6> scaled_rhs(free_nodes.size());
  std::vector<Vec6> scaled_gradient(free_nodes.size());
  std::vector<Vec6> scaled_inertial(free_nodes.size());
  for (std::size_t node = 0; node < free_nodes.size(); ++node) {
    for (std::size_t row = 0; row < 6; ++row) {
      result.residual[6 * node + row] = residual_physical[node][row] * scale[row];
      result.rhs[6 * node + row] = -result.residual[6 * node + row];
      scaled_rhs[node][row] = reduced_rhs[node][row] * scale[row];
      scaled_gradient[node][row] = reduced_gradient[node][row] * scale[row];
      scaled_inertial[node][row] = inertial_product[node][row] * scale[row];
    }
  }
  for (auto& block : result.diagonal) {
    for (std::size_t row = 0; row < 6; ++row) {
      for (std::size_t col = 0; col < 6; ++col) {
        block[6 * row + col] *= scale[row] * scale[col];
      }
    }
  }
  for (auto& block : result.lower) {
    for (std::size_t row = 0; row < 6; ++row) {
      for (std::size_t col = 0; col < 6; ++col) {
        block[6 * row + col] *= scale[row] * scale[col];
      }
    }
  }
  const double energy = rod::elastic_energy(model, positions, rotations);
  for (std::size_t node = 0; node < free_nodes.size(); ++node) {
    const Vec6 inertial = multiply6(reduced_system.first[node], reduced_increment[node]);
    for (std::size_t dof = 0; dof < 6; ++dof) {
      result.objective += 0.5 * reduced_increment[node][dof] * inertial[dof] -
                          reduced_increment[node][dof] * reduced_rhs[node][dof];
    }
  }
  for (std::size_t edge = 0; edge + 1 < free_nodes.size(); ++edge) {
    const std::size_t left = free_nodes[edge];
    if (free_nodes[edge + 1] == left + 1) {
      const Vec6 product = multiply6(reduced_system.second[edge], reduced_increment[edge]);
      for (std::size_t dof = 0; dof < 6; ++dof) {
        result.objective += reduced_increment[edge + 1][dof] * product[dof];
      }
    }
  }
  result.objective += dt * dt * energy;
  result.scale = std::max({norm2(scaled_rhs), dt * dt * norm2(scaled_gradient),
                           norm2(scaled_inertial), std::numeric_limits<double>::min()});
  const double residual_norm = [&]() {
    long double sum = 0.0L;
    for (double value : result.residual) sum += static_cast<long double>(value) * value;
    return std::sqrt(static_cast<double>(sum));
  }();
  result.relative_residual = residual_norm / result.scale;
  if (!std::isfinite(result.objective) || !std::isfinite(result.scale) ||
      !std::isfinite(result.relative_residual)) {
    throw std::overflow_error("Newton system diagnostics became non-finite");
  }
  return result;
}

inline NewtonSystem assemble_implicit_euler_newton_system(
    const DiscreteCosseratRod& model, const RodDynamicState& state,
    const RodMassProperties& mass, double dt, const std::vector<Vec6>& external_force,
    const ImplicitEulerOptions& options, const std::vector<Vec6>& increment) {
  model.validate();
  validate_state(model, state);
  mass.validate(state.positions.size());
  options.validate();
  if (!std::isfinite(dt) || !(dt > 0.0)) throw std::invalid_argument("dt must be finite and positive");
  if (external_force.size() != state.positions.size()) {
    throw std::invalid_argument("external force dimensions do not match rod");
  }
  const auto free_nodes = free_node_indices(options, state.positions.size());
  for (std::size_t node : options.fixed_nodes) {
    const Vec6 velocity = pack_velocity(state, node);
    for (double value : velocity) {
      if (std::abs(value) > 1e-12) {
        throw std::invalid_argument("fixed-node velocities must be zero");
      }
    }
    for (double value : increment[node]) {
      if (std::abs(value) > 1e-14) {
        throw std::invalid_argument("fixed-node increments must be zero");
      }
    }
  }
  for (const auto& force : external_force) {
    for (double value : force) {
      if (!std::isfinite(value)) throw std::invalid_argument("external forces must be finite");
    }
  }
  const StepTerms terms = prepare_step_terms(model, state, mass, dt, external_force, options);
  return assemble_newton_system(model, state, increment, dt, terms, options, free_nodes);
}
}  // namespace morphophysics::dynamics
