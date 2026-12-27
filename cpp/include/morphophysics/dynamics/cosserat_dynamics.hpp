#pragma once

#include "morphophysics/rod/cosserat_analytic.hpp"
#include "morphophysics/solvers/block_tridiagonal_ldlt.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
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

inline RodMassProperties lumped_mass_properties(
    const DiscreteCosseratRod& model, double density, double cross_section_area,
    const std::array<double, 2>& second_moments) {
  model.validate();
  if (!std::isfinite(density) || !(density > 0.0) ||
      !std::isfinite(cross_section_area) || !(cross_section_area > 0.0)) {
    throw std::invalid_argument("density and cross-sectional area must be finite and positive");
  }
  for (double moment : second_moments) {
    if (!std::isfinite(moment) || !(moment > 0.0)) {
      throw std::invalid_argument("principal area moments must be finite and positive");
    }
  }
  const std::size_t count = model.rest_positions.size();
  std::vector<double> dual_lengths(count, 0.0);
  for (std::size_t edge = 0; edge + 1 < count; ++edge) {
    dual_lengths[edge] += 0.5 * model.rest_lengths[edge];
    dual_lengths[edge + 1] += 0.5 * model.rest_lengths[edge];
  }
  RodMassProperties result;
  result.masses.resize(count);
  result.body_rotational_inertia.resize(count);
  for (std::size_t node = 0; node < count; ++node) {
    result.masses[node] = density * cross_section_area * dual_lengths[node];
    const double scale = density * dual_lengths[node];
    result.body_rotational_inertia[node] = {
        scale * second_moments[0], 0.0, 0.0,
        0.0, scale * second_moments[1], 0.0,
        0.0, 0.0, scale * (second_moments[0] + second_moments[1])};
  }
  result.validate(count);
  return result;
}

inline RodMassProperties lumped_mass_properties_variable_density(
    const DiscreteCosseratRod& model, const std::vector<double>& nodal_density,
    double cross_section_area, const std::array<double, 2>& second_moments) {
  model.validate();
  const std::size_t count = model.rest_positions.size();
  if (nodal_density.size() != count) {
    throw std::invalid_argument("nodal density must have one value per rod node");
  }
  if (!std::isfinite(cross_section_area) || !(cross_section_area > 0.0)) {
    throw std::invalid_argument("cross-sectional area must be finite and positive");
  }
  for (double density : nodal_density) {
    if (!std::isfinite(density) || !(density > 0.0)) {
      throw std::invalid_argument("nodal density must be finite and positive");
    }
  }
  for (double moment : second_moments) {
    if (!std::isfinite(moment) || !(moment > 0.0)) {
      throw std::invalid_argument("principal area moments must be finite and positive");
    }
  }

  RodMassProperties result;
  result.masses.assign(count, 0.0);
  result.body_rotational_inertia.assign(count, std::array<double, 9>{});
  for (std::size_t edge = 0; edge + 1 < count; ++edge) {
    const double length = model.rest_lengths[edge];
    const double rho_left = nodal_density[edge];
    const double rho_right = nodal_density[edge + 1];
    const double left_weight = length * (rho_left / 3.0 + rho_right / 6.0);
    const double right_weight = length * (rho_left / 6.0 + rho_right / 3.0);
    result.masses[edge] += cross_section_area * left_weight;
    result.masses[edge + 1] += cross_section_area * right_weight;
    const double left_moments[3] = {
        second_moments[0] * left_weight,
        second_moments[1] * left_weight,
        (second_moments[0] + second_moments[1]) * left_weight};
    const double right_moments[3] = {
        second_moments[0] * right_weight,
        second_moments[1] * right_weight,
        (second_moments[0] + second_moments[1]) * right_weight};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      result.body_rotational_inertia[edge][3 * axis + axis] += left_moments[axis];
      result.body_rotational_inertia[edge + 1][3 * axis + axis] += right_moments[axis];
    }
  }
  result.validate(count);
  return result;
}

inline std::vector<Vec6> gravity_forces(
    const RodMassProperties& mass, const Vec3& gravity) {
  mass.validate(mass.masses.size());
  for (double value : gravity) {
    if (!std::isfinite(value)) throw std::invalid_argument("gravity must be finite");
  }
  std::vector<Vec6> result(mass.masses.size());
  for (std::size_t node = 0; node < mass.masses.size(); ++node) {
    for (std::size_t axis = 0; axis < 3; ++axis) {
      result[node][axis] = mass.masses[node] * gravity[axis];
    }
  }
  return result;
}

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
  std::optional<double> rotation_length_scale;
  std::vector<std::size_t> fixed_nodes;

  void validate() const {
    const double values[] = {relative_tolerance, absolute_tolerance, armijo,
                             backtracking, mass_damping, stiffness_damping,
                             rotation_chart_limit};
    for (double value : values) {
      if (!std::isfinite(value)) throw std::invalid_argument("solver options must be finite");
    }
    if (relative_tolerance < 0.0 || absolute_tolerance < 0.0 ||
        !(armijo > 0.0 && armijo < 0.5) ||
        !(backtracking > 0.0 && backtracking < 1.0) ||
        mass_damping < 0.0 || stiffness_damping < 0.0 ||
        !(rotation_chart_limit > 0.0 && rotation_chart_limit < 3.14159265358979323846) ||
        (rotation_length_scale.has_value() &&
         (!std::isfinite(*rotation_length_scale) || *rotation_length_scale <= 0.0)) ||
        max_line_search_iterations == 0) {
      throw std::invalid_argument("invalid implicit-Euler solver options");
    }
    std::vector<std::size_t> sorted_fixed = fixed_nodes;
    std::sort(sorted_fixed.begin(), sorted_fixed.end());
    if (std::adjacent_find(sorted_fixed.begin(), sorted_fixed.end()) != sorted_fixed.end()) {
      throw std::invalid_argument("fixed nodes must not contain duplicates");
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
  double objective_roundoff_estimate = 0.0;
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
      const Vec6 contribution = multiply6(lower[node - 1], vector[node - 1]);
      for (std::size_t dof = 0; dof < 6; ++dof) result[node][dof] += contribution[dof];
    }
    if (node + 1 < count) {
      const Vec6 contribution = multiply6(transpose6(lower[node]), vector[node + 1]);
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
  double length = options.rotation_length_scale.value_or(0.0);
  if (!options.rotation_length_scale.has_value()) {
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
  double objective_component_abs_sum = 0.0;
  for (std::size_t node = 0; node < free_nodes.size(); ++node) {
    const Vec6 inertial = multiply6(reduced_system.first[node], reduced_increment[node]);
    for (std::size_t dof = 0; dof < 6; ++dof) {
      const double inertial_term =
          0.5 * reduced_increment[node][dof] * inertial[dof];
      const double rhs_term =
          -reduced_increment[node][dof] * reduced_rhs[node][dof];
      result.objective += inertial_term + rhs_term;
      objective_component_abs_sum += std::abs(inertial_term) + std::abs(rhs_term);
    }
  }
  for (std::size_t edge = 0; edge + 1 < free_nodes.size(); ++edge) {
    const std::size_t left = free_nodes[edge];
    if (free_nodes[edge + 1] == left + 1) {
      const Vec6 product_left = multiply6(
          reduced_system.second[edge], reduced_increment[edge]);
      const Vec6 product_right = multiply6(
          transpose6(reduced_system.second[edge]), reduced_increment[edge + 1]);
      for (std::size_t dof = 0; dof < 6; ++dof) {
        const double coupling_term =
            reduced_increment[edge + 1][dof] * product_left[dof];
        result.objective += coupling_term;
        objective_component_abs_sum +=
            0.5 * std::abs(reduced_increment[edge][dof] * product_right[dof]) +
            0.5 * std::abs(coupling_term);
      }
    }
  }
  const double elastic_term = dt * dt * energy;
  result.objective += elastic_term;
  objective_component_abs_sum += std::abs(elastic_term);
  const std::size_t operation_count =
      2 * reduced_increment.size() * 6 + 128 * model.rest_lengths.size() + 3;
  const double operation_error =
      static_cast<double>(operation_count) * std::numeric_limits<double>::epsilon();
  if (operation_error < 1.0) {
    result.objective_roundoff_estimate =
        operation_error / (1.0 - operation_error) * objective_component_abs_sum;
  } else {
    result.objective_roundoff_estimate = std::numeric_limits<double>::infinity();
  }
  result.scale = std::max({norm2(scaled_rhs), dt * dt * norm2(scaled_gradient),
                           norm2(scaled_inertial), std::numeric_limits<double>::min()});
  const double residual_norm = [&]() {
    long double sum = 0.0L;
    for (double value : result.residual) sum += static_cast<long double>(value) * value;
    return std::sqrt(static_cast<double>(sum));
  }();
  result.relative_residual = residual_norm / result.scale;
  if (!std::isfinite(result.objective) ||
      !std::isfinite(result.objective_roundoff_estimate) ||
      !std::isfinite(result.scale) || !std::isfinite(result.relative_residual)) {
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


struct StepDiagnostics {
  std::string status;
  std::size_t iterations = 0;
  double initial_residual = 0.0;
  double final_residual = 0.0;
  double final_relative_residual = 0.0;
  double maximum_linear_relative_residual = 0.0;
  std::size_t line_search_trials = 0;
  double elastic_energy_before = 0.0;
  double elastic_energy_after = 0.0;
  double kinetic_energy_before = 0.0;
  double kinetic_energy_after = 0.0;
  double damping_dissipation_estimate = 0.0;
  double external_work_estimate = 0.0;
  double mechanical_energy_change = 0.0;
  double assembly_time_seconds = 0.0;
  double factorization_time_seconds = 0.0;
  double linear_solve_time_seconds = 0.0;
  double line_search_time_seconds = 0.0;
  double total_time_seconds = 0.0;
  std::size_t roundoff_residual_fallback_count = 0;
  double last_objective_ulp = 0.0;
  double last_predicted_reduction = 0.0;
  double last_objective_difference = 0.0;
  double last_objective_difference_error = 0.0;
  double last_candidate_residual_norm = 0.0;
  double last_residual_merit_bound = 0.0;
  double last_step_length = 0.0;
  double last_directional_derivative = 0.0;
  double last_objective_roundoff_estimate = 0.0;
};

struct RodStepResult {
  bool success = false;
  RodDynamicState state;
  StepDiagnostics diagnostics;
};

inline double dot6(const Vec6& a, const Vec6& b) {
  double result = 0.0;
  for (std::size_t i = 0; i < 6; ++i) result += a[i] * b[i];
  return result;
}

inline double vector_norm(const std::vector<double>& values) {
  long double squared = 0.0L;
  for (double value : values) squared += static_cast<long double>(value) * value;
  return std::sqrt(static_cast<double>(squared));
}

inline std::vector<Vec6> unpack_vector(const std::vector<double>& values) {
  if (values.empty() || values.size() % 6 != 0) {
    throw std::invalid_argument("flat generalized vector must contain complete 6-DOF blocks");
  }
  std::vector<Vec6> result(values.size() / 6);
  for (std::size_t node = 0; node < result.size(); ++node) {
    for (std::size_t dof = 0; dof < 6; ++dof) {
      result[node][dof] = values[6 * node + dof];
    }
  }
  return result;
}

inline double kinetic_energy(const RodDynamicState& state,
                             const RodMassProperties& mass) {
  double energy = 0.0;
  for (std::size_t node = 0; node < state.positions.size(); ++node) {
    const Mat3 world_inertia = geometry::multiply(
        geometry::multiply(state.rotations[node], mass.body_rotational_inertia[node]),
        geometry::transpose(state.rotations[node]));
    const Vec3 angular_momentum = rod::multiply(world_inertia, state.angular_velocities[node]);
    const double linear_squared =
        state.linear_velocities[node][0] * state.linear_velocities[node][0] +
        state.linear_velocities[node][1] * state.linear_velocities[node][1] +
        state.linear_velocities[node][2] * state.linear_velocities[node][2];
    const double rotational = state.angular_velocities[node][0] * angular_momentum[0] +
                              state.angular_velocities[node][1] * angular_momentum[1] +
                              state.angular_velocities[node][2] * angular_momentum[2];
    energy += 0.5 * (mass.masses[node] * linear_squared + rotational);
  }
  if (!std::isfinite(energy)) throw std::overflow_error("kinetic energy became non-finite");
  return energy;
}

inline void configuration_from_increment(
    const DiscreteCosseratRod& model, const RodDynamicState& state,
    const std::vector<Vec6>& increment, double chart_limit,
    std::vector<Vec3>& positions, std::vector<Mat3>& rotations) {
  const std::size_t count = model.rest_positions.size();
  if (increment.size() != count) {
    throw std::invalid_argument("increment dimensions do not match rod");
  }
  positions.resize(count);
  rotations.resize(count);
  for (std::size_t node = 0; node < count; ++node) {
    const Vec3 rotation_increment{increment[node][3], increment[node][4], increment[node][5]};
    const double angle = geometry::norm(rotation_increment);
    if (!std::isfinite(angle) || angle >= chart_limit) {
      throw std::invalid_argument("rotation increment approaches the SO(3) chart boundary");
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
      if (!std::isfinite(increment[node][axis])) {
        throw std::invalid_argument("translation increment must be finite");
      }
      positions[node][axis] = state.positions[node][axis] + increment[node][axis];
    }
    rotations[node] = geometry::multiply(
        geometry::exp_so3(rotation_increment), state.rotations[node]);
  }
  (void)rod::segment_strains(model, positions, rotations);
}

inline double objective_value(
    const DiscreteCosseratRod& model, const RodDynamicState& state,
    const std::vector<Vec6>& increment, const StepTerms& terms, double dt,
    double chart_limit) {
  std::vector<Vec3> positions;
  std::vector<Mat3> rotations;
  configuration_from_increment(model, state, increment, chart_limit, positions, rotations);
  const auto inertial = block_tridiagonal_matvec(
      terms.system_diagonal, terms.system_lower, increment);
  double objective = dt * dt * rod::elastic_energy(model, positions, rotations);
  for (std::size_t node = 0; node < increment.size(); ++node) {
    objective += 0.5 * dot6(increment[node], inertial[node]) -
                 dot6(increment[node], terms.rhs_base[node]);
  }
  if (!std::isfinite(objective)) throw std::overflow_error("Newton objective became non-finite");
  return objective;
}

inline StepDiagnostics failed_diagnostics(
    const std::string& status, std::size_t iterations,
    double initial_residual, double final_residual, double final_relative_residual,
    double maximum_linear_relative_residual, std::size_t line_search_trials,
    double elastic_energy, double kinetic, double assembly_time = 0.0,
    double factorization_time = 0.0, double linear_solve_time = 0.0,
    double line_search_time = 0.0, double total_time = 0.0,
    std::size_t roundoff_residual_fallback_count = 0,
    double last_objective_ulp = 0.0, double last_predicted_reduction = 0.0,
    double last_objective_difference = 0.0,
    double last_objective_difference_error = 0.0,
    double last_candidate_residual_norm = 0.0,
    double last_residual_merit_bound = 0.0,
    double last_step_length = 0.0,
    double last_directional_derivative = 0.0,
    double last_objective_roundoff_estimate = 0.0) {
  const double infinity = std::numeric_limits<double>::infinity();
  return {status, iterations,
          std::isnan(initial_residual) ? infinity : initial_residual,
          std::isnan(final_residual) ? infinity : final_residual,
          std::isnan(final_relative_residual) ? infinity : final_relative_residual,
          maximum_linear_relative_residual, line_search_trials,
          elastic_energy, elastic_energy, kinetic, kinetic, 0.0, 0.0, 0.0,
          assembly_time, factorization_time, linear_solve_time,
          line_search_time, total_time, roundoff_residual_fallback_count,
          last_objective_ulp, last_predicted_reduction, last_objective_difference,
          last_objective_difference_error, last_candidate_residual_norm,
          last_residual_merit_bound, last_step_length, last_directional_derivative,
          last_objective_roundoff_estimate};
}

inline RodStepResult implicit_euler_step(
    const DiscreteCosseratRod& model, const RodDynamicState& state,
    const RodMassProperties& mass, double dt, const std::vector<Vec6>& external_force,
    const ImplicitEulerOptions& options = {}) {
  const auto step_start = std::chrono::steady_clock::now();
  model.validate();
  validate_state(model, state);
  mass.validate(state.positions.size());
  options.validate();
  if (!std::isfinite(dt) || !(dt > 0.0)) {
    throw std::invalid_argument("dt must be finite and positive");
  }
  if (external_force.size() != state.positions.size()) {
    throw std::invalid_argument("external force dimensions do not match rod");
  }
  for (const auto& force : external_force) {
    for (double value : force) {
      if (!std::isfinite(value)) throw std::invalid_argument("external forces must be finite");
    }
  }
  const auto free_nodes = free_node_indices(options, state.positions.size());
  for (std::size_t node : options.fixed_nodes) {
    const Vec6 velocity = pack_velocity(state, node);
    for (double value : velocity) {
      if (std::abs(value) > 1e-12) {
        throw std::invalid_argument("fixed-node velocities must be zero");
      }
    }
  }

  double assembly_time = 0.0;
  double factorization_time = 0.0;
  double linear_solve_time = 0.0;
  double line_search_time = 0.0;
  const double energy_before = rod::elastic_energy(model, state.positions, state.rotations);
  const double kinetic_before = kinetic_energy(state, mass);
  const auto preparation_start = std::chrono::steady_clock::now();
  const StepTerms terms = prepare_step_terms(model, state, mass, dt, external_force, options);
  assembly_time += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - preparation_start).count();
  std::vector<Vec6> increment(state.positions.size());
  double initial_residual = std::numeric_limits<double>::quiet_NaN();
  double final_residual = std::numeric_limits<double>::quiet_NaN();
  double final_relative = std::numeric_limits<double>::quiet_NaN();
  double maximum_linear_relative_residual = 0.0;
  std::size_t line_search_trials = 0;
  std::size_t roundoff_residual_fallback_count = 0;
  double last_objective_ulp = 0.0;
  double last_predicted_reduction = 0.0;
  double last_objective_difference = 0.0;
  double last_objective_difference_error = 0.0;
  double last_candidate_residual_norm = 0.0;
  double last_residual_merit_bound = 0.0;
  double last_step_length = 0.0;
  double last_directional_derivative = 0.0;
  double last_objective_roundoff_estimate = 0.0;
  std::size_t iterations = 0;
  std::string status = "nonlinear_iteration_limit";

  for (std::size_t iteration = 0; iteration <= options.max_iterations; ++iteration) {
    NewtonSystem system;
    const auto assembly_start = std::chrono::steady_clock::now();
    try {
      system = assemble_newton_system(
          model, state, increment, dt, terms, options, free_nodes);
      assembly_time += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - assembly_start).count();
    } catch (const std::exception& error) {
      assembly_time += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - assembly_start).count();
      status = std::string("assembly_failed: ") + error.what();
      break;
    }
    const double residual_norm = vector_norm(system.residual);
    const double tolerance = options.absolute_tolerance +
                             options.relative_tolerance * system.scale;
    if (std::isnan(initial_residual)) initial_residual = residual_norm;
    final_residual = residual_norm;
    final_relative = system.relative_residual;
    if (residual_norm <= tolerance) {
      status = "converged";
      iterations = iteration;
      break;
    }
    if (iteration == options.max_iterations) {
      status = "nonlinear_iteration_limit";
      iterations = iteration;
      break;
    }

    std::vector<double> scaled_solution;
    double linear_relative_residual = std::numeric_limits<double>::quiet_NaN();
    const auto factorization_start = std::chrono::steady_clock::now();
    bool factorization_completed = false;
    try {
      const auto factor = solvers::factor_block_tridiagonal_ldlt<6>(
          system.diagonal, system.lower);
      factorization_time += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - factorization_start).count();
      factorization_completed = true;
      const auto solve_start = std::chrono::steady_clock::now();
      try {
        scaled_solution = factor.solve(system.rhs);
        const auto shaped_solution = unpack_vector(scaled_solution);
        const auto applied = block_tridiagonal_matvec(
            system.diagonal, system.lower, shaped_solution);
        std::vector<double> true_residual(scaled_solution.size());
        std::vector<double> rhs_blocks(scaled_solution.size());
        for (std::size_t node = 0; node < applied.size(); ++node) {
          for (std::size_t dof = 0; dof < 6; ++dof) {
            const std::size_t index = 6 * node + dof;
            true_residual[index] = applied[node][dof] - system.rhs[index];
            rhs_blocks[index] = system.rhs[index];
          }
        }
        const double denominator = std::max(
            vector_norm(rhs_blocks), std::numeric_limits<double>::min());
        linear_relative_residual = vector_norm(true_residual) / denominator;
      } catch (...) {
        linear_solve_time += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - solve_start).count();
        throw;
      }
      linear_solve_time += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - solve_start).count();
    } catch (const std::exception& error) {
      if (!factorization_completed) {
        factorization_time += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - factorization_start).count();
      }
      status = std::string("linear_solve_failed: ") + error.what();
      iterations = iteration;
      break;
    }
    if (!std::isfinite(linear_relative_residual)) {
      status = "linear_true_residual_non_finite";
      iterations = iteration;
      break;
    }
    maximum_linear_relative_residual =
        std::max(maximum_linear_relative_residual, linear_relative_residual);
    if (linear_relative_residual > 5e-9) {
      status = "linear_true_residual_failed";
      iterations = iteration;
      break;
    }

    std::vector<Vec6> direction(increment.size());
    double directional_derivative = 0.0;
    for (std::size_t free_index = 0; free_index < free_nodes.size(); ++free_index) {
      const std::size_t node = free_nodes[free_index];
      for (std::size_t dof = 0; dof < 6; ++dof) {
        const double scaled = scaled_solution[6 * free_index + dof];
        direction[node][dof] = scaled * system.coordinate_scale[dof];
        directional_derivative +=
            system.residual[6 * free_index + dof] * scaled;
      }
    }
    if (!std::isfinite(directional_derivative) || !(directional_derivative < 0.0)) {
      status = "non_descent_newton_direction";
      iterations = iteration;
      break;
    }

    bool accepted = false;
    double step_length = 1.0;
    const double objective_magnitude = std::abs(system.objective);
    const double objective_ulp =
        std::nextafter(objective_magnitude, std::numeric_limits<double>::infinity()) -
        objective_magnitude;
    const auto line_search_start = std::chrono::steady_clock::now();
    for (std::size_t trial = 0; trial < options.max_line_search_iterations; ++trial) {
      ++line_search_trials;
      std::vector<Vec6> candidate(increment.size());
      for (std::size_t node = 0; node < increment.size(); ++node) {
        for (std::size_t dof = 0; dof < 6; ++dof) {
          candidate[node][dof] = increment[node][dof] + step_length * direction[node][dof];
        }
      }
      double candidate_objective = std::numeric_limits<double>::infinity();
      try {
        candidate_objective = objective_value(
            model, state, candidate, terms, dt, options.rotation_chart_limit);
      } catch (const std::exception&) {
        candidate_objective = std::numeric_limits<double>::infinity();
      }
      const double armijo_bound = system.objective +
          options.armijo * step_length * directional_derivative;
      if (std::isfinite(candidate_objective) && candidate_objective <= armijo_bound) {
        increment = std::move(candidate);
        accepted = true;
        break;
      }
      if (trial == 0) {
        last_objective_ulp = objective_ulp;
        last_predicted_reduction = -step_length * directional_derivative;
        last_step_length = step_length;
        last_directional_derivative = directional_derivative;
        last_objective_roundoff_estimate = system.objective_roundoff_estimate;
        last_objective_difference = system.objective - candidate_objective;
        last_residual_merit_bound =
            (1.0 - options.armijo * step_length) * residual_norm;
      }
      if (trial == 0 &&
          last_predicted_reduction < system.objective_roundoff_estimate) {
        try {
          const NewtonSystem candidate_system = assemble_newton_system(
              model, state, candidate, dt, terms, options, free_nodes);
          const double candidate_residual_norm = vector_norm(candidate_system.residual);
          const double objective_difference =
              system.objective - candidate_system.objective;
          const double objective_difference_error =
              system.objective_roundoff_estimate +
              candidate_system.objective_roundoff_estimate;
          const double residual_merit_bound =
              (1.0 - options.armijo * step_length) * residual_norm;
          last_objective_difference = objective_difference;
          last_objective_difference_error = objective_difference_error;
          last_candidate_residual_norm = candidate_residual_norm;
          last_residual_merit_bound = residual_merit_bound;
          if (std::abs(objective_difference) <= objective_difference_error &&
              candidate_residual_norm <= residual_merit_bound) {
            increment = std::move(candidate);
            accepted = true;
            ++roundoff_residual_fallback_count;
            break;
          }
        } catch (const std::exception&) {
        }
      }
      step_length *= options.backtracking;
    }
    line_search_time += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - line_search_start).count();
    if (!accepted) {
      status = "line_search_failed";
      iterations = iteration;
      break;
    }
    iterations = iteration + 1;
  }

  if (status != "converged") {
    RodStepResult result;
    result.state = state;
    result.diagnostics = failed_diagnostics(
        status, iterations, initial_residual, final_residual, final_relative,
        maximum_linear_relative_residual, line_search_trials, energy_before, kinetic_before,
        assembly_time, factorization_time, linear_solve_time, line_search_time,
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - step_start).count(),
        roundoff_residual_fallback_count, last_objective_ulp,
        last_predicted_reduction, last_objective_difference,
        last_objective_difference_error, last_candidate_residual_norm,
        last_residual_merit_bound, last_step_length, last_directional_derivative,
        last_objective_roundoff_estimate);
    return result;
  }

  try {
    RodDynamicState updated = state;
    configuration_from_increment(
        model, state, increment, options.rotation_chart_limit,
        updated.positions, updated.rotations);
    for (std::size_t node = 0; node < increment.size(); ++node) {
      for (std::size_t axis = 0; axis < 3; ++axis) {
        updated.linear_velocities[node][axis] = increment[node][axis] / dt;
        updated.angular_velocities[node][axis] = increment[node][3 + axis] / dt;
      }
    }
    updated.time = state.time + dt;
    validate_state(model, updated);
    const double energy_after = rod::elastic_energy(model, updated.positions, updated.rotations);
    const double kinetic_after = kinetic_energy(updated, mass);
    std::vector<Vec6> velocity(increment.size());
    for (std::size_t node = 0; node < increment.size(); ++node) {
      velocity[node] = pack_velocity(updated, node);
    }
    const auto damping_action = block_tridiagonal_matvec(
        terms.damping_diagonal, terms.damping_lower, velocity);
    double damping_dissipation = 0.0;
    double external_work = 0.0;
    for (std::size_t node = 0; node < increment.size(); ++node) {
      damping_dissipation += dt * dot6(velocity[node], damping_action[node]);
      external_work += dot6(external_force[node], increment[node]);
    }
    if (!std::isfinite(energy_after) || !std::isfinite(kinetic_after) ||
        !std::isfinite(damping_dissipation) || damping_dissipation < -1e-10 ||
        !std::isfinite(external_work)) {
      throw std::overflow_error("non-finite or non-dissipative step diagnostic");
    }
    const double mechanical_change =
        (energy_after + kinetic_after) - (energy_before + kinetic_before);
    RodStepResult result;
    result.success = true;
    result.state = std::move(updated);
    result.diagnostics = {
        "converged", iterations, initial_residual, final_residual, final_relative,
        maximum_linear_relative_residual, line_search_trials, energy_before,
        energy_after, kinetic_before, kinetic_after, std::max(0.0, damping_dissipation),
        external_work, mechanical_change, assembly_time, factorization_time,
        linear_solve_time, line_search_time,
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - step_start).count(),
        roundoff_residual_fallback_count};
    return result;
  } catch (const std::exception& error) {
    RodStepResult result;
    result.state = state;
    result.diagnostics = failed_diagnostics(
        std::string("commit_failed: ") + error.what(), iterations, initial_residual,
        final_residual, final_relative, maximum_linear_relative_residual,
        line_search_trials, energy_before, kinetic_before, 0.0, 0.0, 0.0,
        0.0, 0.0, roundoff_residual_fallback_count);
    return result;
  }
}




struct RodBatchInput {
  DiscreteCosseratRod model;
  RodDynamicState state;
  RodMassProperties mass;
  std::vector<Vec6> external_force;
  ImplicitEulerOptions options;
};

inline std::vector<RodStepResult> implicit_euler_batch(
    const std::vector<RodBatchInput>& inputs, double dt, bool parallel = false,
    bool dynamic_schedule = false) {
  if (!std::isfinite(dt) || !(dt > 0.0)) {
    throw std::invalid_argument("batch dt must be finite and positive");
  }
  std::vector<std::string> validation_errors(inputs.size());
  const auto validate_input = [&](std::size_t index) {
    const auto& input = inputs[index];
    try {
      input.model.validate();
      validate_state(input.model, input.state);
      (void)rod::segment_strains(
          input.model, input.state.positions, input.state.rotations);
      input.mass.validate(input.state.positions.size());
      input.options.validate();
      if (input.external_force.size() != input.state.positions.size()) {
        throw std::invalid_argument("external force dimensions do not match rod");
      }
      for (const auto& force : input.external_force) {
        for (double value : force) {
          if (!std::isfinite(value)) {
            throw std::invalid_argument("external forces must be finite");
          }
        }
      }
      for (std::size_t node : input.options.fixed_nodes) {
        if (node >= input.state.positions.size()) {
          throw std::invalid_argument("fixed node index exceeds rod node count");
        }
        const Vec6 velocity = pack_velocity(input.state, node);
        for (double value : velocity) {
          if (std::abs(value) > 1e-12) {
            throw std::invalid_argument("fixed-node velocities must be zero");
          }
        }
      }
    } catch (const std::exception& error) {
      validation_errors[index] = error.what();
    }
  };
  if (parallel && dynamic_schedule) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (std::ptrdiff_t index = 0;
         index < static_cast<std::ptrdiff_t>(inputs.size()); ++index) {
      validate_input(static_cast<std::size_t>(index));
    }
  } else {
#ifdef _OPENMP
#pragma omp parallel for if(parallel) schedule(static)
#else
    (void)parallel;
    (void)dynamic_schedule;
#endif
    for (std::ptrdiff_t index = 0;
         index < static_cast<std::ptrdiff_t>(inputs.size()); ++index) {
      validate_input(static_cast<std::size_t>(index));
    }
  }
  for (std::size_t index = 0; index < validation_errors.size(); ++index) {
    if (!validation_errors[index].empty()) {
      throw std::invalid_argument(
          "invalid batch input " + std::to_string(index) + ": " +
          validation_errors[index]);
    }
  }

  std::vector<RodStepResult> results(inputs.size());
  const auto advance = [&](std::size_t index) {
    try {
      results[index] = implicit_euler_step(
          inputs[index].model, inputs[index].state, inputs[index].mass, dt,
          inputs[index].external_force, inputs[index].options);
    } catch (const std::exception& error) {
      results[index].state = inputs[index].state;
      const double infinity = std::numeric_limits<double>::infinity();
      results[index].diagnostics = failed_diagnostics(
          std::string("step_exception: ") + error.what(), 0, infinity, infinity,
          infinity, infinity, 0, infinity, infinity);
    }
  };
  if (parallel && dynamic_schedule) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (std::ptrdiff_t index = 0;
         index < static_cast<std::ptrdiff_t>(inputs.size()); ++index) {
      advance(static_cast<std::size_t>(index));
    }
  } else {
#ifdef _OPENMP
#pragma omp parallel for if(parallel) schedule(static)
#endif
    for (std::ptrdiff_t index = 0;
         index < static_cast<std::ptrdiff_t>(inputs.size()); ++index) {
      advance(static_cast<std::size_t>(index));
    }
  }
  return results;
}

}  // namespace morphophysics::dynamics
