#include "morphophysics/rod/cosserat_analytic.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace morphophysics;
using rod::DiscreteCosseratRod;
using geometry::Mat3;
using geometry::Vec3;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

Mat3 diagonal(double a, double b, double c) {
  return {a,0,0, 0,b,0, 0,0,c};
}

DiscreteCosseratRod make_rod() {
  DiscreteCosseratRod result;
  result.rest_positions = {{0,0,0}, {0.7,0.1,0.0}, {1.25,0.35,0.15}};
  result.rest_rotations = {
      geometry::exp_so3({0.05,-0.02,0.01}),
      geometry::exp_so3({0.12,0.04,-0.03}),
      geometry::exp_so3({0.18,-0.01,0.07})};
  result.rest_lengths.resize(2);
  result.rest_shear.resize(2);
  result.rest_relative_rotations.resize(2);
  for (std::size_t edge = 0; edge < 2; ++edge) {
    const Vec3 delta = rod::subtract(result.rest_positions[edge + 1], result.rest_positions[edge]);
    result.rest_lengths[edge] = geometry::norm(delta);
    const Mat3 rotation_t = geometry::transpose(result.rest_rotations[edge]);
    result.rest_shear[edge] = rod::subtract(
        rod::multiply(rotation_t, delta), Vec3{0,0,0});
    for (double& value : result.rest_shear[edge]) value /= result.rest_lengths[edge];
    result.rest_relative_rotations[edge] = geometry::multiply(
        rotation_t, result.rest_rotations[edge + 1]);
  }
  result.shear_stiffness = diagonal(12.0, 9.0, 15.0);
  result.curvature_stiffness = diagonal(0.8, 1.1, 0.6);
  result.validate();
  return result;
}

void perturb(
    const std::vector<Vec3>& base_positions, const std::vector<Mat3>& base_rotations,
    std::size_t node, std::size_t dof, double amount,
    std::vector<Vec3>& positions, std::vector<Mat3>& rotations) {
  positions = base_positions;
  rotations = base_rotations;
  if (dof < 3) {
    positions[node][dof] += amount;
  } else {
    Vec3 tangent{};
    tangent[dof - 3] = amount;
    rotations[node] = geometry::multiply(
        geometry::exp_so3(tangent), base_rotations[node]);
  }
}

void test_strain_jacobian() {
  const auto model = make_rod();
  std::vector<Vec3> positions = model.rest_positions;
  std::vector<Mat3> rotations = model.rest_rotations;
  positions[1] = {0.72,0.13,-0.025};
  positions[2] = {1.28,0.31,0.19};
  rotations[0] = geometry::multiply(geometry::exp_so3({0.025,-0.018,0.012}), rotations[0]);
  rotations[1] = geometry::multiply(geometry::exp_so3({-0.04,0.03,0.02}), rotations[1]);
  rotations[2] = geometry::multiply(geometry::exp_so3({0.02,0.015,-0.035}), rotations[2]);
  const auto analytic = rod::segment_strain_jacobians(model, positions, rotations);
  constexpr double h = 2e-7;
  for (std::size_t edge = 0; edge < 2; ++edge) {
    for (std::size_t local_dof = 0; local_dof < 12; ++local_dof) {
      std::vector<Vec3> plus_positions, minus_positions;
      std::vector<Mat3> plus_rotations, minus_rotations;
      perturb(positions, rotations, edge + local_dof / 6, local_dof % 6, h,
              plus_positions, plus_rotations);
      perturb(positions, rotations, edge + local_dof / 6, local_dof % 6, -h,
              minus_positions, minus_rotations);
      const auto plus = rod::segment_strains(model, plus_positions, plus_rotations);
      const auto minus = rod::segment_strains(model, minus_positions, minus_rotations);
      for (std::size_t component = 0; component < 3; ++component) {
        const double numerical = (plus.shear[edge][component] - minus.shear[edge][component]) / (2*h);
        require(std::abs(numerical - analytic[edge][component * 12 + local_dof]) < 2e-7,
                "shear strain Jacobian disagrees with centered finite difference");
        const double numerical_curvature =
            (plus.curvature[edge][component] - minus.curvature[edge][component]) / (2*h);
        require(std::abs(numerical_curvature -
                         analytic[edge][(3 + component) * 12 + local_dof]) < 3e-7,
                "curvature strain Jacobian disagrees with centered finite difference");
      }
    }
  }
}

void test_energy_gradient_and_gauss_newton() {
  const auto model = make_rod();
  std::vector<Vec3> positions = model.rest_positions;
  std::vector<Mat3> rotations = model.rest_rotations;
  positions[1] = {0.73,0.16,-0.04};
  positions[2] = {1.31,0.28,0.22};
  rotations[0] = geometry::multiply(geometry::exp_so3({0.03,-0.02,0.01}), rotations[0]);
  rotations[1] = geometry::multiply(geometry::exp_so3({-0.06,0.04,0.025}), rotations[1]);
  rotations[2] = geometry::multiply(geometry::exp_so3({0.025,0.02,-0.045}), rotations[2]);
  const auto gradient = rod::analytic_energy_gradient(model, positions, rotations);
  const auto hessians = rod::gauss_newton_element_hessians(model, positions, rotations);
  constexpr double h = 1e-7;
  for (std::size_t node = 0; node < positions.size(); ++node) {
    for (std::size_t dof = 0; dof < 6; ++dof) {
      std::vector<Vec3> plus_positions, minus_positions;
      std::vector<Mat3> plus_rotations, minus_rotations;
      perturb(positions, rotations, node, dof, h, plus_positions, plus_rotations);
      perturb(positions, rotations, node, dof, -h, minus_positions, minus_rotations);
      const double numerical =
          (rod::elastic_energy(model, plus_positions, plus_rotations) -
           rod::elastic_energy(model, minus_positions, minus_rotations)) / (2*h);
      require(std::abs(numerical - gradient.nodal[node][dof]) < 2e-6,
              "analytic energy gradient disagrees with centered finite difference");
    }
  }
  for (const auto& element : hessians.elements) {
    for (std::size_t row = 0; row < 12; ++row) {
      for (std::size_t col = 0; col < 12; ++col) {
        require(std::abs(element[row * 12 + col] - element[col * 12 + row]) < 1e-12,
                "Gauss-Newton element block is not symmetric");
      }
    }
    std::array<double, 12> direction{};
    for (std::size_t i = 0; i < 12; ++i) direction[i] = std::sin(0.7 * (i + 1));
    double quadratic = 0.0;
    for (std::size_t row = 0; row < 12; ++row) {
      for (std::size_t col = 0; col < 12; ++col) {
        quadratic += direction[row] * element[row * 12 + col] * direction[col];
      }
    }
    require(quadratic >= -1e-10, "Gauss-Newton element block is not positive semidefinite");
  }
}

void test_mode_resolved_energy_components() {
  auto model = make_rod();
  model.rest_positions = {{0,0,0}, {0,0,0.5}, {0,0,1.0}};
  model.rest_rotations = {geometry::identity3(), geometry::identity3(), geometry::identity3()};
  model.rest_lengths = {0.5, 0.5};
  model.rest_shear = {{0,0,1}, {0,0,1}};
  model.rest_relative_rotations = {geometry::identity3(), geometry::identity3()};
  model.validate();
  const auto positions = model.rest_positions;
  const auto rotations = model.rest_rotations;
  const auto rest = rod::elastic_energy_components(model, positions, rotations);
  require(std::abs(rest.total) < 1e-14 &&
          std::abs(rest.axial) < 1e-14 &&
          std::abs(rest.transverse_shear) < 1e-14 &&
          std::abs(rest.bending) < 1e-14 &&
          std::abs(rest.twist) < 1e-14,
          "rest-state mode energies must vanish");

  auto extended = positions;
  for (auto& point : extended) point[2] *= 1.2;
  const auto axial = rod::elastic_energy_components(model, extended, rotations);
  require(axial.axial > 0.0 &&
          std::abs(axial.transverse_shear) < 1e-13 &&
          std::abs(axial.bending) < 1e-13 &&
          std::abs(axial.twist) < 1e-13,
          "axial extension must be isolated from other modes");

  auto sheared = positions;
  for (auto& point : sheared) point[0] += 0.1 * point[2];
  const auto shear = rod::elastic_energy_components(model, sheared, rotations);
  require(shear.transverse_shear > 0.0 &&
          std::abs(shear.axial) < 1e-13 &&
          std::abs(shear.bending) < 1e-13 &&
          std::abs(shear.twist) < 1e-13,
          "transverse shear must be isolated from other modes");

  double decomposed = axial.axial + axial.transverse_shear + axial.bending +
      axial.twist + axial.constitutive_coupling;
  require(std::abs(decomposed - axial.total) < 1e-13,
          "mode-resolved energy components must sum to total energy");
}

void test_inverse_jacobian_directional_derivative() {
  const Vec3 phi{0.31,-0.22,0.17};
  const Vec3 direction{-0.13,0.19,0.07};
  const auto analytic = rod::inverse_left_jacobian_directional_derivative_so3(phi, direction);
  constexpr double h = 1e-7;
  Vec3 plus{}, minus{};
  for (std::size_t i = 0; i < 3; ++i) {
    plus[i] = phi[i] + h * direction[i];
    minus[i] = phi[i] - h * direction[i];
  }
  const auto jp = rod::inverse_left_jacobian_so3(plus);
  const auto jm = rod::inverse_left_jacobian_so3(minus);
  for (std::size_t i = 0; i < 9; ++i) {
    require(std::abs((jp[i] - jm[i]) / (2*h) - analytic[i]) < 2e-7,
            "inverse-Jacobian directional derivative disagrees with finite difference");
  }
}

void test_so3_validation_uses_absolute_tolerance() {
  const Mat3 near_invalid = {1.0 + 1.5e-9,0,0, 0,1,0, 0,0,1};
  require(!geometry::is_rotation(near_invalid),
          "rotation validation accepted a matrix outside the absolute tolerance");
  bool rejected = false;
  try {
    (void)geometry::log_so3(near_invalid);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "SO(3) logarithm accepted a matrix outside the absolute tolerance");
}

}  // namespace

int main() {
  try {
    test_strain_jacobian();
    test_energy_gradient_and_gauss_newton();
    test_mode_resolved_energy_components();
    test_inverse_jacobian_directional_derivative();
    test_so3_validation_uses_absolute_tolerance();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "Cosserat constitutive and analytic derivative tests passed.\n";
  return 0;
}
