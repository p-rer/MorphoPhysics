#pragma once

#include "morphophysics/geometry/so3.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace morphophysics::rod {
using geometry::Mat3;
using geometry::Vec3;
using Vec6 = std::array<double, 6>;
using Mat6 = std::array<double, 36>;
using Mat12 = std::array<double, 144>;
using StrainJacobian = std::array<double, 72>;

struct DiscreteCosseratRod {
  std::vector<Vec3> rest_positions;
  std::vector<Mat3> rest_rotations;
  std::vector<double> rest_lengths;
  std::vector<Vec3> rest_shear;
  std::vector<Mat3> rest_relative_rotations;
  Mat3 shear_stiffness{};
  Mat3 curvature_stiffness{};

  void validate() const {
    const std::size_t count = rest_positions.size();
    if (count < 2 || rest_rotations.size() != count ||
        rest_lengths.size() + 1 != count || rest_shear.size() + 1 != count ||
        rest_relative_rotations.size() + 1 != count) {
      throw std::invalid_argument("incompatible Cosserat rod rest data dimensions");
    }
    for (const auto& point : rest_positions) {
      for (double value : point) {
        if (!std::isfinite(value)) throw std::invalid_argument("rest positions must be finite");
      }
    }
    for (std::size_t i = 0; i < count; ++i) {
      if (!geometry::is_rotation(rest_rotations[i])) {
        throw std::invalid_argument("rest frames must be proper rotations");
      }
      if (i + 1 < count &&
          (!std::isfinite(rest_lengths[i]) || !(rest_lengths[i] > 1e-12) ||
           !geometry::is_rotation(rest_relative_rotations[i]))) {
        throw std::invalid_argument("rest edge data must be finite and rotations proper");
      }
    }
    for (const auto& shear : rest_shear) {
      for (double value : shear) {
        if (!std::isfinite(value)) throw std::invalid_argument("rest shear must be finite");
      }
    }
    validate_stiffness(shear_stiffness, "shear stiffness");
    validate_stiffness(curvature_stiffness, "curvature stiffness");
  }

 private:
  static void validate_stiffness(const Mat3& matrix, const char* name) {
    for (double value : matrix) {
      if (!std::isfinite(value)) throw std::invalid_argument(std::string(name) + " must be finite");
    }
    for (std::size_t row = 0; row < 3; ++row) {
      for (std::size_t col = row + 1; col < 3; ++col) {
        if (std::abs(matrix[3 * row + col] - matrix[3 * col + row]) > 1e-12) {
          throw std::invalid_argument(std::string(name) + " must be symmetric");
        }
      }
    }
    const double l00 = matrix[0];
    if (!(l00 > 0.0)) throw std::invalid_argument(std::string(name) + " must be positive definite");
    const double l10 = matrix[3] / std::sqrt(l00);
    const double l20 = matrix[6] / std::sqrt(l00);
    const double d11 = matrix[4] - l10 * l10;
    if (!(d11 > 0.0) || !std::isfinite(d11)) {
      throw std::invalid_argument(std::string(name) + " must be positive definite");
    }
    const double l21 = (matrix[7] - l20 * l10) / std::sqrt(d11);
    const double d22 = matrix[8] - l20 * l20 - l21 * l21;
    if (!(d22 > 0.0) || !std::isfinite(d22)) {
      throw std::invalid_argument(std::string(name) + " must be positive definite");
    }
  }
};

struct SegmentStrains {
  std::vector<Vec3> shear;
  std::vector<Vec3> curvature;
};

struct EnergyGradient {
  std::vector<Vec6> nodal;
};

struct GaussNewtonElementHessians {
  std::vector<Mat12> elements;
};

inline Vec3 subtract(const Vec3& a, const Vec3& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

inline Vec3 multiply(const Mat3& a, const Vec3& x) {
  return {
      a[0] * x[0] + a[1] * x[1] + a[2] * x[2],
      a[3] * x[0] + a[4] * x[1] + a[5] * x[2],
      a[6] * x[0] + a[7] * x[1] + a[8] * x[2]};
}

inline Mat3 inverse_left_jacobian_so3(const Vec3& phi) {
  for (double value : phi) {
    if (!std::isfinite(value)) throw std::invalid_argument("rotation vector must be finite");
  }
  const double angle = geometry::norm(phi);
  if (!std::isfinite(angle)) throw std::overflow_error("rotation-vector norm overflowed");
  if (std::acos(-1.0) - angle < 1e-6) {
    throw std::domain_error("SO(3) left Jacobian is ill-conditioned near angle pi");
  }
  const Mat3 cross = geometry::skew(phi);
  double coefficient = 1.0 / 12.0;
  if (angle < 1e-5) {
    const double squared = angle * angle;
    coefficient += squared / 720.0 + squared * squared / 30240.0;
  } else {
    const double half = 0.5 * angle;
    coefficient = 1.0 / (angle * angle) -
                  std::cos(half) / (2.0 * angle * std::sin(half));
  }
  const Mat3 cross_squared = geometry::multiply(cross, cross);
  Mat3 result = geometry::identity3();
  for (std::size_t i = 0; i < 9; ++i) {
    result[i] += -0.5 * cross[i] + coefficient * cross_squared[i];
  }
  return result;
}

inline Mat3 inverse_left_jacobian_directional_derivative_so3(
    const Vec3& phi, const Vec3& direction) {
  for (double value : phi) {
    if (!std::isfinite(value)) throw std::invalid_argument("rotation vector must be finite");
  }
  for (double value : direction) {
    if (!std::isfinite(value)) throw std::invalid_argument("direction must be finite");
  }
  const double angle = geometry::norm(phi);
  if (!std::isfinite(angle)) throw std::overflow_error("rotation-vector norm overflowed");
  if (std::acos(-1.0) - angle < 1e-6) {
    throw std::domain_error("SO(3) inverse-Jacobian derivative is ill-conditioned near pi");
  }
  const Mat3 cross = geometry::skew(phi);
  const Mat3 direction_cross = geometry::skew(direction);
  double coefficient = 1.0 / 12.0;
  double derivative_over_angle = 1.0 / 360.0;
  if (angle < 1e-3) {
    const double squared = angle * angle;
    coefficient += squared / 720.0 + squared * squared / 30240.0;
    derivative_over_angle += squared / 7560.0 + squared * squared / 201600.0;
  } else {
    const double half = 0.5 * angle;
    const double cotangent = std::cos(half) / std::sin(half);
    const double cosecant_squared = 1.0 / (std::sin(half) * std::sin(half));
    coefficient = 1.0 / (angle * angle) - cotangent / (2.0 * angle);
    derivative_over_angle =
        -2.0 / std::pow(angle, 4) + cotangent / (2.0 * std::pow(angle, 3)) +
        cosecant_squared / (4.0 * angle * angle);
  }
  const double radial = (phi[0] * direction[0] + phi[1] * direction[1] +
                         phi[2] * direction[2]) * derivative_over_angle;
  const Mat3 cross_squared = geometry::multiply(cross, cross);
  const Mat3 first = geometry::multiply(direction_cross, cross);
  const Mat3 second = geometry::multiply(cross, direction_cross);
  Mat3 result{};
  for (std::size_t i = 0; i < 9; ++i) {
    result[i] = -0.5 * direction_cross[i] + radial * cross_squared[i] +
                coefficient * (first[i] + second[i]);
    if (!std::isfinite(result[i])) {
      throw std::overflow_error("inverse-Jacobian directional derivative became non-finite");
    }
  }
  return result;
}

inline SegmentStrains segment_strains(
    const DiscreteCosseratRod& rod, const std::vector<Vec3>& positions,
    const std::vector<Mat3>& rotations) {
  rod.validate();
  const std::size_t count = rod.rest_positions.size();
  if (positions.size() != count || rotations.size() != count) {
    throw std::invalid_argument("configuration dimensions do not match rod");
  }
  SegmentStrains result;
  result.shear.resize(count - 1);
  result.curvature.resize(count - 1);
  for (std::size_t edge = 0; edge + 1 < count; ++edge) {
    for (double value : positions[edge]) {
      if (!std::isfinite(value)) throw std::invalid_argument("positions must be finite");
    }
    for (double value : positions[edge + 1]) {
      if (!std::isfinite(value)) throw std::invalid_argument("positions must be finite");
    }
    if (!geometry::is_rotation(rotations[edge]) ||
        !geometry::is_rotation(rotations[edge + 1])) {
      throw std::invalid_argument("configuration frames must be proper rotations");
    }
    const Vec3 world_edge = subtract(positions[edge + 1], positions[edge]);
    const Mat3 rotation_t = geometry::transpose(rotations[edge]);
    const Vec3 body_edge = multiply(rotation_t, world_edge);
    for (std::size_t axis = 0; axis < 3; ++axis) {
      result.shear[edge][axis] =
          body_edge[axis] / rod.rest_lengths[edge] - rod.rest_shear[edge][axis];
    }
    const Mat3 relative = geometry::multiply(
        geometry::multiply(rotation_t, rotations[edge + 1]),
        geometry::transpose(rod.rest_relative_rotations[edge]));
    const Vec3 phi = geometry::log_so3(relative);
    for (std::size_t axis = 0; axis < 3; ++axis) {
      result.curvature[edge][axis] = phi[axis] / rod.rest_lengths[edge];
    }
  }
  return result;
}

struct ElasticEnergyComponents {
  double shear_stretch = 0.0;
  double bend_twist = 0.0;
  double axial = 0.0;
  double transverse_shear = 0.0;
  double bending = 0.0;
  double twist = 0.0;
  double constitutive_coupling = 0.0;
  double total = 0.0;
};

inline ElasticEnergyComponents elastic_energy_components(
    const DiscreteCosseratRod& rod, const std::vector<Vec3>& positions,
    const std::vector<Mat3>& rotations) {
  const SegmentStrains strains = segment_strains(rod, positions, rotations);
  ElasticEnergyComponents result;
  for (std::size_t edge = 0; edge < strains.shear.size(); ++edge) {
    const Vec3 shear_force = multiply(rod.shear_stiffness, strains.shear[edge]);
    const Vec3 curvature_moment = multiply(rod.curvature_stiffness, strains.curvature[edge]);
    double shear_quadratic = 0.0;
    double curvature_quadratic = 0.0;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      shear_quadratic += strains.shear[edge][axis] * shear_force[axis];
      curvature_quadratic += strains.curvature[edge][axis] * curvature_moment[axis];
    }
    const double length_scale = 0.5 * rod.rest_lengths[edge];
    const double shear_energy = length_scale * shear_quadratic;
    const double curvature_energy = length_scale * curvature_quadratic;
    result.shear_stretch += shear_energy;
    result.bend_twist += curvature_energy;
    result.axial += length_scale * rod.shear_stiffness[8] *
                    strains.shear[edge][2] * strains.shear[edge][2];
    result.transverse_shear += length_scale * (
        rod.shear_stiffness[0] * strains.shear[edge][0] * strains.shear[edge][0] +
        rod.shear_stiffness[4] * strains.shear[edge][1] * strains.shear[edge][1]);
    result.bending += length_scale * (
        rod.curvature_stiffness[0] * strains.curvature[edge][0] * strains.curvature[edge][0] +
        rod.curvature_stiffness[4] * strains.curvature[edge][1] * strains.curvature[edge][1]);
    result.twist += length_scale * rod.curvature_stiffness[8] *
                    strains.curvature[edge][2] * strains.curvature[edge][2];
  }
  result.constitutive_coupling = result.shear_stretch + result.bend_twist -
      result.axial - result.transverse_shear - result.bending - result.twist;
  result.total = result.shear_stretch + result.bend_twist;
  const double values[] = {result.shear_stretch, result.bend_twist, result.axial,
      result.transverse_shear, result.bending, result.twist,
      result.constitutive_coupling, result.total};
  for (double value : values) {
    if (!std::isfinite(value)) throw std::overflow_error("elastic energy became non-finite");
  }
  return result;
}

inline double elastic_energy(
    const DiscreteCosseratRod& rod, const std::vector<Vec3>& positions,
    const std::vector<Mat3>& rotations) {
  return elastic_energy_components(rod, positions, rotations).total;
}

inline std::vector<StrainJacobian> segment_strain_jacobians(
    const DiscreteCosseratRod& rod, const std::vector<Vec3>& positions,
    const std::vector<Mat3>& rotations) {
  (void)segment_strains(rod, positions, rotations);
  std::vector<StrainJacobian> result(rod.rest_lengths.size());
  for (std::size_t edge = 0; edge < result.size(); ++edge) {
    const double length = rod.rest_lengths[edge];
    const Mat3 rotation_t = geometry::transpose(rotations[edge]);
    const Vec3 world_edge = subtract(positions[edge + 1], positions[edge]);
    const Mat3 relative = geometry::multiply(
        geometry::multiply(rotation_t, rotations[edge + 1]),
        geometry::transpose(rod.rest_relative_rotations[edge]));
    const Vec3 phi = geometry::log_so3(relative);
    const Mat3 log_jacobian = geometry::multiply(
        inverse_left_jacobian_so3(phi), rotation_t);
    Mat3 scaled_log{};
    for (std::size_t i = 0; i < 9; ++i) {
      scaled_log[i] = (log_jacobian[i] / length);
    }
    const Mat3 shear_rotation = geometry::multiply(
        rotation_t, geometry::skew(world_edge));
    for (std::size_t row = 0; row < 3; ++row) {
      for (std::size_t col = 0; col < 3; ++col) {
        result[edge][row * 12 + col] = -rotation_t[row * 3 + col] / length;
        result[edge][row * 12 + 3 + col] =
            shear_rotation[row * 3 + col] / length;
        result[edge][row * 12 + 6 + col] = rotation_t[row * 3 + col] / length;
        result[edge][(3 + row) * 12 + 3 + col] = -scaled_log[row * 3 + col];
        result[edge][(3 + row) * 12 + 9 + col] = scaled_log[row * 3 + col];
      }
    }
  }
  return result;
}

inline EnergyGradient analytic_energy_gradient(
    const DiscreteCosseratRod& rod, const std::vector<Vec3>& positions,
    const std::vector<Mat3>& rotations) {
  const SegmentStrains strains = segment_strains(rod, positions, rotations);
  const auto jacobians = segment_strain_jacobians(rod, positions, rotations);
  EnergyGradient result;
  result.nodal.resize(rod.rest_positions.size());
  for (std::size_t edge = 0; edge < jacobians.size(); ++edge) {
    Vec6 stress{};
    const Vec3 shear = multiply(rod.shear_stiffness, strains.shear[edge]);
    const Vec3 curvature = multiply(rod.curvature_stiffness, strains.curvature[edge]);
    for (std::size_t axis = 0; axis < 3; ++axis) {
      stress[axis] = shear[axis];
      stress[3 + axis] = curvature[axis];
    }
    for (std::size_t local_dof = 0; local_dof < 12; ++local_dof) {
      double value = 0.0;
      for (std::size_t strain = 0; strain < 6; ++strain) {
        value += jacobians[edge][strain * 12 + local_dof] * stress[strain];
      }
      result.nodal[edge + local_dof / 6][local_dof % 6] +=
          rod.rest_lengths[edge] * value;
    }
  }
  for (const auto& node : result.nodal) {
    for (double value : node) {
      if (!std::isfinite(value)) throw std::overflow_error("energy gradient became non-finite");
    }
  }
  return result;
}

inline GaussNewtonElementHessians gauss_newton_element_hessians(
    const DiscreteCosseratRod& rod, const std::vector<Vec3>& positions,
    const std::vector<Mat3>& rotations) {
  const auto jacobians = segment_strain_jacobians(rod, positions, rotations);
  GaussNewtonElementHessians result;
  result.elements.resize(jacobians.size());
  for (std::size_t edge = 0; edge < jacobians.size(); ++edge) {
    const Mat3 stiffness[2] = {rod.shear_stiffness, rod.curvature_stiffness};
    auto& hessian = result.elements[edge];
    for (std::size_t row = 0; row < 12; ++row) {
      for (std::size_t col = 0; col < 12; ++col) {
        double value = 0.0;
        for (std::size_t strain = 0; strain < 6; ++strain) {
          for (std::size_t other = 0; other < 6; ++other) {
            if (strain / 3 == other / 3) {
              const Mat3& block = stiffness[strain / 3];
              const double coefficient = block[(strain % 3) * 3 + (other % 3)];
              value += jacobians[edge][strain * 12 + row] * coefficient *
                       jacobians[edge][other * 12 + col];
            }
          }
        }
        hessian[row * 12 + col] = rod.rest_lengths[edge] * value;
      }
    }
    for (std::size_t row = 0; row < 12; ++row) {
      for (std::size_t col = row + 1; col < 12; ++col) {
        const double symmetric = 0.5 * (hessian[row * 12 + col] + hessian[col * 12 + row]);
        hessian[row * 12 + col] = symmetric;
        hessian[col * 12 + row] = symmetric;
      }
    }
  }
  return result;
}
}  // namespace morphophysics::rod
