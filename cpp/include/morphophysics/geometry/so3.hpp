#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace morphophysics::geometry {
using Vec3 = std::array<double, 3>;
using Mat3 = std::array<double, 9>;

inline Mat3 identity3() { return {1,0,0, 0,1,0, 0,0,1}; }
inline double norm(const Vec3& v) { return std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]); }
inline Mat3 transpose(const Mat3& a) {
  return {a[0],a[3],a[6], a[1],a[4],a[7], a[2],a[5],a[8]};
}
inline Mat3 multiply(const Mat3& a, const Mat3& b) {
  Mat3 c{};
  for (std::size_t i=0;i<3;++i) for (std::size_t j=0;j<3;++j)
    for (std::size_t k=0;k<3;++k) c[3*i+j]+=a[3*i+k]*b[3*k+j];
  return c;
}
inline Mat3 skew(const Vec3& v) {
  return {0,-v[2],v[1], v[2],0,-v[0], -v[1],v[0],0};
}
inline double determinant(const Mat3& a) {
  return a[0]*(a[4]*a[8]-a[5]*a[7])-a[1]*(a[3]*a[8]-a[5]*a[6])+a[2]*(a[3]*a[7]-a[4]*a[6]);
}
inline bool is_rotation(const Mat3& r, double tolerance=2e-9) {
  if (!std::isfinite(tolerance)||tolerance<0) return false;
  for (double x:r) if (!std::isfinite(x)) return false;
  const Mat3 gram=multiply(transpose(r),r);
  for (std::size_t i=0;i<9;++i) {
    const double expected=(i==0||i==4||i==8)?1.0:0.0;
    if (std::abs(gram[i]-expected)>tolerance) return false;
  }
  return std::abs(determinant(r)-1.0)<=tolerance;
}
inline Mat3 exp_so3(const Vec3& v) {
  for(double x:v) if(!std::isfinite(x)) throw std::invalid_argument("SO(3) exponential requires finite input");
  const double theta=norm(v), theta2=theta*theta;
  const Mat3 k=skew(v), k2=multiply(k,k);
  double a,b;
  if(theta<1e-4) { a=1-theta2/6+theta2*theta2/120; b=0.5-theta2/24+theta2*theta2/720; }
  else { a=std::sin(theta)/theta; b=(1-std::cos(theta))/theta2; }
  Mat3 r=identity3();
  for(std::size_t i=0;i<9;++i) r[i]+=a*k[i]+b*k2[i];
  return r;
}
inline Vec3 log_so3(const Mat3& r, double tolerance=2e-9) {
  if(!is_rotation(r,tolerance)) throw std::invalid_argument("SO(3) logarithm requires a proper rotation");
  const double cosine=std::clamp(0.5*(r[0]+r[4]+r[8]-1),-1.0,1.0);
  const Vec3 vee{r[7]-r[5],r[2]-r[6],r[3]-r[1]};
  const double sine=0.5*norm(vee), theta=std::atan2(sine,cosine);
  if(theta<1e-8) return {0.5*vee[0],0.5*vee[1],0.5*vee[2]};
  if(std::acos(-1.0)-theta<1e-6) throw std::domain_error("SO(3) logarithm ill-conditioned near pi");
  const double scale=theta/(2*std::sin(theta));
  return {scale*vee[0],scale*vee[1],scale*vee[2]};
}
inline Mat3 left_jacobian_so3(const Vec3& v) {
  for(double x:v) if(!std::isfinite(x)) throw std::invalid_argument("SO(3) Jacobian requires finite input");
  const double theta=norm(v), theta2=theta*theta;
  double a,b;
  if(theta<1e-3) { a=0.5-theta2/24+theta2*theta2/720; b=1.0/6-theta2/120+theta2*theta2/5040; }
  else { a=(1-std::cos(theta))/theta2; b=(theta-std::sin(theta))/(theta*theta2); }
  const Mat3 k=skew(v), k2=multiply(k,k);
  Mat3 j=identity3();
  for(std::size_t i=0;i<9;++i) j[i]+=a*k[i]+b*k2[i];
  return j;
}
} // namespace morphophysics::geometry
