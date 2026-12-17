#include "morphophysics/geometry/so3.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
  using namespace morphophysics::geometry;
  try {
    const Vec3 cases[]={{0,0,0},{1e-9,-2e-9,3e-9},{0.2,-0.4,0.1},{-1.1,0.3,0.7},{2.4,-0.2,0.1}};
    for(const auto& v:cases) {
      const Mat3 r=exp_so3(v);
      if(!is_rotation(r)) throw std::runtime_error("exp did not produce SO(3)");
      const Mat3 reconstructed=exp_so3(log_so3(r));
      double error=0;
      for(std::size_t i=0;i<9;++i) error=std::max(error,std::abs(r[i]-reconstructed[i]));
      if(error>2e-12) throw std::runtime_error("exp/log round-trip error");
    }
    const Vec3 rodrigues_cases[]={{0.2,-0.4,0.1},{-1.1,0.3,0.7},{2.4,-0.2,0.1}};
    for(const auto& v:rodrigues_cases) {
      const double theta=norm(v);
      const Mat3 k=skew(v), k2=multiply(k,k);
      const double a=std::sin(theta)/theta;
      const double b=(1.0-std::cos(theta))/(theta*theta);
      Mat3 expected=identity3();
      const Mat3 actual=exp_so3(v);
      double error=0;
      for(std::size_t i=0;i<9;++i) {
        expected[i]+=a*k[i]+b*k2[i];
        error=std::max(error,std::abs(actual[i]-expected[i]));
      }
      if(error>2e-14) throw std::runtime_error("exp does not match Rodrigues coefficients");
    }
    {
      const Vec3 v={1e-9,-2e-9,3e-9};
      const double theta=norm(v), theta2=theta*theta;
      const Mat3 k=skew(v), k2=multiply(k,k);
      const double a=1.0-theta2/6.0+theta2*theta2/120.0;
      const double b=0.5-theta2/24.0+theta2*theta2/720.0;
      Mat3 expected=identity3();
      const Mat3 actual=exp_so3(v);
      double error=0;
      for(std::size_t i=0;i<9;++i) {
        expected[i]+=a*k[i]+b*k2[i];
        error=std::max(error,std::abs(actual[i]-expected[i]));
      }
      if(error>2e-16) throw std::runtime_error("small-angle exp does not match its Taylor coefficients");
    }
    const Mat3 j0=left_jacobian_so3({0,0,0});
    const Mat3 identity=identity3();
    if(j0!=identity) throw std::runtime_error("left Jacobian at zero is not identity");
    const Mat3 js=left_jacobian_so3({1e-10,-2e-10,3e-10});
    double small_error=0;
    for(std::size_t i=0;i<9;++i) small_error=std::max(small_error,std::abs(js[i]-identity[i]));
    if(small_error>2e-10) throw std::runtime_error("small-angle Jacobian limit");
    bool rejected=false;
    try { (void)exp_so3({std::numeric_limits<double>::quiet_NaN(),0,0}); }
    catch(const std::invalid_argument&) { rejected=true; }
    if(!rejected) throw std::runtime_error("non-finite exp input accepted");
    rejected=false;
    try { (void)log_so3({1,0,0,0,1,0,0,0,-1}); }
    catch(const std::invalid_argument&) { rejected=true; }
    if(!rejected) throw std::runtime_error("improper rotation accepted");
    rejected=false;
    try { (void)log_so3(exp_so3({std::acos(-1.0),0,0})); }
    catch(const std::domain_error&) { rejected=true; }
    if(!rejected) throw std::runtime_error("pi singularity not rejected");
  } catch(const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "SO(3) kinematics tests passed.\n";
  return 0;
}
