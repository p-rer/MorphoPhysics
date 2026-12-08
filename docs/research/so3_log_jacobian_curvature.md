# Directional derivative of the SO(3) inverse left Jacobian

## Convention and closed form

For the principal rotation vector \(\phi\), the inverse left Jacobian is
\[
A(\phi)=J_l(\phi)^{-1}
=I-\frac12[\phi]_\times+c(\theta)[\phi]_\times^2,
\qquad \theta=\|\phi\|,
\]
with
\[
c(\theta)=\frac{1}{\theta^2}
-\frac{1}{2\theta}\cot\frac{\theta}{2}.
\]
The expression is smooth at zero, with
\[
c(\theta)=\frac1{12}+\frac{\theta^2}{720}
+\frac{\theta^4}{30240}+O(\theta^6).
\]

For a direction \(v\), let \(X=[\phi]_\times\), \(V=[v]_\times\).
Differentiating the closed form gives
\[
DA(\phi)[v]=-\frac12V
+c'(\theta)\frac{\phi^Tv}{\theta}X^2
+c(\theta)(VX+XV).
\]
The scalar radial coefficient is evaluated without dividing by a small
\(\theta\):
\[
\frac{c'(\theta)}{\theta}
=\frac{1}{360}+\frac{\theta^2}{7560}
+\frac{\theta^4}{201600}+O(\theta^6).
\]
Away from zero it is evaluated from
\[
\frac{c'(\theta)}{\theta}
=-\frac{2}{\theta^4}
+\frac{\cot(\theta/2)}{2\theta^3}
+\frac{\csc^2(\theta/2)}{4\theta^2}.
\]

## Implementation and verification

The module experiments/strand_dynamics/cosserat_analytic.py now exposes
so3_left_jacobian_inverse_directional_derivative. The small-angle branch
uses a series for both \(c\) and \(c'/\theta\); the principal-chart cut locus
near \(\theta=\pi\) is rejected consistently with the existing logarithm
derivative.

The test suite compares the analytic directional derivative with centered
finite differences at the origin, in the small-angle transition region, and
at 100 seeded random directions with rotation magnitudes in \([0.02,2.8]\).
Invalid directions and cut-locus inputs are also rejected. A local numerical
cross-check of the closed form over 100 random cases gave maximum relative
matrix error approximately \(1.9\times10^{-10}\); this is a local calculation,
not a CI result or a general error bound.

## Scope boundary

This is one analytic ingredient for differentiating the discrete curvature
strain Jacobian. It does not yet assemble the complete second derivative of
the SO(3) logarithm under simultaneous endpoint perturbations, nor the exact
element energy Hessian. In particular, the dependence of the left endpoint
frame \(R_i^T\), the relative rotation logarithm, and the chosen world-frame
increment chart must all be differentiated together. No solver or integrator
is changed by this work.
