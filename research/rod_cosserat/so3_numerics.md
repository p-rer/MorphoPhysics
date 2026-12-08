# SO(3) numerical maps and derivative conditioning

The nodal Cosserat derivative implementation uses world-frame left increments
\[
R_i(\delta\theta_i)=\exp([\delta\theta_i]_{\times})R_i.
\]
The exponential and logarithm are numerical maps used by both the physical strain evaluation and the derivative reference. Their conditioning therefore directly affects the reliability of finite-difference validation.

## Exponential map

For \(\theta=\|\phi\|\) and \(K=[\phi]_{\times}\), Rodrigues' formula is
\[
\exp(K)=I+\frac{\sin\theta}{\theta}K+
\frac{1-\cos\theta}{\theta^2}K^2.
\]
Direct evaluation of the second coefficient loses relative precision when \(\theta\) is small. For \(\theta<10^{-4}\), the implementation evaluates
\[
\exp(K)\approx I+
\left(1-\frac{\theta^2}{6}+\frac{\theta^4}{120}\right)K+
\left(\frac12-\frac{\theta^2}{24}+\frac{\theta^4}{720}\right)K^2.
\]
The omitted terms are higher order in \(\theta\).

## Logarithm map

Let
\[
c=\frac{\operatorname{tr}(R)-1}{2},\qquad
v=\operatorname{vee}(R-R^T),\qquad
s=\frac12\|v\|.
\]
The principal angle is evaluated as \(\theta=\operatorname{atan2}(s,c)\), rather than \(\arccos(c)\). This avoids loss of angle resolution from subtracting nearly equal values in the trace near the identity. For sufficiently small angles, \(\log(R)\) uses the limit \(v/2\). The logarithm rejects rotations close to the \(\pi\) cut locus because the axis is ill-conditioned there.

## Validation

The SO(3) edge-case tests cover exponential/logarithm round trips from \(10^{-9}\) through \(10^{-4}\) radians, the left-Jacobian inverse differential over small-to-moderate rotations, and explicit rejection of invalid shapes, non-finite values, and the cut locus. The complete Python 3.10 and 3.12 unit-test steps passed on the PR head containing these changes.

These checks validate the numerical maps over the tested range. They do not establish uniformly bounded floating-point error for all rotations or replace a conditioning analysis of the full nonlinear rod model.
