# Independent dense reference for the Cosserat elastic Hessian

## Purpose

The current production-reference assembly uses element Gauss–Newton blocks
\[
H_{GN}=J_\varepsilon^T KJ_\varepsilon,
\]
where \(\varepsilon\) is the stacked shear/stretch and bend/twist strain and
\(K\) is the positive-definite material metric. This matrix is symmetric
positive semidefinite by construction. It is not, in general, the exact
configuration Hessian of the nonlinear discrete energy.

For an energy
\[
E(q)=\frac12\varepsilon(q)^TK\varepsilon(q),
\]
the exact Hessian in a fixed local coordinate chart contains
\[
\nabla^2 E
=J_\varepsilon^TKJ_\varepsilon
+\sum_a (K\varepsilon)_a\nabla^2\varepsilon_a.
\]
The second term vanishes at zero strain, but not generally away from the
rest configuration. In addition, a finite-rotation chart contributes
coordinate-curvature terms when differentiating the pulled-back gradient.
Consequently, positive semidefiniteness of the Gauss–Newton matrix does not
establish that it is the exact Hessian, nor that the exact Hessian is positive
semidefinite.

## Reference method

The small-system oracle in
experiments/strand_dynamics/cosserat_derivatives.py evaluates the energy at
centered coordinate perturbations and constructs the dense second-difference
Hessian. It applies world-frame translational increments and left-multiplicative
SO(3) rotational increments through the same configuration map used by the
existing derivative oracle. It is deliberately a reference calculation, not a
production solver path.

The new tests compare this dense reference with the assembled Gauss–Newton
matrix at (1) the exact rest configuration and (2) a curved, twisted, deformed
configuration. A two-step comparison is used for the deformed case to check
that the measured discrepancy is not an artifact of one finite-difference
step. Symmetry is checked numerically. The test does not infer a convergence
order from two finite-difference steps.

## Interpretation and limitations

At zero strain, the residual-weighted strain-curvature term vanishes, and the
energy Hessian should reduce to the Gauss–Newton matrix in the zero-increment
tangent chart. Away from rest, a nonzero discrepancy is expected and is a
direct measure of omitted second-order terms for the tested state.

This is an independent numerical reference, not an analytic exact-Hessian
implementation. Its accuracy depends on finite-difference step size and
floating-point cancellation. The test's step sweep is a consistency check, not
a formal error bound. The current integrator remains unchanged. No claim is
made about global positive definiteness, nonlinear convergence, or physical
time-integration accuracy.

## Next derivation

The next mathematical task is to derive the directional derivative of the
discrete strain Jacobian, including the second derivative of the SO(3)
logarithm and the left-increment chart terms. That analytic correction can
then be assembled into exact element Hessians and checked against this dense
reference before any solver substitution is considered.
