# Residual-linearization trust-region reference

## Scope

This note records small-system numerical references for residual-model and
exact-objective trust-region methods associated with the primary force-form
implicit-Euler formulation. Neither changes the production Gauss–Newton
integrator.

## Subproblem

At a nonlinear iterate, let r be the scaled nonlinear residual and J its
Jacobian with respect to the scaled increment coordinates. The reference
subproblem is

\[
\min_{\|p\|_2\leq\Delta}\;\frac12\|r+Jp\|_2^2.
\]

Its objective Hessian is JᵀJ, which is positive semidefinite even when J is
indefinite or nonsymmetric. The KKT conditions are

\[
(J^\mathsf{T}J+\lambda I)p=-J^\mathsf{T}r,\qquad
\lambda\geq0,\qquad
\lambda(\|p\|_2-\Delta)=0.
\]

The dense reference computes an SVD J=UΣVᵀ. For λ>0,

\[
p(\lambda)=-V\operatorname{diag}
\left(\frac{\sigma_i}{\sigma_i^2+\lambda}\right)U^\mathsf{T}r.
\]

The step norm is monotone non-increasing in λ, so a bracketed bisection finds
a multiplier for a boundary-active solution. If the minimum-norm
unconstrained least-squares solution lies inside the radius, the multiplier
is zero and that solution is returned. A numerical-rank threshold is used
only for this unconstrained pseudoinverse branch.

This formulation does not send an indefinite J to an SPD-only solver. It
solves a convex least-squares trust-region model. It does not, by itself,
guarantee decrease of the true nonlinear residual; that requires evaluating
the nonlinear candidate and comparing actual with predicted reduction.

## Implementation and verification

The module
experiments/strand_dynamics/cosserat_residual_trust_region.py contains the
dense SVD reference. It reports the step, multiplier, predicted reduction,
numerical rank, boundary activity, stationarity norm, and bisection count.
It rejects malformed/non-finite inputs, checks the returned radius and
model reduction, and now raises an explicit failure if multiplier bisection
exhausts its iteration budget without satisfying either stopping criterion.
The regression suite includes a deliberately one-iteration solve that must
fail rather than silently return an unconverged boundary step. Boundary-norm
stopping is relative to the requested radius and is only accepted at the
feasible upper multiplier endpoint; this avoids an absolute tolerance floor
for small radii and prevents returning the wrong bracket endpoint.

The test file tests/test_cosserat_residual_trust_region.py covers indefinite
symmetric Jacobians, SPD matrices, rank-deficient matrices, unconstrained
solutions, and invalid inputs. The deterministic indefinite matrix sweep
uses sizes 2, 6, and 12 and radii 0.01, 0.5, and 10.0. An independent local
execution of the same cases gave a maximum KKT stationarity norm of
1.49e-14. This is a synthetic small-matrix check, not a Cosserat nonlinear-
solver result or a floating-point theorem.


## Indefinite quadratic trust-region subproblem

A separate dense reference now solves the exact quadratic trust-region model

\\[
\\min_{\\|p\\|_2\\leq\\Delta}
g^\\mathsf{T}p+\\frac12p^\\mathsf{T}Hp,
\\qquad H=H^\\mathsf{T},
\\]

without assuming that H is positive definite. It diagonalizes H and finds a
multiplier \\lambda satisfying H+\\lambda I positive semidefinite,
(H+\\lambda I)p=-g, and complementary slackness. The singular boundary
case is handled explicitly: when the gradient has no component in the
minimum-eigenvalue eigenspace and the regular part lies inside the radius,
the remaining norm is assigned to that eigenspace (the trust-region hard
case). This gives a global minimizer of the quadratic model in exact
arithmetic.

The implementation is
experiments/strand_dynamics/cosserat_quadratic_trust_region.py. Tests cover
positive-definite interior and boundary solutions, an indefinite regular
boundary solution, indefinite and positive-semidefinite hard cases, and
invalid/asymmetric inputs. The multiplier search rejects an unresolved
floating-point endpoint rather than silently accepting a radius mismatch.
A separate nonlinear reference step now couples this subproblem to the primary
implicit-Euler exact Hessian in
experiments/strand_dynamics/cosserat_implicit_trust_region.py. It evaluates
the same nonlinear implicit-Euler objective at each candidate and updates the
radius using the actual/predicted reduction ratio. Candidate acceptance
requires both a positive actual reduction and a ratio above the configured
threshold; rejected candidates leave the iterate unchanged. The implementation
is still a dense small-system reference, not a real-time solver.

## Matched nonlinear rod comparison

The study runner
experiments/strand_dynamics/run_cosserat_implicit_exact_hessian_study.py now
executes three methods from identical rod, mass, initial-state, force, damping,
and stopping-tolerance data:

- production Gauss–Newton with block-tridiagonal SPD LDLT and objective Armijo
  globalization;
- exact-objective Newton with dense general solves and residual-merit Armijo
  globalization;
- exact-objective Hessian trust region with a dense global quadratic
  subproblem and actual/predicted reduction acceptance.

Each method receives a warm-up and the same number of timed single-step
repeats. The order alternates between forward and reverse. The trust-region
record includes accepted/rejected subproblem counts, hard-case count,
reduction ratios, radius history, exact-Hessian eigenvalue extrema, and
final-state differences against both other methods. Timings are environment-
dependent measurements, not performance guarantees. The stress-only
indefinite-curvature probe remains separately classified and is not folded
into the ordinary-case failure count.

## Remaining work

1. Evaluate the matched ordinary and stiff/deformed cases, including the
   trust-region behavior on indefinite exact Hessians and near-singular
   tangents. The current ordinary-case study is a baseline, not sufficient
   evidence of robustness in those regimes.
2. The nonlinear rod trust-region reference now has a deterministic
   candidate-chart rejection/radius-exhaustion test with exact state rollback,
   and the indefinite-curvature probe exercises the trust-region step at
   stiffness scales 1e3, 1e5, and 1e7. The remaining integration gap is a
   constructed nonlinear rod case that specifically reaches the quadratic
   trust-region hard-case branch.
3. Inspect true residuals, accepted/rejected candidates, radius history,
   linear algebra cost, and final-state differences. Do not infer a general
   convergence guarantee from a finite parameter sweep.

The dense implementations are small-system research references. Their cost
is not a proposed real-time method.
