# Residual-linearization trust-region reference

## Scope

This note records a small-system numerical reference for the trust-region
subproblem associated with the primary force-form implicit-Euler residual.
It does not change the production Gauss–Newton integrator and does not yet
implement a complete nonlinear trust-region iteration for a Cosserat rod.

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

## Remaining work

1. Integrate the subproblem into a separate exact-Hessian nonlinear
   reference step, retaining the current residual scaling and SO(3) chart.
2. Evaluate the true nonlinear residual at each candidate and compute the
   actual/predicted reduction ratio. Define radius updates, acceptance,
   minimum-radius termination, and exact rollback explicitly.
3. Compare residual-Armijo and residual-trust-region globalization on the
   same ordinary and stiff/deformed rod cases, including singular and
   nearly singular tangents.
4. Record convergence, true residuals, rejected candidates, radius history,
   linear algebra cost, and final-state differences. Do not infer a general
   convergence guarantee from a finite parameter sweep.

The SVD implementation is intentionally a small-system research oracle. Its
dense cost is not a proposed real-time method.
