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
fail rather than silently return an unconverged boundary step. The
multiplier bracket starts at the squared Jacobian spectral scale, rather
than an absolute unit scale. The roundoff allowance for a negative predicted
reduction is relative to the squared input residual norm, not an absolute
unit-scale floor. Boundary-norm stopping is relative to the requested radius
and is only accepted at the feasible upper multiplier endpoint;
floating-point-resolution termination is checked separately. This preserves
the trust-region step under common scaling of the residual and Jacobian,
while avoiding an absolute multiplier-tolerance floor.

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
case). The boundary-active diagnostic is true for this branch, including the
limiting case where the regular component alone already has norm equal to
the radius. This gives a global minimizer of the quadratic model in exact
arithmetic.

A strictly positive computed minimum eigenvalue follows the positive-definite
branch even when it is small relative to the largest eigenvalue; it is not
reclassified as a zero-curvature hard case. A regression with a positive
eigenvalue of `1e-16` and zero gradient checks that the interior minimizer
remains the zero step. The implementation is
experiments/strand_dynamics/cosserat_quadratic_trust_region.py. Tests cover
positive-definite interior and boundary solutions, an indefinite regular
boundary solution, indefinite and positive-semidefinite hard cases, and
invalid/asymmetric inputs. The multiplier search rejects an unresolved
floating-point endpoint rather than silently accepting a radius mismatch.
The symmetry and eigenspace-classification tolerances are scaled by the
Hessian spectral norm, while the hard-case null-gradient tolerance is scaled
by the gradient norm. The multiplier bracket is initialized using both the
Hessian spectral scale and the gradient norm divided by the trust-region
radius. The negative predicted-reduction roundoff allowance is relative to
the magnitudes of the two quadratic-model terms. These choices preserve the
subproblem under common positive scaling of the Hessian and gradient, rather
than imposing an absolute unit-scale floor. Dedicated regressions cover
scales of 1e-16 and 1e16 for positive-definite boundary and indefinite
hard-case systems.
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

## Nonlinear rod hard-case regression

A deterministic three-node curved rod regression now reaches the quadratic trust-region hard-case branch through the nonlinear implicit-Euler reference step. The stress configuration uses a constitutive stiffness multiplier of `1e7` and `dt=0.1 s`; its initial exact objective Hessian has minimum eigenvalue approximately `-2.86619e5`. The test constructs an external generalized force so the scaled residual is orthogonal to the complete minimum-eigenvalue eigenspace, while the regular shifted solution has norm `0.8` times the trust-region radius. The remaining boundary component must therefore be supplied in a minimum-curvature direction by the hard-case solution.

The test checks the residual projection against the same scale-aware null-space tolerance used by the quadratic solver, verifies that the regular component lies strictly inside the radius, and asserts that the nonlinear step records `hard_case=True` with positive predicted reduction. Python unit tests passed with this regression included at head `1e0b88701a45861f21a20b93e243e191c0739569`. This establishes reachability for one constructed nonlinear rod condition, not robustness across a general deformation/material domain.


## Residual-merit trust-region variant and stress screening

The same nonlinear step now has a second trust-region mode. It uses the exact residual Jacobian (H = Dr), which is the exact objective Hessian for this force-form system, and solves the dense least-squares subproblem

\[
\min_{\|p\|\leq\Delta}\frac12\|r+Hp\|^2.
\]

The subproblem is solved by the existing SVD reference implementation, without explicitly forming the normal equations. Its numerical rank and KKT stationarity are recorded. Candidate acceptance uses the actual/predicted reduction in the squared norm of the solver-scaled residual. This merit is algorithmic and depends on the generalized coordinate scaling; it is not a physical energy. The objective-merit trust-region mode remains the default and is unchanged.

A six-case targeted screen compares Gauss–Newton, exact Newton, objective-merit trust region, and residual-merit trust region. It spans curved and helical/twisted rest geometries, two deformation amplitudes, stiffness scales (10^5) and (10^7), mass scales 0.5–2, and time steps 0.05–0.1 s. It is not a full factorial design, and the synthetic stress stiffnesses are not calibrated material data. In all six cases, the initial exact Hessian is indefinite while the Gauss–Newton matrix is positive definite.

With 30 nonlinear iterations and initial trust-region radius 1.0, neither exact Newton nor either trust-region mode converged in the six cases. Residual-merit trust region nevertheless reached lower final residuals than objective-merit trust region in every case, by approximately one to nearly three orders of magnitude. Gauss–Newton converged in three cases and terminated by line-search failure in the other three.

A second run changed only the trust-region initial radius to 0.1. Objective-merit trust region converged in one case and reduced the final residual in all six relative to the radius-1.0 run. Residual-merit trust region still did not converge within 30 iterations, but its final residual was approximately 3.7–16 times lower than in the radius-1.0 run. The radius histories and final six iteration records are retained in the artifact. These measurements demonstrate substantial radius sensitivity; they do not establish 0.1 as a generally optimal radius or prove convergence of either trust-region strategy.

A follow-up run now evaluates the objective-merit exact-Hessian trust-region
reference at initial radii 0.01, 0.1, and 1.0 for each of the same six
stress cases, with the nonlinear iteration budget and all physical parameters
held fixed. The 0.1 result remains the named reference entry so earlier
comparisons retain a consistent baseline. Each radius-specific record
preserves the terminal status, true residual, accepted/rejected steps,
reduction ratios, radius history, exact-Hessian curvature observations,
rollback state, and final-state differences against the 0.1 reference when
both runs converge. This is a targeted radius-sensitivity experiment, not a
factorial search or a parameter-selection guarantee.

The PR #114 Python CI artifact (run 51228838286, six fixed stress cases,
30 nonlinear iterations per run) records the following outcomes:

| Initial radius | Converged cases | Final residuals in case order |
|---:|---:|---|
| 0.01 | 2/6 | 1.584e-12, 1.374e-1, 7.419, 3.233e-12, 3.438e-3, 1.406e-2 |
| 0.1 | 1/6 | 2.217e-12, 6.983e-3, 1.365, 4.799e-4, 1.410e-2, 1.112e-1 |
| 1.0 | 0/6 | 7.812e-1, 5.967, 9.417, 1.685e-2, 5.733e-1, 1.439e-1 |

Only case 0 converged at both 0.01 and 0.1; the normalized position RMS
difference between those converged final states was 7.46e-13, and the
orientation RMS difference was 1.86e-12 rad. Case 3 converged only at 0.01.
No radius converged in cases 1, 2, 4, or 5. Every nonconverged run returned
the original state (rollback preserved). No run entered the quadratic
subproblem hard-case branch. The exact Hessian had negative minimum
eigenvalue at the recorded nonlinear iterations in every case/radius
combination (8–29 such observations per run).

The smaller radii materially improved some outcomes but did not resolve the
stiffest cases. The best radius differed by case: 0.01 gave the smallest
terminal residual in cases 0, 3, 4, and 5; 0.1 did so in cases 1 and 2.
Even the smallest terminal residual is not convergence unless the configured
mixed residual tolerance is met. These outcomes therefore support radius
sensitivity, not a universal preferred radius. In particular, the results do
not isolate radius choice as the sole cause: repeated negative curvature and
the very different stiffness-to-mass/time-step combinations remain coupled
factors. The artifact retains per-iteration acceptance/rejection and radius
histories for follow-up diagnosis.

A follow-up diagnostic extends the same six cases to iteration budgets 60 and
100 while retaining the 30-iteration results as the baseline. For each
extended budget it repeats objective-merit exact-Hessian trust region at all
three initial radii and residual-merit trust region at the 0.1 reference
radius. The purpose is to distinguish a hard iteration cap from persistent
stagnation and to compare objective decrease against nonlinear residual
decrease under identical initial states and physical parameters. A larger
budget is diagnostic only: it is not a convergence fix, and failure or
rollback remains an explicit outcome.

The follow-up artifact labels the inner-solve diagnostic explicitly:
Gauss--Newton and exact Newton report the recomputed linear-system relative
residual, whereas the dense trust-region reference reports the normalized
KKT stationarity residual of its quadratic subproblem. These quantities are
not interchangeable and are not combined under a generic "linear residual"
claim. The nonlinear residual remains the common outer convergence metric.

The already-recorded 30-iteration comparison gives an additional reason for
the budget study: residual-merit trust region did not converge in any of the
six cases, but its terminal residual was lower than objective-merit radius
0.1 in each of the five cases where the objective-merit run also failed.
The absolute-residual improvement factors were approximately 13.9, 530.8,
1.56, 120.7, and 987.1 for cases 1, 2, 3, 4, and 5 respectively. Case 0 is
not counted in this comparison because objective-merit trust region
converged there while residual-merit trust region did not. These are
finite-budget terminal-residual comparisons, not convergence-rate or
solution-quality guarantees. They motivate checking whether longer runs
continue to contract the true residual or merely accumulate objective
decrease without reaching the nonlinear stopping criterion.

The ordinary-condition unit test verifies that residual-merit trust region converges to the same small-system rod step as Gauss–Newton within the configured tolerances. The stress matrix is a separate diagnostic: the absence of convergence within its 30-iteration cap is retained as a failure outcome, not hidden by accepting a merely reduced residual. The dedicated nonlinear hard-case test remains separate; none of the six screening cases entered that branch.

## Remaining work

1. Evaluate the matched ordinary and stiff/deformed cases, including the
   trust-region behavior on indefinite exact Hessians and near-singular
   tangents. The current ordinary-case study is a baseline, not sufficient
   evidence of robustness in those regimes.
2. The nonlinear rod trust-region reference has deterministic
   candidate-chart rejection/radius-exhaustion rollback coverage and a
   constructed nonlinear rod regression for the quadratic hard-case branch.
   The remaining work is to broaden these checks across rest geometry,
   deformation amplitude, stiffness-to-mass ratio, and timestep.
3. Inspect true residuals, accepted/rejected candidates, radius history,
   linear algebra cost, and final-state differences. Do not infer a general
   convergence guarantee from a finite parameter sweep.

The dense implementations are small-system research references. Their cost
is not a proposed real-time method.


## KKT stationarity scaling correction (2026-12-22)

The nonlinear reference previously used an objective-change scale to assess the quadratic subproblem stationarity residual. That scale combined ||g|| ||p|| and ||H|| ||p||^2, which have objective units, while ||Hp + g + lambda p|| has gradient units. The diagnostic also divided the stationarity norm by the nonlinear residual norm, which was not the scale used by the acceptance check.

The corrected objective-model scale is

\[
s_{\mathrm{obj}} = \|g\|_2 + (\|H\|_2 + |\lambda|)\|p\|_2.
\]

The reported relative KKT stationarity is ||Hp+g+lambda p|| / s_obj.

For the residual least-squares model, with Jacobian J, residual r, and multiplier lambda, the corresponding scale is

\[
s_{\mathrm{res}} = \|J^T r\|_2 + (\|J\|_2^2 + |\lambda|)\|p\|_2.
\]

These scales follow directly from the respective KKT stationarity equations and have matching units. The same scale is used for acceptance and diagnostic reporting. A positive machine-tiny floor only prevents division by zero; it is not an absolute convergence tolerance. The scales are backward-error-style normalization choices, not rigorous floating-point error bounds or guarantees of nonlinear convergence.


## Multiplier-resolution-limited indefinite subproblems (2026-12-23)

A further trust-region diagnostic exposed a finite-precision case distinct from
the exact hard case. For an indefinite Hessian, the secular multiplier is
bounded below by `-lambda_min(H)`. When the null-eigenspace gradient component
is nonzero but the required multiplier increment is smaller than one
representable spacing at that lower bound, the exact boundary root lies
between adjacent floating-point numbers. Bisection then cannot produce a
boundary-feasible step at the requested relative radius tolerance.

The reference solver now evaluates the first representable multiplier above
the PSD-shift boundary. If its step is already feasible while the regular
component at the boundary is inside the radius, the root is unresolvable in
the multiplier representation. The solver uses a boundary step in the
minimum-eigenspace, oriented opposite the projected gradient, and records
`multiplier_resolution_limited` separately from the exact `hard_case`
classification. The distinction is retained in per-iteration study output.
This is a finite-precision approximation to the quadratic subproblem, not an
assertion that the projected gradient is mathematically zero.

A deterministic diagonal regression with Hessian eigenvalues
`(-1e12, 1, 2)`, gradient `(3e-8, 1e6, 0)`, and radius `0.1` exercises
the representability limit: the old multiplier bisection cannot resolve the
boundary root, while the revised branch returns a feasible boundary step and
satisfies the scaled KKT checks. This synthetic regression validates the
failure mechanism and its handling; it does not by itself establish that the
specific five-node stress case has the same spectral values. The six-case
study must be rerun to determine whether the observed case-5 failure is
removed and whether any new failure modes appear.


## Secular-root resolution beyond the first multiplier increment (2026-12-23)

The first multiplier-resolution fix only recognized the special case where the
first representable multiplier above the PSD-shift lower bound already yielded
a feasible step. A separate synthetic regression showed that this is not
sufficient: the secular root can lie between two adjacent representable
multipliers several ULPs above the lower bound. In that case the first
representable increment is still infeasible, but the next representable
endpoint can overshoot the trust-region radius by much more than the requested
relative radius tolerance.

For example, with
`H = diag(-1e12, 1, 2)`, radius `0.1`, and a gradient component chosen so
that the required multiplier increment is 10.5 ULPs at the lower bound, the
previous bisection terminates between adjacent multipliers with a feasible
endpoint whose step norm is approximately `0.0954545`. The ideal secular
root is not representable as a single binary64 multiplier.

The follow-up solver path now attempts a boundary step in the numerically
null eigenspace when (a) the multiplier bisection proves that the secular root
is between adjacent representable values, (b) the regular shifted component
lies inside the radius, and (c) the resulting scaled KKT stationarity residual
is no greater than the requested relative tolerance. It is therefore a
backward-error-qualified approximation, not an exact KKT solution. The
result remains explicitly tagged as
`multiplier_resolution_limited`; the exact `hard_case` flag remains false
when the projected gradient is nonzero. If the regular component is outside
the radius or the scaled stationarity test fails, the solver still reports a
failure with the adjacent multiplier endpoints and radius gap.

The new regression places the secular root halfway between the 10th and 11th
representable increments and checks feasibility, boundary activity, the
separate diagnostic classification, predicted reduction, and scaled KKT
residual. The six-case Rod matrix must still be rerun: this constructed
near-hard case is a controlled numerical regression, not evidence that the
five-node case-5 failure has been resolved.


## Shifted secular multiplier parameterization (2026-12-23)

The six-case artifact at PR #117 head `866435d36108b0bdf7b5cc8bd416de120bed8d2d`
shows that the adjacent-multiplier failure persists in the actual five-node
helical/twisted case. At initial radius 0.1, iteration 3 fails with adjacent
absolute multipliers 4.9959307320457684 and 4.9959307320457693; the feasible
endpoint is short of the requested radius by \(1.199457\times10^{-13}\),
or \(1.199457\times10^{-12}\) relatively. The multiplier-resolution
fallback is not activated. The constructed 10.5-ULP test therefore did not
reproduce the actual Rod subproblem's complete failure geometry.

The underlying numerical issue is the parameterization of the secular solve.
Bisection in the absolute multiplier \(\lambda\) loses resolution when
\(\lambda\approx-\lambda_{\min}(H)\): adding a small positive shift
to the large lower bound rounds away the shift. The secular equation depends
on the shifted eigenvalues
\[
d_i=\lambda_i(H)-\lambda_{\min}(H),\qquad
p_i=-\frac{g_i}{d_i+\mu},\quad \mu=\lambda+\lambda_{\min}(H),
\]
for an indefinite Hessian. Solving directly for the nonnegative offset
\(\mu\) avoids representing the sum of two differently scaled
quantities during bisection. The absolute multiplier remains available for
reporting, while the offset is retained separately as `multiplier_shift`.
The stationarity diagnostic is evaluated in the eigencoordinates using
`d_i + multiplier_shift`, rather than reconstructing the small shift by
subtracting two nearly equal absolute multipliers.

This is a numerically stable parameterization of the same secular equation,
not a relaxation of the radius or KKT tolerances. The legacy
`multiplier_resolution_limited` fallback remains a separately flagged
last-resort path if the offset itself reaches floating-point resolution.
The 10.5-ULP synthetic regression now checks that the offset is resolved
without invoking that fallback. The full six-case matrix, especially the
five-node \(2\times10^7\) stiffness-to-mass case, is the required
implementation-level validation; no convergence claim follows from the
synthetic test alone.


## Trust-region boundary refinement after early tolerance termination (2026-12-23)

The first shifted-multiplier implementation stopped bisection as soon as the
feasible endpoint was within the requested relative radius tolerance. That
satisfied the solver's (10^{-12}) default tolerance but could return a
noticeably less accurate boundary point than the available binary64
parameterization allowed. In the 10.5-ULP synthetic case, the returned norm
was (0.09999999999994963) for radius (0.1), a gap of
(5.0376\times10^{-14}). This met the configured relative tolerance but
failed the regression's tighter boundary-accuracy assertion.

The refined solve no longer treats the requested tolerance as an early-stop
criterion. Since the shifted spectrum (D) is positive semidefinite,
[
\left\| (D+\mu I)^{-1}g \right\|_2
\le \frac{\|g\|_2}{\mu}.
]
Thus (mu_{\mathrm{upper}}=\|g\|_2/\Delta) is a feasible upper bracket
for the trust-region radius (Delta). Starting from this bound avoids the
large, irrelevant spectral-scale bracket used previously. Bisection continues
until the lower and upper shifts are adjacent representable binary64 values.
The feasible endpoint is accepted only when its radius gap is no greater than
the requested relative tolerance; otherwise the existing resolution-limited
failure path is used. The iteration budget remains an explicit failure bound.

This changes neither the quadratic model nor the KKT/radius tolerance. It
uses the representable shift interval more fully before deciding whether the
requested accuracy is attainable. The 10.5-ULP regression is retained as the
direct check of this boundary-accuracy behavior. The six-case nonlinear Rod
matrix remains a separate implementation-level validation.


## Focused radius refinement for the five-node high-stiffness case (2026-12-23)

The six-case screen shows that the five-node helical/twisted case
(stiffness-to-mass scale `2e7`, `dt=0.1 s`) is strongly sensitive to the
initial trust-region radius. At radius `0.01`, the objective-merit method
reaches a raw residual of approximately `2.14e-10` by the 60-iteration
screen, but later exhausts the minimum radius without satisfying the scaled
nonlinear stopping criterion. At radius `0.1`, both objective- and
residual-merit methods remain unconverged at 100 iterations.

A focused follow-up now evaluates initial radii
`0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02` for both objective and residual
merit at a 100-iteration budget. For each merit mode, the two radii with
the smallest raw terminal nonlinear residual are then rerun at budgets 200 and
500. All runs use the same five-node initial state, constitutive and mass
scales, timestep, residual tolerances, and solver implementation. The
selection rule and all per-run diagnostics are exported in the CI artifact.

This is a targeted radius/budget sensitivity experiment, not a factorial
study or a parameter-selection guarantee. Raw residual, scaled residual,
accepted/rejected steps, radius exhaustion, and inner KKT stationarity must
be interpreted separately. Increasing the iteration budget is diagnostic;
it is not accepted as a convergence fix by itself.


## Focused high-stiffness radius sweep results and symmetry diagnosis (2026-12-23)

The six-radius follow-up completed in CI for the five-node helical/twisted case
(`stiffness_scale=1e7`, `mass_scale=0.5`, ratio `2e7`, `dt=0.1 s`).
None of the tested runs met the nonlinear stopping criterion.

- Objective merit at initial radii `0.01` and `0.0075` reached raw residuals
  `2.14272e-10` and `4.74957e-10`, respectively, but terminated with
  `trust_region_radius_exhausted` at minimum radius `1e-10`. Their scaled
  residuals remained `6.81473e-8` and `1.51056e-7`.
- Residual merit at initial radii `0.01` and `0.02` reached raw residuals
  `3.62469e-5` and `1.72036e-5` at 200 iterations, and
  `3.44665e-5` and `1.62245e-5` at 500 iterations. These remain
  `nonlinear_iteration_limit` outcomes, not convergence.
- All recorded inner trust-region KKT relative stationarity residuals were
  below approximately `5.5e-16`; no multiplier-resolution-limited steps
  were recorded.
- The objective-merit run at initial radius `0.005` stopped at iteration 1
  with `hessian must be symmetric to numerical precision`. The exact-Hessian
  assembly's guard currently permits relative infinity-norm asymmetry up to
  `2e-9), while the quadratic subproblem solver applies a much tighter
  `100 eps` spectral-norm check. This is a concrete tolerance-contract
  mismatch, but the actual matrix asymmetry and its component of origin must
  be measured before changing either threshold or symmetrizing any matrix.

The follow-up adds per-component and final-matrix symmetry diagnostics to the
next artifact, including the world elastic Hessian, SO(3) chart-curvature
term, chart-transformed elastic Hessian, constant inertial/damping Hessian,
and scaled assembled Hessian. The subproblem failure record also exports the
spectral-norm asymmetry. These are diagnostic-only changes; they do not relax
the symmetry requirement or alter the Hessian.

The present evidence therefore separates (i) a well-solved quadratic
subproblem when a symmetric input is accepted, from (ii) outer nonlinear
stagnation/radius collapse, and (iii) one unresolved exact-Hessian symmetry
failure. No general trust-region convergence claim is justified.



## SO(3) chart-curvature symmetry evaluation (2026-12-23)

The diagnostic artifact at PR #120 head `f0ac4e5caacfa3778cb2e9de8bfd05b485ec4eb6` isolated the high-stiffness symmetry rejection to the SO(3) chart-curvature term. At the second nonlinear iterate of the five-node helical/twisted case (stiffness-to-mass ratio \(2\times10^7\), \(dt=0.1\,s\), initial radius \(0.005\)), the component relative infinity-norm asymmetries and final relative spectral-norm asymmetry were:

- World elastic Hessian: \(1.075\times10^{-16}\).
- SO(3) chart-curvature term: \(2.299\times10^{-8}\).
- Chart-transformed elastic Hessian: \(4.758\times10^{-14}\).
- Constant inertial/damping Hessian: \(2.294\times10^{-21}\).
- Final scaled Hessian: \(5.746\times10^{-14}\).

The trust-region quadratic solver requires relative spectral asymmetry no greater than \(100\epsilon\approx2.220\times10^{-14}\). The assembled matrix therefore failed despite the world elastic Hessian and constant term being symmetric to near roundoff. This is not a reason to relax the solver's symmetry contract.

For the SO(3) left Jacobian \(J(\phi)\), the Maurer--Cartan identity gives, for directions \(a,b\in\mathbb R^3\),

\[
D J(\phi)[b]a-D J(\phi)[a]b
=-(J(\phi)a)\times(J(\phi)b).
\]

The previous chart correction evaluated one directional derivative and a separate connection cross-product term. Those terms cancel an antisymmetric component analytically, but their separate floating-point evaluation left a measurable residual. The same exact bilinear form can instead be written as

\[
C_{ab}
=\frac12 g^T\left(DJ(\phi)[b]a+DJ(\phi)[a]b\right),
\]

which is symmetric by construction and is algebraically equivalent to the connection-corrected expression. The implementation now evaluates this symmetric bilinear form directly. It does not symmetrize an assembled Hessian, modify tolerances, or regularize the matrix.

Regression coverage checks the Maurer--Cartan identity and equivalence to the connection form, then reproduces the five-node high-stiffness second-iterate matrix and verifies that it passes the existing (100\epsilon) quadratic-solver symmetry guard. This correction addresses the chart-curvature assembly defect only. The separate outer nonlinear stagnation/radius-exhaustion cases remain unresolved; no convergence claim follows from the symmetry fix.


## Trust-region iteration-history delta diagnostics (2026-12-23)

A source review found that the trust-region history recorded `increment_change_norm` and `candidate_increment_unchanged` after committing an accepted candidate to the current increment. Consequently, every accepted record falsely reported a zero increment change and an unchanged candidate. Rejected records were measured against the pre-trial increment, so the same fields had inconsistent semantics depending on acceptance.

The candidate-minus-current delta and exact-equality flag are now computed before the acceptance update and then stored unchanged. Regression assertions cover accepted objective/residual steps and a rejected chart-limit trial. Existing CI artifacts remain valid for their residual, reduction, radius, and KKT fields, but their two increment-change fields must not be interpreted for accepted steps.


## Exact-Hessian CI smoke scope correction (2026-12-23)

PR #121 and #122 both completed unit tests and the preceding strand/Cosserat smoke commands, but their Python PR workflow was cancelled while running `run_cosserat_implicit_exact_hessian_study --smoke`. The workflow job has a hard `timeout-minutes: 10`; the log shows the extended exact-Newton/Gauss--Newton study still executing at the timeout. This was a CI workload/scope mismatch, not a test assertion failure.

Inspection showed that the CLI's `--smoke` flag reduced only the ordinary comparison case list. It still ran the full indefinite-curvature probe, six-case globalization matrix (including 60/100/200/500-iteration follow-ups and radius grids), and six-case multi-step residual-merit fallback matrix. Those are research sweeps, not bounded smoke checks.

The smoke path runs the two ordinary comparison cases and one targeted five-step helical/twisted residual-merit fallback case. The targeted case enables the Decimal objective oracle and records current-iterate plus roundoff-limited candidate discrepancies. The indefinite-curvature probe and six-case globalization matrix remain excluded from smoke and retain focused unit-test/full-study coverage. The full non-smoke invocation still executes and exports all six fallback cases and the full globalization matrix. CI requests one timed repeat because smoke validates execution and outcome, not timing statistics; full studies retain their configurable repeated measurements. The job timeout is 15 minutes to accommodate this bounded additional nonlinear case plus the existing rod and XPBD studies.

This changes CI scope, not solver mathematics or research acceptance. The extended parameter matrices remain required research evidence and are not considered complete merely because the smoke workflow passes.
