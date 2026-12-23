# Roundoff-limited residual-merit fallback for implicit Cosserat rod steps

## Objective and trigger

The implicit-Euler Newton system is assembled from the objective

\[
\Phi(\delta)=\tfrac12\delta^T A\delta-\delta^T b+\Delta t^2 E_{\mathrm{elastic}}(\delta),
\]

with scaled residual \(r\) and predicted decrease \(d_{\mathrm{pred}}\). When the predicted decrease is below the objective-evaluation roundoff estimate, an Armijo comparison of two nearby objective values is not numerically decisive.

The current estimator uses

\[
\epsilon_{64}=\operatorname{eps}(\texttt{float64}),\qquad
k=2n_{\mathrm{dof}}+128n_{\mathrm{elem}}+3,\qquad
\eta=k\epsilon_{64},\qquad
\widehat\gamma=\frac{\eta}{1-\eta},
\]

and

\[
E_{\mathrm{obj}}=\widehat\gamma
\left(
\tfrac12\sum |\delta\odot(A\delta)|
+\sum |\delta\odot b|
+|\Delta t^2E_{\mathrm{elastic}}|
\right).
\]

The code uses NumPy's \(\epsilon_{64}\), which is twice the conventional unit roundoff \(u=\epsilon_{64}/2\). Thus the implemented first-order factor is \(\gamma_{2k}\) when expressed using the standard unit-roundoff notation, not \(\gamma_k\). Here \(n_{\mathrm{dof}}\) is the number of free generalized coordinates and \(n_{\mathrm{elem}}\) is the number of rod elements. The coefficient 128 per element is an empirical operation budget; this expression is not a formal error bound for every floating-point operation or BLAS/LAPACK implementation.

## Acceptance rule

For a line-search candidate with step length \(\alpha\), the residual-merit fallback accepts only when both conditions hold:

\[
|\Phi(\delta)-\Phi(\delta+\alpha p)|
\leq E_{\mathrm{obj}}(\delta)+E_{\mathrm{obj}}(\delta+\alpha p),
\]

and

\[
\|r(\delta+\alpha p)\|
\leq (1-c\alpha)\|r(\delta)\|,
\]

where \(c\) is the configured Armijo coefficient. The first condition requires the objective difference to be unresolved at the estimated roundoff scale. The second requires an independently measured contraction of the solver-scaled residual.

The fallback previously rejected every roundoff-limited candidate after the first, full-length line-search trial without evaluating its residual. That restriction has been removed. Backtracked candidates now use the same two acceptance conditions with their actual \(\alpha\). This does not weaken the residual contraction requirement: the required decrease remains proportional to the accepted step length.

## Backtracked-fallback regression

The targeted five-node helical/twisted case uses deformation scale 0.5, zero initial velocity, constitutive stiffness scale \(10^5\), mass scale 2, linear density gradient \(g=+0.5\), \(\Delta t=0.01\) s, and final time 0.05 s.

An earlier hosted-runner execution accepted a fourth-step backtracked candidate with \\(\\alpha=0.5\\), followed by two converged steps and completion at 0.05 s. That execution demonstrated the intended backtracked-fallback path, but completion was not reproducible across later hosted-runner executions. The current study therefore treats this case as a diagnostic of fallback acceptance and convergence/failure behavior, rather than asserting that the requested horizon must always complete. The later execution and its quantitative residual/objective conflict are recorded in the multi-step sensitivity section below.

## Multi-step sensitivity screen

The targeted six-case screen varies:
- curved versus helical/twisted rest geometry;
- deformation scale 0.5 or 1.0;
- zero versus nonzero initial velocity;
- stiffness scale \(10^5\) or \(10^7\);
- mass scale 0.5, 1, or 2;
- linear density gradient \(g=\pm0.5\);
- final time 0.05 or 0.1 s, with fixed \(\Delta t=0.01\) s.

Across the six cases at the earlier validated head, 50 fallback acceptances were recorded. The total requested horizon comprised 40 steps; 8 steps completed. One helical/twisted case completed all five requested steps, including two accepted half-length fallback steps. This completion was not robust across subsequent hosted-runner executions. At the later Python 3.12.16 / NumPy 2.5.5 run, the same target case completed three of five steps and failed at step four with `line_search_failed`. The half-length candidate reduced the residual from (4.9815354\times10^{-9}) to (2.4102979\times10^{-9}), but its objective increase was (3.4278\times10^{-17}), exceeding the combined empirical objective-error estimate (2.1883\times10^{-17}) by a factor of about 1.57. The full-step residual was smaller still ((1.6108\times10^{-10})), but objective Armijo rejected that step. The solver rolled back to the last valid state. At that stage this was interpreted as a residual/objective globalization conflict near stationarity, and the available evidence did not isolate an error-estimator defect. The later independent Decimal study supersedes that interpretation: the old production-objective error estimate was undercovered, so the objective increase could not be judged reliably against the previous estimate. The backtracking correction alone was insufficient; the objective arithmetic estimate also required correction.

## Independent objective-arithmetic reference

The objective assembly retains a diagnostic scalar reference accumulated with
Python's math.fsum. It sums the already evaluated inertial products,
force-work products, and per-edge shear/stretch and bend/twist energy values.
This isolates scalar summation sensitivity for those rounded inputs, but does
not independently evaluate the products or the block matrix-vector operation.

An opt-in research path now evaluates the same assembled objective using
120-digit decimal.Decimal arithmetic. Every binary64 matrix coefficient,
increment, right-hand-side value, timestep, and per-edge energy value is
converted exactly with Decimal.from_float. The reference independently
recomputes the symmetric block-tridiagonal matrix-vector product, the
quadratic and linear products, the energy-term sum, and the final objective
combination. It reports the production-objective error and the math.fsum
error relative to this Decimal result. This path is disabled by default and
does not affect the nonlinear solver's objective or acceptance decisions.

The Decimal oracle is independent of NumPy's block matrix-vector and scalar
reduction order, but it is not an exact real-arithmetic evaluation of the
physical objective: the assembled matrix coefficients, force vector, and
per-element constitutive energy values are still binary64 inputs. In
particular, it does not bound errors in SO(3) functions, constitutive
contractions, element-energy evaluation, or matrix assembly. It is therefore
a higher-accuracy arithmetic reference for the assembled binary64 data, not
a formal floating-point error theorem.

A regression uses straight and curved rods with 3, 5, 9, 17, and 33 nodes,
variable density, several stiffness scales, nonzero increments, and multiple
initial-velocity scales. It compares the total production-objective error
against the existing operation-count estimate, while separately retaining
the original math.fsum accumulation check. A small integer-valued block
system also checks the lower-block orientation and exact Decimal result.
Passing these cases supports the estimator only on this constructed matrix
and Python/NumPy execution path.

The Decimal oracle can also be enabled on the nonlinear implicit-Euler step.
In this mode, every current Newton iterate is evaluated against the Decimal
reference, and every roundoff-limited line-search candidate is evaluated as
well, whether the candidate is accepted or rejected. The iteration history
records current/candidate Decimal discrepancies and their ratios to the
corresponding operation-count estimates. The six-case multi-step residual-merit research matrix enables this mode and
reports maximum current-iterate, candidate, and math.fsum error ratios. The
default solver path leaves this diagnostic disabled. The full six-case matrix
has now been executed with the revised estimator; its results and remaining
nonlinear convergence failures are summarized below.

The targeted five-node helical/twisted case isolated the previous estimator's
undercoverage: the old Decimal-error/estimate ratio reached 3.8853 for a
current iterate and 1.2473 for a roundoff-limited candidate. The old
math.fsum-error ratio reached 3.8859, while the NumPy-versus-fsum scalar
accumulation difference was only 6.78e-21. This showed that scalar reduction
order alone was not the dominant error source.

After replacing the cancellation-prone inertial component envelope with the
row-wise absolute block-product sum and counting the block matvec work, the
same target case completed all five requested steps. It recorded 18
residual-merit fallback acceptances and no rollback. The maximum corrected
Decimal-error/estimate ratios were 2.01e-4 for current iterates and 1.60e-4
for candidates; the maximum math.fsum ratio was 3.46e-4. The revised estimate
is conservative by roughly 5,000x on this case. This is an observed margin,
not a formal guarantee, and the 128-operation-per-segment energy-evaluation
allowance remains empirical. The full six-case matrix has since been rerun
with the revised estimator; see the matrix results below.

## Remaining validation

1. Classify the six-case globalization comparison, including the effects of trust-region initial radius and iteration budget. The initial comparison is complete; the focused high-stiffness case still needs a stopping-criterion and radius-floor diagnosis.
2. Determine why the objective trust-region reaches the configured radius floor after the nonlinear residual is already small in some high-stiffness cases. Inspect predicted/actual reduction, residual contraction, radius update, and the exact stopping test before changing any threshold.
3. Expand the fallback and globalization matrices to additional rest-curvature/twist families, velocity fields, density gradients, final times, and stiffness/mass ratios.
4. Keep contact and self-contact excluded until contact-free rod validation is complete.

The matrix is a targeted screening set, not a full factorial experiment. Its synthetic stiffness scales are numerical stress parameters, not calibrated material constants. The results do not imply a general convergence theorem or a formal floating-point error guarantee.


## Objective roundoff estimator undercoverage (2026-12-23)

The targeted five-node helical/twisted smoke case (stiffness scale 1e5, mass
scale 2, density gradient +0.5, dt=0.01 s) enabled the per-iteration Decimal
oracle. With the previous estimator, the maximum observed production-objective
error divided by the estimate was 3.8853; the corresponding math.fsum error
ratio was 3.8859. A roundoff-limited candidate reached 1.2473. The case
completed three of five requested steps and then terminated with a recognized
line-search failure.

The NumPy-objective versus math.fsum accumulation difference at the terminal
iteration was only 6.78e-21, while the production objective differed from the
Decimal reference by 4.25e-17. Thus scalar reduction order alone cannot explain
the observed discrepancy. The larger error is introduced before the final
scalar reduction, in the block matrix-vector/product path and/or the elastic
term arithmetic.

Source inspection found two weaknesses in the prior estimate:

1. Its inertial absolute-component sum used |delta_i (A delta)_i|. This can
   collapse under cancellation inside a row of A delta, even when the sum of
   absolute matrix products is large.
2. Its operation count included the dot products and a per-element allowance,
   but omitted the explicit diagonal/lower/upper block matrix-vector work and
   undercounted the two dot-product reductions.

The revised component envelope uses

\[
\frac12\sum_i |\delta_i|\sum_j |A_{ij}| |\delta_j|
\]

for the inertial quadratic contribution, with the RHS and per-edge elastic
terms accumulated separately. The operation count now includes the actual
block-tridiagonal matvec structure, both dot products, energy-term summation,
the final scalar combination, and retains the existing 128-operation-per-
segment energy-evaluation allowance. The latter remains empirical; this is
not a formal bound for constitutive evaluation or arbitrary floating-point
implementations.

A cancellation regression uses the matrix [[1,-1],[-1,1]] and increment
(1,1): A delta is exactly zero, but the absolute product envelope is 2. The
updated estimator must now be checked against the same Decimal configurations
and the targeted nonlinear candidate history before it can be accepted.


The revised targeted smoke completed all five requested steps (maximum 15
Newton iterations in step 1; 6 in each later step) with 18 residual-merit
fallback acceptances and no rollback. Across the current and candidate
iterates, the maximum observed Decimal-error/estimate ratio was
\(2.01\times10^{-4}\); the maximum math.fsum ratio was
\(3.46\times10^{-4}\). The estimate therefore covered all measured
arithmetic discrepancies in this target case by a large margin. This is
conservative, not a formal guarantee: the 128-operation-per-segment
constitutive-energy allowance remains empirical, and the full six-case
matrix has not yet been rerun with the revised estimator.

The targeted smoke now asserts that all recorded current/candidate Decimal
and math.fsum error ratios remain at most one (with a small comparison
tolerance), so a future regression in this case fails CI rather than merely
appearing in an artifact.


## Full six-case matrix after estimator correction (2026-12-23)

The dedicated full-matrix run executed all six parameter cases and all 40
requested time steps with the revised objective roundoff estimator and the
per-iteration Decimal oracle.

- Completed steps: 8/40.
- Failed steps: 5, all `nonlinear_iteration_limit` at the 35-iteration cap.
- Rollback was preserved for every failed step.
- Total accepted residual-merit fallback decisions: 83.
- Backtracked residual-merit fallback decisions: 0; all accepted fallback
  candidates used full steps.
- The helical/twisted case at stiffness scale 1e5 and mass scale 2 completed
  all five requested steps. The other five cases each had one failed step.

Across the complete six-case matrix, the maximum observed ratios of Decimal
error to the revised estimate were:

| Quantity | Maximum ratio |
|---|---:|
| Current objective | 1.0663e-3 |
| Candidate objective | 3.0558e-4 |
| Current math.fsum reference | 4.3268e-4 |
| Candidate math.fsum reference | 2.8770e-4 |

Thus the revised estimate covered all measured arithmetic discrepancies in
this screening matrix. The smallest coverage margin was approximately 938x
(the reciprocal of the maximum current-objective ratio). This remains an
empirical result for these cases and this Python/NumPy path, not a formal
floating-point guarantee.

The remaining failures exhibit distinct local residual contraction:

| Case | Failed step | Final relative residual | Tail contraction factor |
|---|---:|---:|---:|
| Curved, stiffness 1e5, mass 1 | 1 | 1.5054e-8 | 0.6683 |
| Curved, stiffness 1e7, mass 0.5 | 2 | 4.7169e-4 | 0.9290 |
| Curved, stiffness 1e7, mass 2 | 1 | 6.5456e-8 | 0.6967 |
| Helical, stiffness 1e7, mass 1 | 2 | 1.4327e-7 | 0.6920 |
| Helical, stiffness 1e7, mass 0.5 | 2 | 1.6899e-5 | 0.9442 |

The contraction factors are geometric means over the final five observed
residual ratios. They are not asymptotic convergence proofs. Three cases
show relatively steady contraction around 0.67--0.70; two high-stiffness,
low-mass cases contract much more slowly, around 0.93--0.94. The latter
helical case also reported a Gauss--Newton condition estimate of
3.26e7; other high-stiffness cases reported estimates between 1.26e7 and
1.87e7. One curved high-stiffness case used repeated half-step objective
Armijo acceptance and had no recorded condition estimate.

These results change the interpretation of the remaining failures: objective
roundoff undercoverage is no longer supported as their cause in this matrix.
The residual histories instead indicate iteration-budget-limited local
convergence, with materially slower contraction in the high-stiffness,
low-mass cases. The next comparison is the already-defined six-case
Gauss--Newton / exact-Newton / trust-region matrix with larger iteration
budgets; no production iteration cap should be raised solely from these
observations.


## Six-case globalization comparison (2026-12-23)

The dedicated comparison uses identical geometry, initial state, mass and
stiffness scales, gravity, timestep, and nonlinear stopping tolerances for
Gauss--Newton, exact Newton, objective trust-region, and residual trust-region.
The six cases are a targeted screening set, not a factorial experiment.
Trust-region initial radii were 0.01, 0.1, and 1.0; the objective trust-region
was also rerun with iteration budgets 60 and 100. The focused five-node
helical/twisted high-stiffness case was extended to budgets 200 and 500.

At the standard 30-iteration budget:

- Gauss--Newton converged in 3/6 cases. The other three ended with
  `line_search_failed`; the residuals at failure were already small in two
  cases (relative residuals 4.07e-9 and 3.69e-8), but the solver did not
  certify convergence.
- Exact Newton converged in 0/6 cases. Four cases reached the nonlinear
  iteration limit; two helical high-stiffness cases stopped earlier because
  the recomputed exact linear residual check failed.
- Objective trust-region converged in 1/6 cases at the reference radius 0.1.
  The curved case with stiffness 1e5, mass 1 converged in 22 iterations with
  relative residual 5.60e-10. The other five cases did not converge within
  30 iterations.
- Residual trust-region converged in 0/6 cases. Its best standard-budget
  relative residual was 2.44e-2 in the moderate-stiffness helical case; the
  worst cases remained near their initial residual scale.

Increasing the objective trust-region budget and selecting the initial radius
materially changed the result:

| Case | radius 0.01 | radius 0.1 | radius 1.0 |
|---|---:|---:|---:|
| Curved, k=1e5, m=1 | 18 iterations, converged | 22, converged | 49, converged |
| Curved, k=1e5, m=0.5 | 45, converged | 34, converged | 78, converged |
| Curved, k=1e7, m=2 | radius exhausted at 77 | radius exhausted at 74 | not converged at 100 |
| Helical, k=1e5, m=2 | 29, converged | 35, converged | radius exhausted at 71 |
| Helical, k=1e7, m=1 | radius exhausted at 63 | not converged at 100 | not converged at 100 |
| Helical, k=1e7, m=0.5 | radius exhausted at 69 | not converged at 100 | not converged at 100 |

The converged objective-trust-region runs achieved relative residuals below
(6.6\times10^{-10}). A radius-exhausted status must not be relabeled as
convergence: in the focused helical case, radius 0.01 reached relative
residual (7.42\times10^{-8}), but the radius fell to (10^{-10}) and the
configured minimum-radius termination fired. Increasing the iteration budget
from 200 to 500 did not change that outcome. At radii 0.0075 and 0.01, the
objective merit also showed very large negative minimum reduction ratios
(-5.28e4 and -8.90e6), indicating intermittent severe disagreement between
the local quadratic prediction and actual objective change.

For the same focused helical case, residual trust-region at the two selected
radii (0.01 and 0.02) reduced the relative residual to 1.15e-2 and 5.15e-3
after 500 iterations, respectively, but did not satisfy the nonlinear
stopping criterion. Its inner trust-region KKT stationarity residual remained
around (10^{-16}), so the observed bottleneck is not the accuracy of the
trust-region subproblem solve. It is the outer nonlinear model/acceptance
trajectory under this stress condition.

Across the six cases, the initial exact Hessian had negative minimum
eigenvalues, while the Gauss--Newton approximation had positive minimum
eigenvalues. This is consistent with the expected distinction between an
indefinite exact tangent and a PSD Gauss--Newton approximation, but does not
by itself prove that negative curvature causes a particular solver failure.
The objective trust-region successfully converged in some cases despite
recording negative-curvature iterations. No hard-case steps were recorded
in this screening matrix.

The mechanical energy change was negative on converged cases and zero in
the returned result for failed cases, consistent with the solver's rollback
contract. The zero value on failure is not evidence of physical energy
conservation; it reflects that the attempted state was not committed. The
matrix records inner KKT residuals but does not yet provide a sufficiently
detailed per-candidate physical-energy/residual audit for all rejected steps.

The comparison therefore supports three limited conclusions:

1. Gauss--Newton is the most reliable baseline on this six-case set, but its
   line-search failures at high stiffness remain unresolved.
2. Objective trust-region can recover convergence for some indefinite exact
   Hessians, provided the initial radius and iteration budget are suitable.
   The high-stiffness cases expose a radius-floor/acceptance issue that must
   be diagnosed rather than hidden by raising the iteration cap.
3. Residual trust-region is not competitive on the focused high-stiffness
   case under the tested formulation and radius selection. Its small inner
   KKT residual does not translate into adequate outer nonlinear convergence.

These are empirical observations for synthetic stress parameters and this
Python reference implementation. They are not a general convergence result,
a material calibration, or a reason to change production solver defaults.


## Objective trust-region ratio near the objective roundoff floor (2026-12-23)

The full globalization artifact exposed a second roundoff-sensitive path in
the exact-Hessian objective trust-region reference. In the focused five-node
helical/twisted case (stiffness scale 1e7, mass scale 0.5, dt=0.1 s), iteration
63 had an objective value near -3.248e-4, an actual objective difference of
-5.421e-20, and a predicted objective reduction of 6.093e-27. The actual
difference was one ULP at that objective magnitude, while the predicted
reduction was many orders of magnitude smaller. The ratio of actual to
predicted reduction was therefore dominated by objective evaluation
quantization; it was not a meaningful model-agreement measure. The solver
rejected the step, quartered the radius, repeated the same rounded objective
difference, and stopped at the configured 1e-10 minimum radius.

The exact-Hessian matrix is also the Jacobian of the scaled nonlinear
residual, as checked independently by the centered finite-difference
residual-Jacobian test. For a trust-region step p, this gives the local
residual model

\[
r_{\mathrm{lin}}(\delta+p)=r(\delta)+H(\delta)p.
\]

The implementation now compares the actual objective difference against the
sum of the current and candidate objective roundoff estimates. When the
objective difference is unresolved at that estimated scale, the acceptance
ratio and radius update use the actual/predicted decrease of the squared
residual merit instead:

\[
m_r(\delta)=\tfrac12\|r(\delta)\|^2,\qquad
\Delta m_{r,\mathrm{pred}}
=m_r(\delta)-\tfrac12\|r(\delta)+Hp\|^2,
\]

\[
\Delta m_{r,\mathrm{act}}
=m_r(\delta)-m_r(\delta+p).
\]

The candidate is accepted only when the residual-model reduction is positive
and its ratio exceeds the configured trust-region acceptance threshold. When
the objective difference is resolved, the original objective trust-region
ratio remains in use. The residual-trust-region method is unchanged.

This is a roundoff-aware globalization fallback, not a claim that residual
decrease guarantees physical energy decrease or global convergence. The
objective error estimate remains empirical for the tested Python/NumPy path.
The fallback is used only to assess a candidate when the objective difference
cannot be distinguished from the estimated evaluation uncertainty; failed
steps still roll back, and the nonlinear residual stopping criterion is
unchanged. The updated six-case matrix and targeted regression must pass
before this change is considered validated.


### Updated matrix result after the roundoff-aware fallback (run 51313818893)

The complete six-case Decimal/globalization job completed successfully. The
targeted five-node residual-fallback screening recorded five fallback
decisions, all five accepted; the maximum observed Decimal objective error
divided by the empirical estimate was
\(3.4544\times10^{-4}\). The estimate therefore covered the sampled
candidate errors by a factor of approximately 2,895 in this run. This is
sampled empirical coverage, not a proof of a universal forward-error bound.

The full globalization matrix shows that the new fallback addresses the
specific objective-quantization branch but does not resolve the difficult
outer nonlinear cases:

- In the focused five-node helical/twisted case at stiffness-to-mass scale
  \(2\times10^7\), objective trust-region with initial radius 0.0075
  accepted five residual-merit fallback steps and rejected eleven later
  candidates; radius 0.01 accepted three and rejected twelve. Both runs
  reached the minimum radius \(10^{-10}\), at relative residuals
  \(4.5514\times10^{-8}\) and \(6.4745\times10^{-8}\), respectively.
  Budgets 200 and 500 produced identical terminal outcomes, so increasing
  the iteration budget does not address this failure.
- Inspection of the final rejected candidates shows the fallback is behaving
  as specified: at radius 0.0075, the actual residual merit increased from
  \(1.0240\times10^{-20}\) to
  \(2.9182\times10^{-20}\), giving an actual residual reduction of
  \(-1.8942\times10^{-20}\) against a positive predicted reduction of
  \(1.0240\times10^{-20}\). At radius 0.01, the actual residual merit
  likewise increased. Rejecting these candidates is correct; accepting them
  would conceal a mismatch between the local model and the nonlinear
  residual.
- The residual-trust-region variant did not converge in the same focused
  case even at 500 iterations. Its relative residuals were
  \(1.0920\times10^{-2}\) and \(5.1525\times10^{-3}\) for selected
  initial radii 0.01 and 0.02. The small inner KKT stationarity residual
  (about \(10^{-16}\)) does not establish outer nonlinear convergence.
- At the standard six-case 30-iteration budget, Gauss--Newton converged in
  three cases, objective trust-region in one, and exact Newton and residual
  trust-region in none. At larger budgets and suitable radii, objective
  trust-region converged in additional moderate-stiffness cases. The
  difficult high-stiffness cases remained unresolved.

The final failure mechanism in the focused case is therefore no longer
objective reduction quantization alone. The objective difference is
correctly classified as unresolved, but the independently evaluated
nonlinear residual increases for the computed candidate while the local
residual model predicts a decrease. The next investigation must examine
the residual/Jacobian evaluation and the local model at this near-stationary
scale, including a higher-precision residual reference and a directional
finite-difference check of \(H p\) at the exact failing iterates. It must
also distinguish an attainable residual floor from an inaccurate Jacobian
or a trust-region subproblem/model mismatch. No acceptance threshold or
minimum radius should be weakened to force these cases through.
