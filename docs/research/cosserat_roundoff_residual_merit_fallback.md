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
corresponding operation-count estimates. The six-case multi-step residual-
merit research matrix enables this mode and reports maximum current-iterate,
candidate, and math.fsum error ratios. The default solver path leaves this
diagnostic disabled. Those multi-step candidate measurements still require a
completed full research-study execution; the bounded PR smoke intentionally
does not run that extended matrix.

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
allowance remains empirical. The full six-case matrix has not yet been
rerun with the revised estimator.

## Remaining validation

1. Execute and inspect the full multi-step fallback matrix with the per-iteration Decimal oracle enabled. Classify accepted and rejected candidate error ratios by geometry, stiffness/mass ratio, density gradient, and step length; verify whether the operation-count estimate covers these actual solver candidates.
2. Expand the fallback matrix to additional rest-curvature/twist families, velocity fields, density gradients, final times, and stiffness/mass ratios.
3. Re-run the full six-case matrix with the revised estimator, then classify any remaining iteration-limit or line-search failures using iteration histories, true residuals, and energy changes. The five iteration-limit failures reported at the earlier estimator head are historical; do not carry that count forward without rerunning the matrix.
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
