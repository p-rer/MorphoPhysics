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

At its fourth time step, a backtracked candidate with \(\alpha=0.5\) was accepted:

| Quantity | Value |
|---|---:|
| Residual before | \(4.981534969\times10^{-9}\) |
| Candidate residual | \(2.410299981\times10^{-9}\) |
| Residual-merit upper bound | \(4.981285892\times10^{-9}\) |
| Objective change | \(-1.152981248\times10^{-17}\) |
| Combined objective roundoff estimate | \(2.188300306\times10^{-17}\) |
| Predicted objective decrease | \(1.089017022\times10^{-17}\) |

The objective increased by less than the combined roundoff estimate, while the residual decreased by more than the step-scaled requirement. The next two nonlinear steps also converged, and the trajectory reached 0.05 s. Before the backtracking change, the fourth step was rejected before its residual was evaluated and the entire implicit step rolled back.

The study script now asserts that this case exercises a backtracked fallback and completes its requested horizon. The CI artifact records the accepted fallback step lengths; the regression currently observes two backtracked events, both with \(\alpha=0.5\).

## Multi-step sensitivity screen

The targeted six-case screen varies:
- curved versus helical/twisted rest geometry;
- deformation scale 0.5 or 1.0;
- zero versus nonzero initial velocity;
- stiffness scale \(10^5\) or \(10^7\);
- mass scale 0.5, 1, or 2;
- linear density gradient \(g=\pm0.5\);
- final time 0.05 or 0.1 s, with fixed \(\Delta t=0.01\) s.

Across the six cases at the earlier validated head, 50 fallback acceptances were recorded. The total requested horizon comprised 40 steps; 8 steps completed. One helical/twisted case completed all five requested steps, including two accepted half-length fallback steps. This completion was not robust across subsequent hosted-runner executions. At the later Python 3.12.16 / NumPy 2.5.5 run, the same target case completed three of five steps and failed at step four with `line_search_failed`. The half-length candidate reduced the residual from (4.9815354\times10^{-9}) to (2.4102979\times10^{-9}), but its objective increase was (3.4278\times10^{-17}), exceeding the combined empirical objective-error estimate (2.1883\times10^{-17}) by a factor of about 1.57. The full-step residual was smaller still ((1.6108\times10^{-10})), but objective Armijo rejected that step. The solver rolled back to the last valid state. This is a residual/objective globalization conflict near stationarity, not evidence that the objective-error estimate should be enlarged. The backtracking correction remains a specific false-rejection remedy when the objective difference is within its estimated uncertainty; it does not guarantee completion of this trajectory or resolve broader convergence limitations.

## Independent objective-accumulation reference

The objective assembly now reports a second scalar value accumulated with
Python's `math.fsum`. It independently sums the already evaluated
translational/rotational inertial products, force-work products, and per-edge
shear/stretch and bend/twist energy contributions, then combines those three
terms with `math.fsum`. The production objective remains the existing
NumPy-reduction path; the reference is diagnostic only.

The difference between these two values isolates scalar accumulation
sensitivity for the same floating-point products and per-edge energy values.
It does **not** measure errors in the matrix-vector product, products
themselves, SO(3) functions, constitutive contractions, or per-element energy
evaluation. Consequently, it is a partial independent reference, not a
complete high-precision oracle for the objective.

A regression test compares this observed accumulation difference against the
operation-count estimate on straight and curved rods, multiple mesh sizes,
and multiple stiffness/deformation scales. Its result is limited to these
constructed cases and the current Python/NumPy execution path.

## Remaining validation

1. Compare the operation-count estimate against an independent higher-accuracy accumulation reference. The current study records the estimate and candidate error bounds, but does not yet measure the full objective-evaluation error independently.
2. Expand the fallback matrix to additional rest-curvature/twist families, velocity fields, density gradients, final times, and stiffness/mass ratios.
3. Investigate the five remaining iteration-limit failures using iteration histories, true residuals, and energy changes. Do not treat residual reduction alone as convergence.
4. Keep contact and self-contact excluded until contact-free rod validation is complete.

The matrix is a targeted screening set, not a full factorial experiment. Its synthetic stiffness scales are numerical stress parameters, not calibrated material constants. The results do not imply a general convergence theorem or a formal floating-point error guarantee.
