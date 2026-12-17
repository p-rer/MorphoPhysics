# Exact SO(3) exponential differential: derivation and Lean obligations

## Scope and conventions

This note fixes the analytic route from the general matrix-exponential Fréchet derivative to the world-left SO(3) Jacobian used by the Cosserat rod implementation. This note records both the mathematical derivation and the Lean results currently proved and CI-validated on PR #108. The verified boundary is stated explicitly below; remaining interface-level and analytic obligations are not presented as completed theorems.

Write A = hat(phi), H = hat(eta), and use the world-left perturbation
\[
R(\varepsilon)=\operatorname{Exp}(\varepsilon\eta)R,
\qquad R=\operatorname{Exp}(\phi).
\]
The left-trivialized derivative is therefore
\[
D\exp_A[H]\exp(-A),
\]
with right multiplication by exp(-A). Replacing this factor by left multiplication, or changing the perturbation to a right perturbation, changes the Jacobian convention and its signs.

## From the Fréchet derivative series to the adjoint series

The already-formalized general derivative is
\[
D\exp_A[H]
=\sum_{n=1}^{\infty}\frac{1}{n!}
  \sum_{i=0}^{n-1} A^{n-1-i}HA^i.
\]
For fixed A,H, the equivalent integral representation is
\[
D\exp_A[H]
=\int_0^1 \exp((1-s)A)H\exp(sA)\,ds.
\]
Multiplying on the right by exp(-A), and substituting t=1-s, gives
\[
D\exp_A[H]\exp(-A)
=\int_0^1 \exp(tA)H\exp(-tA)\,dt.
\]
Conjugation is the exponential of the commutator operator:
\[
\exp(tA)H\exp(-tA)
=\exp(t\,\operatorname{ad}_A)(H),
\qquad \operatorname{ad}_A(H)=AH-HA.
\]
Termwise integration of the absolutely convergent operator series yields
\[
D\exp_A[H]\exp(-A)
=\sum_{k=0}^{\infty}\frac{1}{(k+1)!}
  (\operatorname{ad}_A)^k(H).
\]
The interchange is justified in finite-dimensional matrix norm by absolute convergence; a Lean proof must provide the corresponding summability/reindexing argument rather than treating the identity as a formal power-series manipulation.

## Reduction to three rotation coordinates

The Lean theorem cosseratSO3Hat_cross_eq_commutator establishes
\[
[\widehat\phi,\widehat\eta]
=\widehat{\phi\times\eta}.
\]
Thus the commutator action on the skew subspace is represented by the cross-product operator K = hat(phi). The theorem cosseratSO3Hat_cube establishes
\[
K^3=-\theta^2K,\qquad \theta=\|\phi\|.
\]
The additional Lean identities `cosseratSO3Cross_triple_product` and `cosseratSO3Hat_square_apply` establish the vector triple-product action
\[
K^2 w=\phi(\phi\cdot w)-(\phi_0^2+\phi_1^2+\phi_2^2)w.
\]
The theorem `cosseratSO3Hat_pow_add_three` lifts the cubic minimal polynomial to the recurrence
\[
K^{n+3}=-\theta^2K^{n+1}.
\]
The stronger identities `cosseratSO3Hat_pow_odd` and `cosseratSO3Hat_pow_even` establish
\[
K^{2n+1}=(-\theta^2)^nK,\qquad
K^{2n+2}=(-\theta^2)^nK^2.
\]
Thus the positive powers reduce explicitly to the span of (K) and (K^2), while the zeroth power contributes (I). The odd/even summation has now also been formalized: the Lean theorem `cosseratSO3LeftJacobian_apply_closedForm` proves the resulting nonzero-angle trigonometric formula. Consequently, every power of K reduces to a linear combination of I,K,K², and the adjoint series has the coordinate form
\[
J_l(\phi)
=I+\frac{1-\cos\theta}{\theta^2}K
  +\frac{\theta-\sin\theta}{\theta^3}K^2.
\]
At theta=0, both coefficients have removable singularities and the continuous extension is J_l(0)=I, consistent with the existing Lean theorem cosseratSO3LeftJacobian_zero.

The inverse is
\[
J_l(\phi)^{-1}
=I-\frac12K+c(\theta)K^2,
\qquad
c(\theta)=\frac{1}{\theta^2}
 -\frac{1+\cos\theta}{2\theta\sin\theta}
=\frac{1}{\theta^2}
 -\frac{\cot(\theta/2)}{2\theta}.
\]
Its removable zero-angle limit is c(0)=1/12, with expansion
\[
c(\theta)=\frac1{12}+\frac{\theta^2}{720}
 +\frac{\theta^4}{30240}+O(\theta^6).
\]
The forward Jacobian formula is proved for every nonzero angle, and its zero-angle value is separately proved as J_l(0)=I. The inverse candidate is proved to be both a left and right inverse when theta≠0 and sin(theta)≠0. In particular, the combined theorem `cosseratSO3LeftJacobian_apply_closedForm_principal_twoSidedInverse` discharges these conditions on 0<theta<pi. The inverse formula at theta=0 is not yet formalized as a removable extension; its scalar coefficient has the analytic limit c(0)=1/12. The exact branch boundary theta=pi is excluded. The runtime rejection band pi-theta<1e-6 is a numerical conditioning policy and must not be encoded as the mathematical branch domain.

## Principal-log differential

Let R=Exp(phi) with norm(phi)<pi, and perturb it on the left:
\[
R(\varepsilon)=\operatorname{Exp}(\varepsilon\eta)R.
\]
Differentiating Exp(phi(epsilon))=R(epsilon) and applying the left-trivialized exponential differential gives
\[
\eta=J_l(\phi)\dot\phi.
\]
Since J_l(phi) is invertible on the principal chart,
\[
D\operatorname{Log}_R[\widehat\eta]
=J_l(\phi)^{-1}\eta.
\]
This is the convention used by the Python and C++ curvature-strain Jacobians. For a relative rotation perturbed as Q(epsilon)=Exp(epsilon eta)Q+O(epsilon²), the logarithm differential is J_l(phi)^(-1) eta, not the right-Jacobian expression.

## Ordered Lean proof obligations

1. **Tangent-space preservation — proved.** The world-left-trivialized derivative maps skew directions to skew matrices. The proof differentiates the exponential orthogonality identity along an affine skew line. The coordinate Jacobian has an exact hat/vee matrix representation under the repository's world-left convention.
2. **General derivative-to-adjoint-series identity — proved.** The Cauchy product with the inverse exponential, finite anti-diagonal coefficient identity, and summation/reindexing are formalized. The theorem `matrixExponentialDerivativeSeries_mul_exp_neg_eq_adjointSeries` identifies the right-trivialized matrix derivative with the convergent iterated-commutator series.
3. **SO(3) coordinate reduction and forward closed form — proved.** The hat/commutator identity, cubic minimal polynomial, vector triple-product identity, power recurrence, and odd/even power reductions establish the reduction to I,K,K². The theorem `cosseratSO3LeftJacobian_apply_closedForm` proves the nonzero-angle formula
   \[
   J_l(\\phi)w=w+\\frac{1-\\cos\\theta}{\\theta^2}K w
     +\\frac{\\theta-\\sin\\theta}{\\theta^3}K^2w.
   \]
   The zero-angle normalization J_l(0)=I is separately proved.
4. **Inverse Jacobian action — proved away from the singular parameter values.** Theorems `cosseratSO3LeftJacobian_apply_inverseClosedForm` and `cosseratSO3LeftJacobian_apply_closedForm_leftInverse` prove the right- and left-inverse actions when theta≠0 and sin(theta)≠0. The wrapper theorem `cosseratSO3LeftJacobian_apply_closedForm_principal_twoSidedInverse` proves both on 0<theta<pi, using positivity of sine on that interval. This is an inverse-action theorem for the explicit candidate; it does not yet establish a concrete logarithm or its differential.
5. **Zero-angle inverse extension — outstanding.** The forward Jacobian at zero is proved, but the inverse coefficient's removable extension c(0)=1/12 and the corresponding inverse action at zero have not yet been formalized.
6. **Concrete principal logarithm — outstanding.** `CosseratSO3PrincipalLog` is a model-supplied interface with an open domain and a proof-carrying value. It is not a concrete construction from a rotation matrix. The explicit principal chart, value/inverse laws, and cut-locus characterization remain to be proved.
7. **Principal-log differential — outstanding.** The chain-rule derivation from the exponential differential and the inverse Jacobian is mathematically identified, but no theorem currently proves the differential of a concrete principal logarithm.
8. **Implementation correspondence — outstanding.** Exact-real Lean theorems must remain distinct from Python/C++ centered-difference oracle tests. The sign, multiplication order, small-angle implementation, and finite-width numerical rejection band require a documented correspondence audit.

## Current verified boundary

The current PR #108 head is `6f37786f42277e55d479494a5e93f7dbc8327a2e`. Lean CI run [49660190276](https://github.com/p-rer/MorphoPhysics/actions/runs/49660190276) completed successfully: the `build` job and `leanprover/lean-action@v1` step both succeeded on this exact commit.

The verified results now include the general matrix-exponential Fréchet derivative series, its right-trivialized adjoint-series identity, tangent-space preservation, the exact coordinate representation of the world-left Jacobian, the SO(3) hat/commutator and cubic identities, odd/even power reductions, the nonzero-angle trigonometric forward Jacobian, the zero-angle forward normalization, and both inverse actions on the open interval 0<theta<pi.

The following are not established by this CI run: a zero-angle extension theorem for the inverse candidate; a concrete principal logarithm on the open radius-pi branch; the value and uniqueness laws for that logarithm; its Fréchet derivative; and the exact-real-to-runtime numerical correspondence. The current `CosseratSO3PrincipalLog` remains an interface, not an implemented logarithm. The workflow's axiom-audit step is skipped by its current configuration, so the successful build is not a transitive axiom-audit result. Issue #101 remains open and PR #108 remains Draft.

## Analytic convergence bound for the adjoint series

For the operator-norm matrix algebra, submultiplicativity gives
\[
\|[A,X]\|=\|AX-XA\|
\leq 2\|A\|\,\|X\|.
\]
Induction therefore yields
\[
\|\operatorname{ad}_A^k(H)\|
\leq (2\|A\|)^k\|H\|.
\]
Consequently,
\[
\sum_{k=0}^{\infty}
\left\|\frac{\operatorname{ad}_A^k(H)}{(k+1)!}\right\|
\leq \|H\|\sum_{k=0}^{\infty}
\frac{(2\|A\|)^k}{(k+1)!}<\infty.
\]
This supplies a direct absolute-convergence majorant for the target adjoint series. It is independent of skew-symmetry and applies to arbitrary real matrices A,H. The existing derivative-series majorant is already available, but this separate bound is needed when formalizing the commutator exponential and justifying its termwise integration/reindexing.

The Lean source defines the pointwise commutator `matrixCommutator A X = A * X - X * A`, proves `‖matrixCommutator A X‖ ≤ 2 * ‖A‖ * ‖X‖`, and defines its iterates `matrixAdjointIterate`. The inductive geometric bound `‖matrixAdjointIterate A H k‖ ≤ (2 * ‖A‖)^k * ‖H‖` is proved. It also defines the factorial-scaled terms `matrixAdjointSeriesTerm` and proves `matrixAdjointSeriesTerm_summable` for all real 3×3 matrices A,H. The summability proof compares the terms against the unshifted scalar exponential majorant `‖H‖ * (R^k/k!)`, where `R=max(1,2‖A‖)`. Lean CI run 319 passed on the current source head `bf19c58088bdc942ab1d01ca967bdc4e7b1cb9da`.

The finite coefficient identity is proved. The remaining analytic decomposition is: (a) justify the Cauchy product and regrouping of the derivative series with `exp(-A)` using absolute convergence; and (b) identify the resulting convergent series with the left-trivialized Fréchet derivative. Absolute convergence alone does not establish equality.


## Progress update (2026-12-13, operator-norm summability)

The operator-valued terms of the general matrix-exponential Fréchet derivative series are now proved absolutely summable in operator norm by `matrixExponentialDerivativeSeriesTerm_norm_summable`. The proof compares their norms with the previously established factorial majorant on the ball of radius `‖A‖ + 1`. An initial formulation attempted to establish summability in the continuous-linear-map space and failed because the required `CompleteSpace` instance was not available. The final proof instead establishes summability directly for the real-valued norm sequence, which requires no completeness assumption on the operator space. Lean CI run [49052182576](https://github.com/p-rer/MorphoPhysics/actions/runs/49052182576) passed on exact head `c93210ac905c1066b8bd61c6bcca0ee52161fd19`.

This closes the operator-norm summability prerequisite for the noncommutative Cauchy product with the inverse-exponential series. The double-series Cauchy product, anti-diagonal regrouping, finite diagonal coefficient reduction to iterated commutators, and resulting infinite-series identity remain unproved. The exact-real SO(3) closed form and principal-log differential are also outstanding.


## Progress update (2026-12-13, noncommutative Cauchy product)

The evaluated Fréchet derivative series multiplied by `exp(-A)` is now represented as a norm-justified Cauchy product grouped over finite natural-number anti-diagonals by `matrixExponentialDerivativeSeries_mul_exp_neg_antiDiagonal`. Its hypotheses are discharged using the absolute summability of the evaluated derivative-series terms and the inverse-exponential terms. The finite anti-diagonal is also rewritten as a range sum by `matrixExponentialDerivativeSeries_antiDiagonal_eq_range`. The relevant Lean CI passed on commit `33304a6a4c167c27bc8c7bc583f01129053edb6b` (the anti-diagonal product and range-reduction declarations); the latest cleanup commit `16c5f6c4c56dbd025beac82e6927af36193e20dd` also passed CI.

The remaining finite algebraic obligation is to expand each derivative summand, regroup the two factorial indices on a fixed anti-diagonal, apply `matrixAdjointSeriesCoefficient_sum`, and identify the resulting alternating binomial sum with the iterated commutator. The infinite sum over anti-diagonals can then be reindexed to the adjoint series. This finite-diagonal identification has not yet been proved.


## Progress update (2026-12-13, adjoint operator binomial expansion)

- Proved that powers of left multiplication and right multiplication act on matrices by the corresponding left and right matrix powers (`matrixLeftMulLinearMap_pow_apply`, `matrixRightMulLinearMap_pow_apply`).
- Proved that the adjoint endomorphism is the difference of these commuting multiplication endomorphisms and expanded its natural-number powers with `Commute.add_pow` (`matrixAdjointLinearMap_pow_eq_binomial`).
- Connected the expansion to the recursively defined iterated commutator through `matrixAdjointIterate_eq_binomial_operator_apply`.
- Lean CI passed on exact head `1857592f3029b476c34f5201393cd321bc086dae` (run [49059128534](https://github.com/p-rer/MorphoPhysics/actions/runs/49059128534)) for the operator binomial identity and its application theorem. The preceding multiplication-power lemmas passed on `a3d57679af54244a043758a7735b9d338a4c532e` (run [49058534258](https://github.com/p-rer/MorphoPhysics/actions/runs/49058534258)).

The operator-level binomial expansion is now established. The next step is to evaluate each endomorphism product on H, rewrite it as the matrix monomial `A^m * H * A^(n-m)` with its alternating sign, and then match the finite coefficient sum on each Cauchy anti-diagonal to `matrixAdjointSeriesCoefficient_sum`. The evaluated monomial identity and the diagonal coefficient identification remain unproved.


## Progress update (2026-12-13, signed multiplication-power evaluation)

- Proved `matrixRightMulLinearMap_neg_pow_apply`, which evaluates powers of the negative right-multiplication endomorphism as `(-1)^k • (X * A^k)`.
- Proved `matrixLeftRightNegPower_apply`, evaluating a product of left and negative-right multiplication powers as `(-1)^k • (A^m * H * A^k)`.
- The helper was initially inserted before its left-power dependency; CI caught the declaration-order error. It was moved after the dependency, and the corrected exact head `d89db88a5abfea50802b7b552f03722266cd2791` passed Lean CI in run [49059973222](https://github.com/p-rer/MorphoPhysics/actions/runs/49059973222). The negative-right-power lemma itself passed on `b56cbba4b45e7c79e9b73ca11ea009eaf858019a` in run [49059586643](https://github.com/p-rer/MorphoPhysics/actions/runs/49059586643).

The next obligation is to incorporate the natural binomial coefficient in the evaluated operator sum, then combine the resulting monomial formula with the factorial coefficient identity on each Cauchy anti-diagonal. The complete derivative-to-adjoint-series equality remains unproved.


## Progress update (2026-12-13, anti-diagonal algebra)

The current verified branch head extends the previous Cauchy-product work with the finite algebra needed to identify its anti-diagonal coefficients:

- `matrixLeftMulLinearMap` and `matrixRightMulLinearMap` represent left and right multiplication as endomorphisms of the matrix algebra. Their commutation is proved, and the adjoint endomorphism is established as their difference.
- The natural powers of the adjoint endomorphism are expanded by the finite binomial theorem. The recursively defined iterated commutator is connected to this operator power.
- The binomial expansion is evaluated on a matrix direction, including the alternating sign from powers of negative right multiplication. In particular, `matrixAdjointIterate_eq_binomial_sum` gives the explicit finite alternating sum of monomials `A^m * H * A^(n-m)`.
- The finite rational coefficient identity `matrixAdjointSeriesCoefficient_sum` is available to match the factorial coefficients on each Cauchy anti-diagonal.
- The Cauchy product itself is already justified by absolute summability and grouped over finite anti-diagonals; its anti-diagonal has also been rewritten as a finite range sum.

The latest PR head is `64c8db067511062343c5a9290d1a9278ad8a315b`. Its Lean workflow run [49062114798](https://github.com/p-rer/MorphoPhysics/actions/runs/49062114798) completed successfully; the `build` job and `leanprover/lean-action@v1` step both succeeded on that exact head.

The remaining immediate proof obligation is to combine the evaluated binomial sum with the rational coefficient identity on each fixed anti-diagonal, then identify the resulting anti-diagonal with the corresponding factorial-scaled iterated commutator. This finite-diagonal theorem is not yet present. The infinite adjoint-series identity, SO(3) trigonometric closed form, concrete principal logarithm on the open radius-`pi` branch, and inverse-left-Jacobian differential therefore remain unproved. No claim of Issue completion is made.



## Progress update (2026-12-14, triangular anti-diagonal reindexing)

The finite triangular index domain on anti-diagonal degree \(p\) is now reindexed by the right matrix-power index \(r\) and the inverse-exponential degree \(k\). The Lean lemma `sum_range_range_reindex_right` proves the bijection
\[
0\le n\le p,\quad 0\le i<n
\quad\longleftrightarrow\quad
0\le k\le r<p,
\]
with
\[
k=p-n,\qquad r=i+k,
\]
and inverse
\[
n=p-k,\qquad i=r-k.
\]
The inverse conditions imply \(k\le r<p\), and the matrix exponent transforms exactly as
\[
n-1-i=p-1-r.
\]
Thus, for fixed \(r\), the matrix monomial \(A^{p-1-r}HA^r\) is independent of the inner index \(k\).

The scalar coefficient on that monomial is
\[
\sum_{k=0}^{r}
\frac{(-1)^k}{(p-k)!\,k!}
=
\frac{(-1)^r}{p!}\binom{p-1}{r},
\qquad 0\le r<p,
\]
which is exactly `matrixExponentialAntiDiagonalCoefficient_sum` instantiated at \((p,r)\). The right-index binomial expansion `matrixAdjointIterate_eq_binomial_sum_right` gives
\[
\operatorname{ad}_A^{p-1}(H)
=
\sum_{r=0}^{p-1}
\binom{p-1}{r}(-1)^r A^{p-1-r}HA^r.
\]
Consequently, after factoring \(1/p!\), the expected finite anti-diagonal identity is
\[
\operatorname{AntiDiagonal}_p(A,H)
=
\frac{1}{p!}\operatorname{ad}_A^{p-1}(H)
=
\texttt{matrixAdjointSeriesTerm}(A,H,p-1).
\]

The index bijection and the two component identities are present and Lean CI-validated on head `0c1abf82b0ab7e60c541c611878929516fd360bb` (run [49209271514](https://github.com/p-rer/MorphoPhysics/actions/runs/49209271514)). The combined finite anti-diagonal theorem has **not** yet been added or proved; in particular, the scalar-factor extraction and natural-number exponent normalization still require a Lean proof. The infinite-series identity must not be considered established until that theorem and the subsequent summation over anti-diagonals are proved.

## Progress update (2026-12-14, finite and infinite adjoint-series identities)

The combined finite Cauchy anti-diagonal identity is now proved as
`matrixExponentialDerivativeSeries_antiDiagonal_eq_adjoint`:
\[
\operatorname{AntiDiagonal}_p(A,H)
=\frac{1}{p!}\operatorname{ad}_A^{p-1}(H),
\qquad p>0.
\]
The proof combines the triangular reindexing, the finite factorial coefficient identity, and the right-index binomial expansion of the iterated commutator. The natural binomial coefficient is explicitly converted from `nsmul` to real scalar multiplication before the scalar factors are normalized; this distinction was the source of the intermediate Lean failures.

The anti-diagonal identity has also been summed to establish
`matrixExponentialDerivativeSeries_mul_exp_neg_eq_adjointSeries`:
\[
\left(\sum_{n=0}^{\infty}
D_n(A,H)\right)e^{-A}
=
\sum_{k=0}^{\infty}
\frac{1}{(k+1)!}\operatorname{ad}_A^k(H),
\]
where `D_n(A,H)` is the (n)-th term of the Fréchet derivative series. Summability of the anti-diagonal sequence is obtained from the factorial majorant for the adjoint series, and the shift from degree (p>0) to commutator degree (p-1) is justified using the zero degree term.

Lean CI passed on exact head `eed68588166510485c78b8d4830a30c2520b90df`, run [49252489627](https://github.com/p-rer/MorphoPhysics/actions/runs/49252489627). The finite and infinite matrix identities are therefore Lean-checked at that revision. The workflow's axiom-audit step is skipped by the current workflow configuration, so this run does not establish an axiom-audit result.

Next, the matrix identity must be transported through the hat/vee correspondence to the vector cross-product series. The remaining mathematical work is the odd/even series reduction to the trigonometric closed form of the SO(3) left Jacobian, its inverse, and the concrete principal logarithm and differential on the open radius-\(\pi\) branch. Issue #101 remains open.


## Progress update (2026-12-16, closed-form Jacobian and principal-domain inverse)

- Proved `cosseratSO3LeftJacobian_apply_closedForm`, summing the odd/even cross-product iterate series into the explicit nonzero-angle world-left Jacobian formula. The convention retains the positive coefficient of the first cross-product term, consistent with the world-left perturbation convention fixed at the beginning of this note.
- Proved both inverse actions for the explicit candidate: `cosseratSO3LeftJacobian_apply_inverseClosedForm` establishes the right-inverse action, and `cosseratSO3LeftJacobian_apply_closedForm_leftInverse` establishes the left-inverse action, under theta≠0 and sin(theta)≠0.
- Added `cosseratSO3LeftJacobian_apply_closedForm_principal_twoSidedInverse`. Its assumptions 0<theta<pi imply theta≠0 and sin(theta)≠0; the latter follows from the pinned Mathlib theorem `Real.sin_pos_of_pos_of_lt_pi`.
- The first CI attempt for the left-inverse proof exposed a rewrite-order mismatch: after rewriting the nested cross-product expressions, the subsequent rewrite no longer matched the target. The proof was corrected by applying the rewrites in the order matching the actual expression tree, and CI passed on the corrected commit.
- The combined principal-domain theorem passed Lean CI on exact head `6f37786f42277e55d479494a5e93f7dbc8327a2e`, run [49660190276](https://github.com/p-rer/MorphoPhysics/actions/runs/49660190276).

This closes the forward closed-form and nonzero-angle two-sided inverse-action obligations. It does not close the zero-angle inverse extension, concrete principal-logarithm construction, or principal-logarithm differential.



## Implementation correspondence: exponential and forward Jacobian (2026-12-16)

### Exact-real Rodrigues statement

The Lean theorem `cosseratSO3Exponential_matrix_eq_rodrigues` proves, for
`theta = cosseratSO3Angle(phi) != 0` and `K = cosseratSO3Hat phi`,

\[
\exp(K)
= I + \frac{\sin\theta}{\theta}K
  + \frac{1-\cos\theta}{\theta^2}K^2.
\]

The zero-angle case is not obtained by dividing by zero: it is handled
separately by `cosseratSO3Exponential_zero` together with
`NormedSpace.exp_zero`. Thus the exact-real chart has the identity value
at zero and the Rodrigues quotient formula at every nonzero angle.

### Python and C++ source correspondence

The runtime implementations were read directly:

- Python: `experiments/strand_dynamics/cosserat_rod.py::so3_exp`.
- C++: `cpp/include/morphophysics/geometry/so3.hpp::exp_so3`.

Both construct the same skew matrix
`K = [[0,-z,y],[z,0,-x],[-y,x,0]]`, form `K @ K` / `K*K`, and in
their ordinary-angle branch use

`a = sin(theta) / theta`,
`b = (1 - cos(theta)) / theta^2`,

returning `I + a K + b K^2`. This matches the Lean theorem coefficient by
coefficient, including the sign of the first-order skew term and the order
of multiplication. The nodal update in the Python/C++ dynamics code is
world-left multiplication, `Exp(delta_theta) * R`, matching the convention
used in the Lean world-left trivialization.

Both implementations switch to a Taylor branch when `theta < 1e-4`. That
branch uses

\[
a = 1 - \frac{\theta^2}{6} + \frac{\theta^4}{120},
\qquad
b = \frac12 - \frac{\theta^2}{24}
      + \frac{\theta^4}{720}.
\]

These are truncations of the two Rodrigues coefficients, not exact
equalities to the quotient expressions. The exact-real Lean theorem does
not encode this floating-point threshold or claim bitwise equivalence with
IEEE-754 evaluation. The Taylor branch is a runtime approximation used to
avoid cancellation in the quotient expressions.

### Forward left-Jacobian correspondence

The Lean theorem `cosseratSO3LeftJacobian_apply_closedForm` proves, for
nonzero angle,

\[
J_l(\phi)w
= w + \frac{1-\cos\theta}{\theta^2}Kw
    + \frac{\theta-\sin\theta}{\theta^3}K^2w.
\]

The zero-angle normalization is separately established by
`cosseratSO3LeftJacobian_zero`. The Python function
`experiments/strand_dynamics/cosserat_dynamics.py::so3_left_jacobian`
and C++ function `geometry::left_jacobian_so3` use the same two
coefficients and the same positive first-cross term. Their small-angle
branch is used for `theta < 1e-3` and evaluates the Taylor coefficients
\[
\frac12-\frac{\theta^2}{24}+\frac{\theta^4}{720},
\qquad
\frac16-\frac{\theta^2}{120}+\frac{\theta^4}{5040}.
\]
Again, this branch is a numerical approximation to the exact-real formula.

### Regression checks and validation boundary

The Python test
`tests/test_cosserat_rod.py::test_so3_exp_matches_rodrigues_coefficients`
and the C++ test `cpp/tests/test_so3.cpp` now independently assemble the
general-angle Rodrigues expression and the small-angle Taylor polynomial,
then compare them with the corresponding runtime implementations.

All three PR checks passed on exact head
`cf2993f852176822dfb37d8c91a2b67c17438003`:

- Lean formalization: run [521](https://github.com/p-rer/MorphoPhysics/actions/runs/49766677243), including the successful `build` job.
- Python PR checks: run [440](https://github.com/p-rer/MorphoPhysics/actions/runs/49766677264); 233 unit tests passed and the three-frame execution smoke test passed.
- C++ PR checks: run [146](https://github.com/p-rer/MorphoPhysics/actions/runs/49766677280); CMake configuration/build, CTest, and native assembly/block-solve reference checks passed.

These results establish three distinct facts: the exact-real matrix exponential identity is Lean-checked; both runtime sources implement the same symbolic coefficient formula in their ordinary-angle branch; and the selected floating-point branches pass the added regression tests. They do not constitute a formal verification of IEEE-754 rounding, overflow behavior for all inputs, or generated machine code.

The inverse-left-Jacobian candidate is Lean-checked as a two-sided inverse on
the open interval \(0<\theta<\pi\), but its zero-angle extension is not
yet formalized. The concrete principal logarithm and its Fréchet
differential also remain outstanding. Issue #101 stays open.



## Concrete principal logarithm on the open branch (2026-12-16)

The previously abstract `CosseratSO3PrincipalLog` interface now has a
concrete implementation.

### Open domain and cut locus

For `R : CosseratSO3`, define the half-trace cosine and principal angle by

\[
c(R)=\frac{\operatorname{tr}(R)-1}{2},
\qquad
\theta(R)=\arccos(c(R)).
\]

The explicit principal domain is

\[
\mathcal D_{\mathrm{pr}}
=\{R\in SO(3):\operatorname{tr}(R)>-1\}.
\]

It is open in the relative topology of \(SO(3)\), since the matrix trace
is continuous and the defining condition is a strict inequality. The
formalized equivalences are

\[
R\in\mathcal D_{\mathrm{pr}}
\iff \theta(R)<\pi
\iff \theta(R)\ne\pi.
\]

The cut locus is separately defined by \(\theta(R)=\pi\); the source
proves this is equivalent to \(\operatorname{tr}(R)\le -1\). On the
principal domain, \(c(R)\in(-1,1]\), so
\(0\le\theta(R)<\pi\). This includes the identity boundary
\(c(R)=1\) and excludes the half-turn boundary \(\theta=\pi\).
The interval is deliberately \((-1,1]\), not \((-1,1)\).

### Explicit value

Let
\[
S(R)=\frac12(R-R^{\mathsf T}).
\]
The principal logarithm vector is defined on \(\mathcal D_{\mathrm{pr}}\)
by the piecewise formula

\[
\operatorname{Log}_{SO(3)}(R)=
\begin{cases}
0, & \theta(R)=0,\\[2mm]
\displaystyle\frac{\theta(R)}{\sin\theta(R)}
  \operatorname{vee}(S(R)), & 0<\theta(R)<\pi.
\end{cases}
\]

Equivalently, its hat-matrix value on the nonzero-angle branch is

\[
\widehat{\operatorname{Log}_{SO(3)}(R)}
=\frac{\theta(R)}{\sin\theta(R)}S(R)
=\frac{\theta(R)}{2\sin\theta(R)}
  (R-R^{\mathsf T}).
\]

The Lean source proves:
- every diagonal entry of a proper rotation is at most one, and hence
  \(\operatorname{tr}(R)\le3\);
- the half-trace belongs to \((-1,1]\) on the declared domain;
- the domain is open and is exactly the complement of the defined π cut
  locus;
- the principal angle is nonnegative and strictly below π on the domain;
- its cosine recovers the half-trace;
- the angle is zero exactly when the trace is three;
- the sine is strictly positive, and therefore nonzero, for every nonzero
  principal angle in the domain;
- the value takes zero at the zero-angle branch;
- away from zero, the vector formula is exactly
  \(\theta/\sin\theta\) times the vee of the normalized skew part;
- applying the existing hat map to that vector gives the explicit
  matrix-valued logarithm formula above;
- `cosseratSO3ConcretePrincipalLog` instantiates the existing
  `CosseratSO3PrincipalLog` interface with this domain and value.

The formula agrees with standard SO(3) axis-angle logarithm expressions;
for example, see the SO(3) logarithm formula and π cut-locus discussion in
the mathematical treatment in [Mai's thesis, Proposition 3.4](https://discovery.ucl.ac.uk/id/eprint/10145851/2/Mai_PhD_Thesis_final.pdf)
and [Jung, Schwartzman and Groisser, Appendix A](https://arxiv.org/abs/1406.3361).

### Validation and remaining proof obligations

Lean formalization run [528](https://github.com/p-rer/MorphoPhysics/actions/runs/49773823622),
Python PR checks run [447](https://github.com/p-rer/MorphoPhysics/actions/runs/49773823599),
and C++ PR checks run [153](https://github.com/p-rer/MorphoPhysics/actions/runs/49773823630)
all completed successfully on exact PR head
`b30e2d6af3057e35875fed261a4bb04320499014`. The Lean `build` job
succeeded; Python unit tests and the execution smoke test succeeded; CMake,
CTest, and the existing native-reference checks succeeded. The workflow's
axiom-audit step remains skipped.

This is a concrete definition on an explicit open branch, not yet a complete
formal verification of all logarithm laws. In particular, the following are
still outstanding:
- prove that exponentiating the defined logarithm recovers every
  \(R\in\mathcal D_{\mathrm{pr}}\);
- prove the converse principal-chart identity on rotation vectors of norm
  strictly below π, including uniqueness on that branch;
- establish the Fréchet derivative of this concrete logarithm and identify
  it with the inverse world-left Jacobian;
- prove the smooth/removable zero-angle extension needed for that
  differential theorem.

No differentiability across the π cut locus is asserted. Issue #101 remains
open and PR #108 remains Draft.



## Current formalization status and CI root-cause resolution (2026-12-17)

### Current verified mathematical results

The current Lean source contains the following compiled results:

- The general matrix-exponential Fréchet derivative series and its product with
  the inverse exponential are identified with the iterated-adjoint series:
  `matrixExponentialDerivativeSeries_mul_exp_neg_eq_adjointSeries`.
- The SO(3) world-left Jacobian is defined from the world-left-trivialized
  exponential derivative. Its nonzero-angle trigonometric closed form is
  `cosseratSO3LeftJacobian_apply_closedForm`; its zero-angle value is
  `cosseratSO3LeftJacobian_zero`.
- The inverse-left-Jacobian candidate uses the nonzero-angle coefficient
  \[
  \frac{1}{\theta^2}
  -\frac{1+\cos\theta}{2\theta\sin\theta},
  \]
  and assigns the value \(1/12\) at \(\theta=0\). The candidate has
  two-sided inverse action on the full open principal-angle ball
  \(0\leq\theta<\pi\), by
  `cosseratSO3LeftJacobianInverseCandidate_principal_twoSidedInverse`.
  The value at zero and the inverse action there are proved. Continuity of
  the scalar piecewise coefficient at zero is not separately established.
- The concrete principal-log domain is
  \(\{R\in SO(3):\operatorname{tr}(R)>-1\}\), an open relative subset
  excluding the \(\pi\)-cut locus. Its value is zero at angle zero and
  \(\theta/\sin\theta\,\operatorname{vee}((R-R^T)/2)\) otherwise.
  The source proves the domain/cut-locus equivalence, the angle and skew-part
  identities, and `cosseratSO3PrincipalLogValue_exponential_eq_of_lt_pi`,
  i.e. \(\operatorname{Log}(\operatorname{Exp}(v))=v\) for
  \(\|v\|<\pi\).
- Away from zero, the ambient matrix extension has a Fréchet derivative,
  and its evaluation on the world-left tangent
  \(\widehat\eta\operatorname{Exp}(\widehat v)\) equals the inverse
  left-Jacobian candidate. This is
  `cosseratSO3PrincipalLogMatrixExtension_fderiv_worldLeft_exp`.
- At zero, the logarithm composed with the exponential chart is locally the
  identity and has identity Fréchet derivative:
  `cosseratSO3PrincipalLogValueExpChart_hasFDerivAt_zero`. The inverse
  candidate also acts as the identity there.

### Explicit boundary of the current proof

The ambient extension derivative theorem
`cosseratSO3PrincipalLogMatrixExtension_hasFDerivAt` assumes that the
half-trace cosine is in \((-1,1)\). It therefore excludes the identity
value \(c=1\). The zero-angle result currently proves the derivative of
the logarithm after composition with the exponential chart; it is not a
separate ambient-matrix `HasFDerivAt` theorem for the extension at the
identity matrix.

The current source also proves \(\operatorname{Log}(\operatorname{Exp}(v))=v\)
on the open radius-\(\pi\) vector ball. It does not yet contain a theorem
proving \(\operatorname{Exp}(\operatorname{Log}(R))=R\) for every
rotation in the principal domain. The continuity/removable-limit property
of the piecewise inverse-Jacobian scalar coefficient at zero is likewise
not separately formalized. These are retained as explicit remaining
obligations; no stronger claim is made here.

### Latest CI failure: actual causes and corrected proof structure

The failures after the other agent's principal-log additions were not a
single mathematical defect in the SO(3) identities. The final failing Lean
head had three proof-script errors:

1. `Matrix.charpoly_inv` in this mathlib version returns the general
   dimension-dependent factor
   `(-1) ^ Fintype.card n * Polynomial.C (Ring.inverse det) * charpolyRev`.
   A rewrite targeting `(-1)^3` alone could not match that expression:
   the dimension and determinant inverse were still present. The proof now
   simplifies the actual expression with `norm_num [Fintype.card_fin, hdet]`
   under the determinant-one hypothesis, then finishes the polynomial
   identity.
2. The skew-square identity `hCombined` is not a ring-normalization goal
   independent of context. It follows from the two entrywise equations
   obtained from Cayley-Hamilton and orthogonality (`hRight` and `hLeft`).
   Replacing `module` by `ring` discarded the essential hypotheses. The
   corrected proof applies both matrix equalities to an arbitrary entry and
   uses linear arithmetic on those scalar consequences.
3. In `hSkewExpand`, rewriting `pow_two` only once left one side as
   `MT ^ 2` and the other as `MT * MT`. The proof now expands both
   squares before using `module` for the remaining additive/scalar identity.

The corrections were made only after reading the exact Lean goals and the
mathlib theorem statement. The failed attempts and their distinct causes
were not addressed by raising heartbeat limits or disabling checks.

### Exact current-head validation

All checks below completed successfully on the same exact PR head
`c2366727c2eca86c0ef17cd28319eec424b095ab`:

- Lean formalization [run #581](https://github.com/p-rer/MorphoPhysics/actions/runs/50024791841):
  `build` and `leanprover/lean-action@v1` succeeded.
- Python PR checks [run #500](https://github.com/p-rer/MorphoPhysics/actions/runs/50024791972):
  unit-test discovery and the three-frame execution smoke test succeeded.
- C++ PR checks [run #206](https://github.com/p-rer/MorphoPhysics/actions/runs/50024791986):
  CMake configuration/build, CTest, and native assembly/block-solve reference
  checks succeeded.

A source scan of `CosseratSO3Geometry.lean` at this head found zero
occurrences of `sorry`, `axiom`, or `admit`. The workflow's separate
transitive axiom-audit step remains skipped; this is a source-level scan only.

Issue #101 remains open and PR #108 remains Draft. The explicit remaining
items above are not waived by CI success.


## Final verified status (2026-12-18; code head `722ec5800a7939b047fe6ab71c17236576f62631`)

### Exact-real results now established

The following declarations are present in `MorphoPhysics/Rods/CosseratSO3Geometry.lean` and compile at the code head above:

- `matrixExponentialDerivativeSeries_mul_exp_neg_eq_adjointSeries`: the general matrix-exponential Fréchet derivative, right-trivialized by the inverse exponential, is the absolutely convergent iterated-adjoint series.
- `cosseratSO3Exponential_matrix_eq_rodrigues`: the exact-real Rodrigues formula for nonzero angle; the zero-angle exponential value is proved separately.
- `cosseratSO3LeftJacobian_apply_closedForm` and `cosseratSO3LeftJacobian_zero`: the world-left SO(3) Jacobian's trigonometric closed form and its identity value at zero.
- `cosseratSO3LeftJacobianInverseCoefficient_continuousAt_zero`: the piecewise inverse-Jacobian quadratic coefficient, assigned value (1/12) at zero, is continuous there. The proof derives the (1/3) cubic Taylor coefficient of (sin x-xcos x), then uses the half-angle factorization.
- `cosseratSO3LeftJacobianInverseCandidate_principal_twoSidedInverse`: both inverse actions hold on the full principal-angle range (0\leq\theta<\pi), including zero.
- `cosseratSO3PrincipalLogValue_exponential_eq_of_lt_pi`: the concrete principal logarithm composed with the exponential recovers every vector of norm below (pi).
- `cosseratSO3PrincipalLogValue_exponential_eq_rotation`: exponentiating the concrete logarithm recovers every rotation in the declared principal domain (\{R\in SO(3):\operatorname{tr}(R)>-1\}).
- `cosseratSO3PrincipalLogMatrixExtension_fderiv_worldLeft_exp`: on the nonzero principal branch, the ambient formula has a Fréchet derivative and its value on a world-left tangent direction is exactly the inverse-left-Jacobian candidate.
- `cosseratSO3PrincipalLogValueExpChart_hasFDerivAt_zero`: at the identity, the logarithm composed with the exponential chart has identity Fréchet derivative.
- `cosseratSO3PrincipalLogValueExpChart_fderiv_comp_leftJacobian`: on the entire open radius-(pi) vector chart, including zero, the chart derivative is the identity and agrees with applying the inverse-left-Jacobian candidate to the forward left Jacobian.

The last two statements use the intrinsic exponential chart on (SO(3)). They do not claim that the chosen ambient matrix-valued extension of the logarithm is Fréchet differentiable at every ambient matrix near the identity. That stronger ambient statement is unnecessary for the differential on the rotation manifold and is not asserted. The (pi) cut locus remains excluded from the principal domain.

### Runtime correspondence and numerical boundary

The Python `so3_exp` and C++ `geometry::exp_so3` implementations use the same ordinary-angle Rodrigues coefficients, skew-matrix sign, and (K,K^2) multiplication order as the exact-real theorem. Their small-angle branches use Taylor polynomials to avoid cancellation; those are floating-point approximations, not additional exact-real identities. Regression tests independently assemble the ordinary-angle expression and the small-angle polynomials.

No production numerical algorithm was changed in this work. The only Python/C++ source changes are regression tests.

### Exact-head validation

All checks below refer to the same exact code head
`722ec5800a7939b047fe6ab71c17236576f62631`:

- Lean formalization [run #597](https://github.com/p-rer/MorphoPhysics/actions/runs/50170402439): `lake build` completed successfully (18,282 build jobs).
- The same Lean action ran `axiom-audit` v0.1.2, pinned to commit `46024e005996495c65ef609368e11ab39c4222e3`. It audited 733 declarations under `MorphoPhysics`; all dependencies were within the allowlist `[propext, Classical.choice, Quot.sound]`. The audit completed successfully.
- Python PR checks [run #516](https://github.com/p-rer/MorphoPhysics/actions/runs/50170402541): 233 unit tests passed and the three-frame execution smoke test passed.
- C++ PR checks [run #222](https://github.com/p-rer/MorphoPhysics/actions/runs/50170402653): all 6 CTest tests passed; 2 native Cosserat assemblies matched the Python reference, and 2 exported block systems were verified.

This closes the stated analytic and implementation-correspondence objectives of Issue #101. Exact-real Lean proofs, IEEE-754 runtime approximations, and their regression-test evidence remain distinct guarantees. No claim of bitwise equivalence or a uniform floating-point error bound is made.
