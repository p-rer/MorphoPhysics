# Exact SO(3) exponential differential: derivation and Lean obligations

## Scope and conventions

This note fixes the analytic route from the general matrix-exponential Fréchet derivative to the world-left SO(3) Jacobian used by the Cosserat rod implementation. It is a derivation and formalization plan, not a claim that the corresponding Lean theorems have already been proved.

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
Thus the positive powers reduce explicitly to the span of (K) and (K^2), while the zeroth power contributes (I). These are algebraic reductions only; summing the derivative series into the trigonometric coefficients remains a separate analytic obligation.
Consequently, every power of K reduces to a linear combination of I,K,K², and the adjoint series has the coordinate form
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
The exact closed forms are interpreted for 0 < theta < pi; the zero-angle case is handled by continuity or a separate theorem. The exact branch boundary theta=pi is excluded. The runtime rejection band pi-theta<1e-6 is a numerical conditioning policy and must not be encoded as the mathematical branch domain.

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

1. **Tangent-space preservation — proved.** The world-left-trivialized derivative maps skew directions to skew matrices. The Lean proof differentiates exp(A+tH) exp(A+tH)^T=I along the affine skew line, using an explicit transpose continuous-linear map and the skew-exponential inverse identity. This theorem is compiled and CI-validated on the current PR head.
2. **Adjoint-series identity.** The finite alternating-binomial coefficient identity is now proved as `matrixAdjointSeriesCoefficient_sum`, using `Int.alternating_sum_range_choose_eq_choose`. The remaining work is to justify the Cauchy product and regrouping of the derivative series with `exp(-A)` using the proved absolute-convergence bounds.
3. **Coordinate Jacobian.** Tangent-space preservation now justifies the exact hat/vee matrix representation. The remaining task is to identify that represented operator with the adjoint series, preserving the established world-left convention.
4. **Closed form.** Use K³=-theta²K to reduce the adjoint series and prove the sine/cosine coefficient identities, including separately stated zero-angle limits.
5. **Concrete principal logarithm.** Define the principal chart as the image of the open radius-pi ball under the exponential (or an equivalent explicit open predicate), prove the inverse/value laws, and exclude the cut locus. A model-supplied domain/value structure is only an interface, not a concrete logarithm.
6. **Inverse differential.** Prove invertibility of J_l on the stated branch and derive the inverse formula and principal-log derivative by the chain rule.
7. **Implementation correspondence.** Keep exact-real theorems separate from the existing Python/C++ centered-difference tests, and document the sign, multiplication order, small-angle series, and finite-width numerical rejection band.

## Current verified boundary

The current PR #108 head is `746f715fe1cb27c93c101a6fa061538e9162ba72`. Lean proves the general matrix-exponential Fréchet derivative as a convergent derivative series, its zero-matrix normalization, SO(3) membership of the exponential of a skew matrix, tangent-space preservation of the world-left-trivialized derivative, the exact hat/vee representation of the coordinate Jacobian, the SO(3) hat/commutator identity, the cubic hat identity, the vector triple-product action of the squared hat matrix, the cubic power recurrence, odd/even power reductions, and zero-angle coordinate-Jacobian normalization. Lean CI run 48977969778 passed on the current exact head. A source scan found no `sorry`, `axiom`, or `admit` tokens in the geometry file; this is not a transitive axiom audit.

The following remain unproved: the analytic Cauchy-product/regrouping step completing the adjoint-series identification, summation of the reduced series into the nonzero-angle Rodrigues/left-Jacobian closed form, a concrete principal logarithm on the open radius-pi branch, and its inverse-left-Jacobian differential. The current CosseratSO3PrincipalLog remains a model-supplied interface.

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
