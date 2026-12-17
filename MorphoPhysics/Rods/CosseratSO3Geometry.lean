import MorphoPhysics.Rods.CosseratStrainMaps
import Mathlib.LinearAlgebra.UnitaryGroup
import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series
import Mathlib.Analysis.Calculus.FDeriv.Pow
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.Taylor
import Mathlib.Analysis.Normed.Operator.NormedSpace
import Mathlib.Analysis.Calculus.SmoothSeries
import Mathlib.Analysis.Convex.Topology
import Mathlib.Analysis.Normed.Module.Convex
import Mathlib.Analysis.Normed.Operator.CompleteCodomain
import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Data.Finset.NatAntidiagonal
import Mathlib.Data.Nat.Choose.Sum
import Mathlib.Topology.Algebra.InfiniteSum.ContinuousEval
import Mathlib.Topology.Algebra.Module.Spaces.ContinuousLinearMap
import Mathlib.Topology.Algebra.Module.FiniteDimension
import Mathlib.LinearAlgebra.Matrix.FiniteDimensional
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.Charpoly.Coeff
import Mathlib.Tactic.Module
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Analysis.SpecialFunctions.Trigonometric.InverseDeriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Topology.Sequences
import Mathlib.Topology.EMetricSpace.Basic

namespace MorphoPhysics.Rods

open Finset.HasAntidiagonal
open Filter Set
open scoped Topology

noncomputable section

/-- A rotation vector in the Lie algebra coordinates used by the rod model. -/
abbrev CosseratSO3Vector := Fin 3 → ℝ

/-- The matrix special orthogonal group over the real numbers.  Its subtype
invariant carries both orthogonality and determinant-one constraints. -/
abbrev CosseratSO3 := Matrix.specialOrthogonalGroup (Fin 3) ℝ

/-- A node configuration whose orientation is a proper rotation by
construction, rather than an unconstrained real matrix. -/
structure CosseratSO3NodeConfiguration where
  position : CosseratStrain3
  orientation : CosseratSO3

/-- A rotation-valued local increment map.  The codomain enforces that every
increment is a proper rotation.  The zero-coordinate law is stated
explicitly; analyticity and equality with the matrix exponential remain
separate obligations. -/
structure CosseratSO3Retraction where
  increment : CosseratSO3Vector → CosseratSO3
  increment_zero : increment 0 = 1

section ConcreteSO3Exponential

open scoped Matrix Matrix.Norms.Operator

attribute [local instance] Matrix.linftyOpNormedAlgebra
attribute [local instance] Matrix.linftyOpNormedAddCommGroup
attribute [local instance] Matrix.linftyOpNormedRing
attribute [local instance] Matrix.instCompleteSpace
local instance : SeminormedAddCommGroup (Matrix (Fin 3) (Fin 3) ℝ) :=
  Matrix.linftyOpSeminormedAddCommGroup
local instance : NormedSpace ℝ (Matrix (Fin 3) (Fin 3) ℝ) :=
  Matrix.linftyOpNormedSpace
local instance : NormedAddCommGroup
    (Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ) :=
  ContinuousLinearMap.toNormedAddCommGroup
local instance : NormedSpace ℝ
    (Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ) :=
  ContinuousLinearMap.toNormedSpace


/-- The degree-n term in the Fréchet derivative series of the matrix
exponential, written using the left-right multiplication operators. -/
def matrixExponentialDerivativeSeriesTerm
    (A : Matrix (Fin 3) (Fin 3) ℝ) (n : ℕ) :
    Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ :=
  ((Nat.factorial n : ℝ)⁻¹) •
    ∑ i ∈ Finset.range n,
      ContinuousLinearMap.mulLeftRight ℝ (Matrix (Fin 3) (Fin 3) ℝ)
        (A ^ (n.pred - i)) (A ^ i)

/-- The matrix commutator ad_A(X) = A * X - X * A. -/
def matrixCommutator
    (A X : Matrix (Fin 3) (Fin 3) ℝ) :
    Matrix (Fin 3) (Fin 3) ℝ :=
  A * X - X * A

/-- The commutator action is bounded by 2‖A‖ on the
operator-norm matrix algebra. This estimate is the analytic majorant
needed for the exponential adjoint series. -/
theorem matrixCommutator_norm_le
    (A X : Matrix (Fin 3) (Fin 3) ℝ) :
    ‖matrixCommutator A X‖ ≤
      2 * ‖A‖ * ‖X‖ := by
  unfold matrixCommutator
  calc
    ‖A * X - X * A‖ ≤ ‖A * X‖ + ‖X * A‖ :=
      norm_sub_le _ _
    _ ≤ ‖A‖ * ‖X‖ + ‖X‖ * ‖A‖ :=
      add_le_add (norm_mul_le A X) (norm_mul_le X A)
    _ = 2 * ‖A‖ * ‖X‖ := by ring

/-- The k-th iterated adjoint action ad_A^k(H), with the zeroth
iterate equal to H. -/
def matrixAdjointIterate
    (A H : Matrix (Fin 3) (Fin 3) ℝ) : ℕ → Matrix (Fin 3) (Fin 3) ℝ
  | 0 => H
  | n + 1 => matrixCommutator A (matrixAdjointIterate A H n)

/-- Iterated commutators are bounded by the geometric majorant
(2‖A‖)^k‖H‖. -/
theorem matrixAdjointIterate_norm_le
    (A H : Matrix (Fin 3) (Fin 3) ℝ) (n : ℕ) :
    ‖matrixAdjointIterate A H n‖ ≤
      (2 * ‖A‖) ^ n * ‖H‖ := by
  induction n with
  | zero =>
      simp [matrixAdjointIterate]
  | succ n ih =>
      calc
        ‖matrixAdjointIterate A H (n + 1)‖ ≤
            2 * ‖A‖ * ‖matrixAdjointIterate A H n‖ :=
          matrixCommutator_norm_le A _
        _ ≤ 2 * ‖A‖ * ((2 * ‖A‖) ^ n * ‖H‖) := by
          exact mul_le_mul_of_nonneg_left ih (by positivity)
        _ = (2 * ‖A‖) ^ (n + 1) * ‖H‖ := by
          rw [pow_succ]
          ring

/-- Left multiplication by A as an endomorphism of the matrix algebra. -/
def matrixLeftMulLinearMap
    (A : Matrix (Fin 3) (Fin 3) ℝ) :
    Matrix (Fin 3) (Fin 3) ℝ →ₗ[ℝ] Matrix (Fin 3) (Fin 3) ℝ :=
  LinearMap.mulLeftRight ℝ (A, 1)

/-- Right multiplication by A as an endomorphism of the matrix algebra. -/
def matrixRightMulLinearMap
    (A : Matrix (Fin 3) (Fin 3) ℝ) :
    Matrix (Fin 3) (Fin 3) ℝ →ₗ[ℝ] Matrix (Fin 3) (Fin 3) ℝ :=
  LinearMap.mulLeftRight ℝ (1, A)

/-- The adjoint action ad_A as an endomorphism of the matrix algebra. -/
def matrixAdjointLinearMap
    (A : Matrix (Fin 3) (Fin 3) ℝ) :
    Matrix (Fin 3) (Fin 3) ℝ →ₗ[ℝ] Matrix (Fin 3) (Fin 3) ℝ :=
  matrixLeftMulLinearMap A - matrixRightMulLinearMap A

@[simp] theorem matrixAdjointLinearMap_apply
    (A X : Matrix (Fin 3) (Fin 3) ℝ) :
    matrixAdjointLinearMap A X = matrixCommutator A X := by
  simp [matrixAdjointLinearMap, matrixLeftMulLinearMap,
    matrixRightMulLinearMap, matrixCommutator]

/-- Powers of negative right multiplication evaluate to the
alternating right matrix powers. -/
theorem matrixRightMulLinearMap_neg_pow_apply
    (A X : Matrix (Fin 3) (Fin 3) ℝ) (n : ℕ) :
    ((-matrixRightMulLinearMap A) ^ n) X =
      ((-1 : ℝ) ^ n) • (X * A ^ n) := by
  induction n with
  | zero => simp
  | succ n ih =>
      rw [pow_succ', Module.End.mul_apply, ih]
      simp [matrixRightMulLinearMap, LinearMap.mulLeftRight_apply,
        pow_succ, mul_assoc, smul_smul]

/-- Left and right multiplication commute as endomorphisms. This
permits the ordinary binomial theorem to expand powers of ad_A. -/
theorem matrixLeftRightLinearMaps_commute
    (A : Matrix (Fin 3) (Fin 3) ℝ) :
    Commute (matrixLeftMulLinearMap A) (matrixRightMulLinearMap A) := by
  change
    matrixLeftMulLinearMap A * matrixRightMulLinearMap A =
      matrixRightMulLinearMap A * matrixLeftMulLinearMap A
  ext X
  simp [matrixLeftMulLinearMap, matrixRightMulLinearMap, mul_assoc]

/-- Powers of the left-multiplication endomorphism act by the
corresponding left matrix power. -/
theorem matrixLeftMulLinearMap_pow_apply
    (A X : Matrix (Fin 3) (Fin 3) ℝ) (n : ℕ) :
    (matrixLeftMulLinearMap A ^ n) X = A ^ n * X := by
  induction n with
  | zero => simp [matrixLeftMulLinearMap]
  | succ n ih =>
      rw [pow_succ', Module.End.mul_apply, ih]
      simp [matrixLeftMulLinearMap, LinearMap.mulLeftRight_apply,
        mul_assoc, pow_succ']

/-- Powers of the right-multiplication endomorphism act by the
corresponding right matrix power. -/
theorem matrixRightMulLinearMap_pow_apply
    (A X : Matrix (Fin 3) (Fin 3) ℝ) (n : ℕ) :
    (matrixRightMulLinearMap A ^ n) X = X * A ^ n := by
  induction n with
  | zero => simp [matrixRightMulLinearMap]
  | succ n ih =>
      rw [pow_succ', Module.End.mul_apply, ih]
      simp [matrixRightMulLinearMap, LinearMap.mulLeftRight_apply,
        mul_assoc, pow_succ]

/-- A product of a left-multiplication power and a negative
right-multiplication power evaluates to the corresponding signed
noncommutative matrix monomial. -/
theorem matrixLeftRightNegPower_apply
    (A H : Matrix (Fin 3) (Fin 3) ℝ) (m k : ℕ) :
    ((matrixLeftMulLinearMap A) ^ m *
      (-matrixRightMulLinearMap A) ^ k) H =
        ((-1 : ℝ) ^ k) • (A ^ m * H * A ^ k) := by
  rw [Module.End.mul_apply, matrixRightMulLinearMap_neg_pow_apply]
  rw [map_smul, matrixLeftMulLinearMap_pow_apply]
  simp [mul_assoc]

/-- The adjoint endomorphism power admits the finite binomial
expansion because left and right multiplication commute. -/
theorem matrixAdjointLinearMap_pow_eq_binomial
    (A : Matrix (Fin 3) (Fin 3) ℝ) (n : ℕ) :
    (matrixAdjointLinearMap A) ^ n =
      ∑ m ∈ Finset.range (n + 1),
        (matrixLeftMulLinearMap A) ^ m *
          (-(matrixRightMulLinearMap A)) ^ (n - m) *
            n.choose m := by
  rw [matrixAdjointLinearMap, sub_eq_add_neg]
  exact (matrixLeftRightLinearMaps_commute A).neg_right.add_pow n

/-- Iterating the pointwise commutator agrees with applying the
corresponding power of the adjoint endomorphism. -/
theorem matrixAdjointIterate_eq_linearMap_pow
    (A H : Matrix (Fin 3) (Fin 3) ℝ) (n : ℕ) :
    matrixAdjointIterate A H n = ((matrixAdjointLinearMap A) ^ n) H := by
  induction n with
  | zero =>
      simp [matrixAdjointIterate]
  | succ n ih =>
      rw [matrixAdjointIterate, ih]
      change matrixCommutator A (((matrixAdjointLinearMap A) ^ n) H) =
        ((matrixAdjointLinearMap A) ^ (n + 1)) H
      rw [← matrixAdjointLinearMap_apply]
      rw [pow_succ']
      rfl

/-- The pointwise iterated commutator is the binomial expansion
of the commuting left- and right-multiplication endomorphisms. -/
theorem matrixAdjointIterate_eq_binomial_operator_apply
    (A H : Matrix (Fin 3) (Fin 3) ℝ) (n : ℕ) :
    matrixAdjointIterate A H n =
      (∑ m ∈ Finset.range (n + 1),
        (matrixLeftMulLinearMap A) ^ m *
          (-(matrixRightMulLinearMap A)) ^ (n - m) *
            n.choose m) H := by
  rw [matrixAdjointIterate_eq_linearMap_pow,
    matrixAdjointLinearMap_pow_eq_binomial]

/-- The iterated commutator is the explicit finite alternating
sum of matrix monomials obtained by evaluating the operator binomial
expansion on a direction. -/
theorem matrixAdjointIterate_eq_binomial_sum
    (A H : Matrix (Fin 3) (Fin 3) ℝ) (n : ℕ) :
    matrixAdjointIterate A H n =
      ∑ m ∈ Finset.range (n + 1),
        n.choose m •
          (((-1 : ℝ) ^ (n - m)) • (A ^ m * H * A ^ (n - m))) := by
  rw [matrixAdjointIterate_eq_binomial_operator_apply]
  rw [LinearMap.sum_apply]
  apply Finset.sum_congr rfl
  intro m hm
  rw [Module.End.mul_apply]
  change ((matrixLeftMulLinearMap A) ^ m *
    (-matrixRightMulLinearMap A) ^ (n - m)) (n.choose m • H) = _
  rw [map_nsmul, matrixLeftRightNegPower_apply]

/-- The iterated commutator expansion indexed by the right-hand
matrix power. This form matches the coefficient collected from the
Cauchy anti-diagonal of the derivative and inverse-exponential series. -/
theorem matrixAdjointIterate_eq_binomial_sum_right
    (A H : Matrix (Fin 3) (Fin 3) ℝ) (n : ℕ) :
    matrixAdjointIterate A H n =
      ∑ r ∈ Finset.range (n + 1),
        n.choose r •
          (((-1 : ℝ) ^ r) • (A ^ (n - r) * H * A ^ r)) := by
  rw [matrixAdjointIterate_eq_binomial_sum]
  refine Finset.sum_bij (fun m _ => n - m) ?_ ?_ ?_ ?_
  · intro m hm
    exact Finset.mem_range.mpr (by
      have hm' := Finset.mem_range.mp hm
      omega)
  · intro m₁ hm₁ m₂ hm₂ heq
    have h₁ : m₁ ≤ n :=
      Nat.le_of_lt_succ (Finset.mem_range.mp hm₁)
    have h₂ : m₂ ≤ n :=
      Nat.le_of_lt_succ (Finset.mem_range.mp hm₂)
    omega
  · intro r hr
    have hrn : r ≤ n :=
      Nat.le_of_lt_succ (Finset.mem_range.mp hr)
    refine ⟨n - r,
      Finset.mem_range.mpr (Nat.lt_succ_of_le (Nat.sub_le _ _)), ?_⟩
    omega
  · intro m hm
    have hmn : m ≤ n :=
      Nat.le_of_lt_succ (Finset.mem_range.mp hm)
    have hsub : n - (n - m) = m := by omega
    rw [Nat.choose_symm hmn, hsub]

/-- Reindex the triangular finite sum by the right-power index
k = p - n and the resulting right matrix exponent r = i + k.
The inverse map is (r,k) ↦ (p-k,r-k), with k ≤ r < p. -/
theorem sum_range_range_reindex_right
    {α : Type*} [AddCommMonoid α] (p : ℕ) (f : ℕ → ℕ → α) :
    (∑ n ∈ Finset.range (p + 1), ∑ i ∈ Finset.range n, f n i) =
      ∑ r ∈ Finset.range p, ∑ k ∈ Finset.range (r + 1),
        f (p - k) (r - k) := by
  classical
  rw [Finset.sum_sigma', Finset.sum_sigma']
  refine Finset.sum_bij
    (fun x _ => ⟨x.2 + (p - x.1), p - x.1⟩) ?_ ?_ ?_ ?_
  · intro x hx
    simp only [Finset.mem_sigma, Finset.mem_range] at hx ⊢
    obtain ⟨hn, hi⟩ := hx
    have hnle : x.1 ≤ p := by omega
    have hsum : x.1 + (p - x.1) = p := by omega
    have hrlt : x.2 + (p - x.1) < p := by
      have h := Nat.add_lt_add_right hi (p - x.1)
      rw [hsum] at h
      exact h
    constructor
    · exact hrlt
    · exact Nat.lt_succ_of_le (Nat.le_add_left _ _)
  · intro x hx y hy hxy
    simp only [Finset.mem_sigma, Finset.mem_range] at hx hy
    have hxle : x.1 ≤ p := by omega
    have hyle : y.1 ≤ p := by omega
    have hfirst : x.2 + (p - x.1) = y.2 + (p - y.1) :=
      congrArg Sigma.fst hxy
    have hsecond : p - x.1 = p - y.1 :=
      congrArg Sigma.snd hxy
    have hindex : x.1 = y.1 := by omega
    have hvalue : x.2 = y.2 := by omega
    rcases x with ⟨xn, xi⟩
    rcases y with ⟨yn, yi⟩
    dsimp at hindex hvalue
    subst yn
    subst yi
    rfl
  · intro y hy
    simp only [Finset.mem_sigma, Finset.mem_range] at hy
    obtain ⟨hr, hk⟩ := hy
    have hkle : y.2 ≤ y.1 := by omega
    have hrp : y.1 < p := hr
    have hkp : y.2 ≤ p := le_trans hkle (Nat.le_of_lt hrp)
    have hsub : p - (p - y.2) = y.2 := by omega
    refine ⟨⟨p - y.2, y.1 - y.2⟩, ?_, ?_⟩
    · simp only [Finset.mem_sigma, Finset.mem_range]
      constructor
      · exact Nat.lt_succ_of_le (Nat.sub_le _ _)
      · exact Nat.sub_lt_sub_right hkle hrp
    · apply Sigma.ext
      · calc
          (y.1 - y.2) + (p - (p - y.2)) = (y.1 - y.2) + y.2 := by rw [hsub]
          _ = y.1 := Nat.sub_add_cancel hkle
      · rw [hsub]
  · intro x hx
    simp only [Finset.mem_sigma, Finset.mem_range] at hx
    obtain ⟨hn, hi⟩ := hx
    have hnle : x.1 ≤ p := by omega
    have hfirst : p - (p - x.1) = x.1 := by omega
    have hsecond : (x.2 + (p - x.1)) - (p - x.1) = x.2 :=
      Nat.add_sub_cancel_right _ _
    rw [hfirst, hsecond]

/-- The k-th term of the left-trivialized adjoint series, with
coefficient 1/(k+1)!. -/
def matrixAdjointSeriesTerm
    (A H : Matrix (Fin 3) (Fin 3) ℝ) (k : ℕ) :
    Matrix (Fin 3) (Fin 3) ℝ :=
  ((Nat.factorial (k + 1) : ℝ)⁻¹) • matrixAdjointIterate A H k

set_option maxHeartbeats 4000000

/-- The factorial-scaled adjoint iterates form an absolutely convergent
series for every pair of real matrices A,H. The proof uses the geometric
commutator bound and the shifted scalar exponential series. -/
theorem matrixAdjointSeriesTerm_summable
    (A H : Matrix (Fin 3) (Fin 3) ℝ) :
    Summable (matrixAdjointSeriesTerm A H) := by
  let R : ℝ := max 1 (2 * ‖A‖)
  have hR1 : 1 ≤ R := le_max_left _ _
  have hRA : 2 * ‖A‖ ≤ R := le_max_right _ _
  have hR0 : 0 ≤ R := le_trans (by norm_num) hR1
  have hbase : Summable (fun n : ℕ => R ^ n / (Nat.factorial n : ℝ)) :=
    Real.summable_pow_div_factorial R
  have hmajorant :
      Summable (fun n : ℕ =>
        ‖H‖ * (R ^ n / (Nat.factorial n : ℝ))) :=
    hbase.mul_left ‖H‖
  apply Summable.of_norm_bounded hmajorant
  intro n
  have hpow : (2 * ‖A‖) ^ n ≤ R ^ n :=
    pow_le_pow_left₀ (by positivity) hRA n
  have hinvSucc : 0 ≤ (Nat.factorial (n + 1) : ℝ)⁻¹ :=
    inv_nonneg.mpr (Nat.cast_nonneg _)
  have hinvLe :
      (Nat.factorial (n + 1) : ℝ)⁻¹ ≤
        (Nat.factorial n : ℝ)⁻¹ := by
    apply (inv_le_inv₀ (by positivity) (by positivity)).2
    rw [Nat.factorial_succ]
    push_cast
    have hn : (1 : ℝ) ≤ (n : ℝ) + 1 := by
      have hn0 : 0 ≤ (n : ℝ) := Nat.cast_nonneg n
      linarith
    have hfact : 0 < (Nat.factorial n : ℝ) := by positivity
    simpa only [one_mul] using
      (mul_le_mul_of_nonneg_right hn (le_of_lt hfact))
  have hiterate := matrixAdjointIterate_norm_le A H n
  change ‖((Nat.factorial (n + 1) : ℝ)⁻¹) •
    matrixAdjointIterate A H n‖ ≤ _
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hinvSucc]
  calc
    (Nat.factorial (n + 1) : ℝ)⁻¹ *
        ‖matrixAdjointIterate A H n‖ ≤
      (Nat.factorial (n + 1) : ℝ)⁻¹ *
        ((2 * ‖A‖) ^ n * ‖H‖) :=
      mul_le_mul_of_nonneg_left hiterate hinvSucc
    _ ≤ (Nat.factorial (n + 1) : ℝ)⁻¹ *
        (R ^ n * ‖H‖) := by
      gcongr
    _ ≤ (Nat.factorial n : ℝ)⁻¹ * (R ^ n * ‖H‖) :=
      mul_le_mul_of_nonneg_right hinvLe
        (mul_nonneg (pow_nonneg hR0 n) (norm_nonneg H))
    _ = ‖H‖ * (R ^ n / (Nat.factorial n : ℝ)) := by
      rw [div_eq_mul_inv]
      ring


/-- Finite coefficient identity for the Cauchy product of the
Fréchet derivative series with exp(-A). It is the partial alternating
binomial identity after converting binomial coefficients to factorials. -/
theorem matrixAdjointSeriesCoefficient_sum
    (p r : ℕ) (hr : r ≤ p) :
    (∑ j ∈ Finset.range (r + 1),
      ((-1 : ℚ) ^ j /
        ((Nat.factorial (p + 1 - j) : ℚ) *
          (Nat.factorial j : ℚ)))) =
      (-1 : ℚ) ^ r * (p.choose r : ℚ) /
        (Nat.factorial (p + 1) : ℚ) := by
  have hsumZ :
      (∑ j ∈ Finset.range (r + 1),
        ((-1 : ℤ) ^ j * (p + 1).choose j)) =
        (-1 : ℤ) ^ r * p.choose r :=
    Int.alternating_sum_range_choose_eq_choose (n := p) (m := r)
  have hsumQ :
      (∑ j ∈ Finset.range (r + 1),
        ((-1 : ℚ) ^ j * ((p + 1).choose j : ℚ))) =
        (-1 : ℚ) ^ r * (p.choose r : ℚ) := by
    exact_mod_cast hsumZ
  calc
    (∑ j ∈ Finset.range (r + 1),
        ((-1 : ℚ) ^ j /
          ((Nat.factorial (p + 1 - j) : ℚ) *
            (Nat.factorial j : ℚ)))) =
      (Nat.factorial (p + 1) : ℚ)⁻¹ *
        (∑ j ∈ Finset.range (r + 1),
          ((-1 : ℚ) ^ j * ((p + 1).choose j : ℚ))) := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j hj
      have hjr : j ≤ r := Nat.le_of_lt_succ (Finset.mem_range.mp hj)
      have hjp : j ≤ p + 1 := by omega
      rw [Nat.choose_eq_factorial_div_factorial hjp]
      rw [Nat.cast_div
        (Nat.factorial_mul_factorial_dvd_factorial hjp) (by positivity)]
      push_cast
      field_simp
    _ = (Nat.factorial (p + 1) : ℚ)⁻¹ *
        ((-1 : ℚ) ^ r * (p.choose r : ℚ)) := by rw [hsumQ]
    _ = (-1 : ℚ) ^ r * (p.choose r : ℚ) /
        (Nat.factorial (p + 1) : ℚ) := by ring

/-- The degree-N Taylor polynomial of the matrix exponential. The
finite truncation is kept explicit so its derivative can be proved using
Mathlib's noncommutative power rule before passing to the infinite series. -/
def matrixExponentialTaylorPartialSum (N : ℕ)
    (A : Matrix (Fin 3) (Fin 3) ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  ∑ n ∈ Finset.range (N + 1),
    ((Nat.factorial n : ℝ)⁻¹) • A ^ n

/-- Candidate Fréchet derivative of the finite matrix-exponential Taylor
polynomial, expressed as the finite sum of noncommutative power derivatives. -/
def matrixExponentialTaylorPartialSumDerivative (N : ℕ)
    (A : Matrix (Fin 3) (Fin 3) ℝ) :
    Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ :=
  ∑ n ∈ Finset.range (N + 1),
    matrixExponentialDerivativeSeriesTerm A n

/-- Every finite Taylor polynomial of the matrix exponential has the
noncommutative power-series derivative. The theorem is valid at arbitrary
matrices, not only at skew-symmetric matrices or at the identity. -/
theorem matrixExponentialTaylorPartialSum_hasFDerivAt
    (N : ℕ) (A : Matrix (Fin 3) (Fin 3) ℝ) :
    HasFDerivAt
      (fun X : Matrix (Fin 3) (Fin 3) ℝ =>
        matrixExponentialTaylorPartialSum N X)
      (matrixExponentialTaylorPartialSumDerivative N A)
      A := by
  unfold matrixExponentialTaylorPartialSum matrixExponentialTaylorPartialSumDerivative
    matrixExponentialDerivativeSeriesTerm
  apply HasFDerivAt.fun_sum
  intro n hn
  exact (hasFDerivAt_pow' (𝕜 := ℝ) (n := n) (x := A)).const_smul
    ((Nat.factorial n : ℝ)⁻¹)

/-- Each noncommutative power-derivative summand is bounded by the
product of the corresponding scalar power bounds. -/
theorem matrixPowerDerivativeTerm_norm_le
    (A : Matrix (Fin 3) (Fin 3) ℝ) (n i : ℕ) :
    ‖ContinuousLinearMap.mulLeftRight ℝ (Matrix (Fin 3) (Fin 3) ℝ)
        (A ^ (n.pred - i)) (A ^ i)‖ ≤
      ‖A‖ ^ (n.pred - i) * ‖A‖ ^ i := by
  calc
    ‖ContinuousLinearMap.mulLeftRight ℝ (Matrix (Fin 3) (Fin 3) ℝ)
        (A ^ (n.pred - i)) (A ^ i)‖
      ≤ ‖A ^ (n.pred - i)‖ * ‖A ^ i‖ :=
        ContinuousLinearMap.opNorm_mulLeftRight_apply_apply_le ℝ
          (Matrix (Fin 3) (Fin 3) ℝ) _ _
    _ ≤ ‖A‖ ^ (n.pred - i) * ‖A‖ ^ i := by
      exact mul_le_mul (norm_pow_le _ _) (norm_pow_le _ _)
        (norm_nonneg (A ^ i)) (pow_nonneg (norm_nonneg A) (n.pred - i))

/-- Scalar majorant for the derivative series. The zero-degree term
vanishes, while degree n ≥ 1 is bounded by R^(n-1)/(n-1)!. -/
def matrixExponentialDerivativeMajorant (R : ℝ) (n : ℕ) : ℝ :=
  if n = 0 then 0 else R ^ (n - 1) / (Nat.factorial (n - 1) : ℝ)

/-- The derivative majorant is summable for every finite real radius.
After shifting the index, it is exactly the usual exponential factorial
series, so no radius restriction is needed. -/
theorem matrixExponentialDerivativeMajorant_summable (R : ℝ) :
    Summable (matrixExponentialDerivativeMajorant R) := by
  rw [← summable_nat_add_iff 1]
  simpa [matrixExponentialDerivativeMajorant] using
    Real.summable_pow_div_factorial R



set_option maxHeartbeats 2000000 in
/-- On an operator-norm ball, the n-th derivative-series term is bounded
by the summable factorial majorant. The estimate counts the n noncommutative
product-rule summands and cancels the leading factor against n!. -/
theorem matrixExponentialDerivativeSeriesTerm_norm_le
    (R : ℝ) (hR : 0 ≤ R) (A : Matrix (Fin 3) (Fin 3) ℝ)
    (hA : ‖A‖ ≤ R) (n : ℕ) :
    ‖matrixExponentialDerivativeSeriesTerm A n‖ ≤
      matrixExponentialDerivativeMajorant R n := by
  cases n with
  | zero =>
      simp [matrixExponentialDerivativeSeriesTerm,
        matrixExponentialDerivativeMajorant]
      change ‖(0 : Matrix (Fin 3) (Fin 3) ℝ →L[ℝ]
        Matrix (Fin 3) (Fin 3) ℝ)‖ ≤ 0
      rw [norm_zero]
  | succ n =>
      have hterm (i : ℕ) (hi : i ∈ Finset.range (n + 1)) :
          ‖ContinuousLinearMap.mulLeftRight ℝ
              (Matrix (Fin 3) (Fin 3) ℝ)
              (A ^ (n - i)) (A ^ i)‖ ≤ R ^ n := by
        have hi' : i ≤ n := Nat.lt_succ_iff.mp (Finset.mem_range.mp hi)
        calc
          ‖ContinuousLinearMap.mulLeftRight ℝ
              (Matrix (Fin 3) (Fin 3) ℝ)
              (A ^ (n - i)) (A ^ i)‖
              ≤ ‖A‖ ^ (n - i) * ‖A‖ ^ i :=
                matrixPowerDerivativeTerm_norm_le A (n + 1) i
          _ ≤ R ^ (n - i) * R ^ i := by
            exact mul_le_mul
              (pow_le_pow_left₀ (norm_nonneg A) hA (n - i))
              (pow_le_pow_left₀ (norm_nonneg A) hA i)
              (pow_nonneg (norm_nonneg A) i)
              (pow_nonneg hR (n - i))
          _ = R ^ n := by
            rw [← pow_add, Nat.sub_add_cancel hi']
      have hsum :
          ‖∑ i ∈ Finset.range (n + 1),
              ContinuousLinearMap.mulLeftRight ℝ
                (Matrix (Fin 3) (Fin 3) ℝ)
                (A ^ (n - i)) (A ^ i)‖ ≤
            ((n + 1 : ℕ) : ℝ) * R ^ n := by
        calc
          ‖∑ i ∈ Finset.range (n + 1),
              ContinuousLinearMap.mulLeftRight ℝ
                (Matrix (Fin 3) (Fin 3) ℝ)
                (A ^ (n - i)) (A ^ i)‖
              ≤ ∑ i ∈ Finset.range (n + 1),
                  ‖ContinuousLinearMap.mulLeftRight ℝ
                    (Matrix (Fin 3) (Fin 3) ℝ)
                    (A ^ (n - i)) (A ^ i)‖ := norm_sum_le _ _
          _ ≤ ∑ i ∈ Finset.range (n + 1), R ^ n :=
                Finset.sum_le_sum hterm
          _ = ((n + 1 : ℕ) : ℝ) * R ^ n := by simp
      calc
        ‖matrixExponentialDerivativeSeriesTerm A (n + 1)‖
            = |((Nat.factorial (n + 1) : ℝ)⁻¹)| *
                ‖∑ i ∈ Finset.range (n + 1),
                  ContinuousLinearMap.mulLeftRight ℝ
                    (Matrix (Fin 3) (Fin 3) ℝ)
                    (A ^ (n - i)) (A ^ i)‖ := by
              change ‖((Nat.factorial (n + 1) : ℝ)⁻¹) •
                (∑ i ∈ Finset.range (n + 1),
                  ContinuousLinearMap.mulLeftRight ℝ
                    (Matrix (Fin 3) (Fin 3) ℝ)
                    (A ^ (n - i)) (A ^ i))‖ = _
              rw [norm_smul, Real.norm_eq_abs]
        _ = ((Nat.factorial (n + 1) : ℝ)⁻¹) *
              ‖∑ i ∈ Finset.range (n + 1),
                ContinuousLinearMap.mulLeftRight ℝ
                  (Matrix (Fin 3) (Fin 3) ℝ)
                  (A ^ (n - i)) (A ^ i)‖ := by
              congr 1
              exact abs_of_nonneg (inv_nonneg.mpr (Nat.cast_nonneg _))
        _ ≤ ((Nat.factorial (n + 1) : ℝ)⁻¹) *
              (((n + 1 : ℕ) : ℝ) * R ^ n) := by
              exact mul_le_mul_of_nonneg_left hsum
                (inv_nonneg.mpr (Nat.cast_nonneg _))
        _ = R ^ n / (Nat.factorial n : ℝ) := by
              rw [Nat.factorial_succ]
              push_cast
              have hn : (Nat.factorial n : ℝ) ≠ 0 := by positivity
              field_simp
              <;> ring
        _ = matrixExponentialDerivativeMajorant R (n + 1) := by
              simp [matrixExponentialDerivativeMajorant]

/-- The operator-valued derivative-series terms are absolutely
summable in operator norm. This is the first factor needed for the
noncommutative Cauchy product with the inverse-exponential series. -/
theorem matrixExponentialDerivativeSeriesTerm_norm_summable
    (A : Matrix (Fin 3) (Fin 3) ℝ) :
    Summable (fun n : ℕ =>
      ‖matrixExponentialDerivativeSeriesTerm A n‖) := by
  let R : ℝ := ‖A‖ + 1
  have hR : 0 ≤ R := by dsimp [R]; positivity
  have hA : ‖A‖ ≤ R := by dsimp [R]; linarith
  apply Summable.of_norm_bounded
    (matrixExponentialDerivativeMajorant_summable R)
  intro n
  rw [Real.norm_eq_abs, abs_of_nonneg (norm_nonneg
    (matrixExponentialDerivativeSeriesTerm A n))]
  exact matrixExponentialDerivativeSeriesTerm_norm_le R hR A hA n

/-- The evaluated terms of the Fréchet derivative series are absolutely
summable for every fixed direction. The operator-norm majorant already
proved above supplies a summable scalar bound. -/
theorem matrixExponentialDerivativeSeries_apply_norm_summable
    (A H : Matrix (Fin 3) (Fin 3) ℝ) :
    Summable (fun n : ℕ =>
      ‖matrixExponentialDerivativeSeriesTerm A n H‖) := by
  let R : ℝ := ‖A‖ + 1
  have hR : 0 ≤ R := by dsimp [R]; positivity
  have hA : ‖A‖ ≤ R := by dsimp [R]; linarith
  have hmajorant :=
    matrixExponentialDerivativeMajorant_summable R
  have hscaled := hmajorant.mul_left ‖H‖
  have hterms : Summable (fun n : ℕ =>
      matrixExponentialDerivativeSeriesTerm A n H) := by
    apply Summable.of_norm_bounded hscaled
    intro n
    calc
      ‖matrixExponentialDerivativeSeriesTerm A n H‖ ≤
          ‖matrixExponentialDerivativeSeriesTerm A n‖ * ‖H‖ :=
        ContinuousLinearMap.le_opNorm _ _
      _ ≤ matrixExponentialDerivativeMajorant R n * ‖H‖ :=
        mul_le_mul_of_nonneg_right
          (matrixExponentialDerivativeSeriesTerm_norm_le R hR A hA n)
          (norm_nonneg H)
      _ = ‖H‖ * matrixExponentialDerivativeMajorant R n := by ring
  exact hterms.norm

/-- The terms of the inverse-exponential series are absolutely summable.
This is the usual factorial majorant, with the sign absorbed into the
matrix power. -/
theorem matrixExponentialNegSeriesTerm_norm_summable
    (A : Matrix (Fin 3) (Fin 3) ℝ) :
    Summable (fun n : ℕ =>
      ‖((Nat.factorial n : ℝ)⁻¹) • (-A) ^ n‖) := by
  have hbase : Summable (fun n : ℕ =>
      ‖A‖ ^ n / (Nat.factorial n : ℝ)) :=
    Real.summable_pow_div_factorial ‖A‖
  have hterms : Summable (fun n : ℕ =>
      ((Nat.factorial n : ℝ)⁻¹) • (-A) ^ n) := by
    apply Summable.of_norm_bounded hbase
    intro n
    have hinv : 0 ≤ (Nat.factorial n : ℝ)⁻¹ :=
      inv_nonneg.mpr (Nat.cast_nonneg _)
    calc
      ‖((Nat.factorial n : ℝ)⁻¹) • (-A) ^ n‖ =
          ‖(Nat.factorial n : ℝ)⁻¹‖ * ‖(-A) ^ n‖ := norm_smul _ _
      _ = (Nat.factorial n : ℝ)⁻¹ * ‖(-A) ^ n‖ := by
            rw [Real.norm_eq_abs, abs_of_nonneg hinv]
      _ ≤ (Nat.factorial n : ℝ)⁻¹ * ‖A‖ ^ n := by
            gcongr
            simpa using (norm_pow_le (-A) n)
      _ = ‖A‖ ^ n / (Nat.factorial n : ℝ) := by
            rw [div_eq_mul_inv]
            ring
  exact hterms.norm

/-- The product of the evaluated derivative series with exp(-A)
is exactly its noncommutative Cauchy product, grouped by finite
anti-diagonals. Both factors satisfy the absolute-convergence hypotheses
required by the normed-algebra Cauchy-product theorem. -/
theorem matrixExponentialDerivativeSeries_mul_exp_neg_antiDiagonal
    (A H : Matrix (Fin 3) (Fin 3) ℝ) :
    (∑' n : ℕ, matrixExponentialDerivativeSeriesTerm A n H) *
        NormedSpace.exp (-A) =
      ∑' p : ℕ, ∑ kl ∈ antidiagonal p,
        matrixExponentialDerivativeSeriesTerm A kl.1 H *
          ((Nat.factorial kl.2 : ℝ)⁻¹) • (-A) ^ kl.2 := by
  rw [NormedSpace.exp_eq_tsum ℝ]
  exact tsum_mul_tsum_eq_tsum_sum_antidiagonal_of_summable_norm
    (matrixExponentialDerivativeSeries_apply_norm_summable A H)
    (matrixExponentialNegSeriesTerm_norm_summable A)

/-- Rewrite the finite natural-number anti-diagonal in the Cauchy
product as a single range sum. This exposes the two factorial indices
and makes the subsequent coefficient regrouping explicit. -/
theorem matrixExponentialDerivativeSeries_antiDiagonal_eq_range
    (A H : Matrix (Fin 3) (Fin 3) ℝ) (p : ℕ) :
    (∑ kl ∈ antidiagonal p,
      matrixExponentialDerivativeSeriesTerm A kl.1 H *
        ((Nat.factorial kl.2 : ℝ)⁻¹) • (-A) ^ kl.2) =
      ∑ n ∈ Finset.range (p + 1),
        matrixExponentialDerivativeSeriesTerm A n H *
          ((Nat.factorial (p - n) : ℝ)⁻¹) • (-A) ^ (p - n) := by
  rw [Finset.Nat.antidiagonal_eq_map]
  simp
  rfl

/-- Each factorial-scaled matrix-power term is Fréchet differentiable,
with derivative given by its corresponding left-right multiplication sum. -/
theorem matrixExponentialSeriesTerm_hasFDerivAt
    (n : ℕ) (A : Matrix (Fin 3) (Fin 3) ℝ) :
    HasFDerivAt
      (fun X : Matrix (Fin 3) (Fin 3) ℝ =>
        ((Nat.factorial n : ℝ)⁻¹) • X ^ n)
      (matrixExponentialDerivativeSeriesTerm A n) A := by
  exact (hasFDerivAt_pow' (𝕜 := ℝ) (n := n) (x := A)).const_smul
    ((Nat.factorial n : ℝ)⁻¹)

/-- The matrix-exponential derivative operators form a summable
series in the operator norm. This permits continuous evaluation to be
commuted with the derivative-series sum. -/
theorem matrixExponentialDerivativeSeriesTerm_summable
    (A : Matrix (Fin 3) (Fin 3) ℝ) :
    Summable (matrixExponentialDerivativeSeriesTerm A) := by
  letI : Filter.IsCountablyGenerated
      (uniformity (Matrix (Fin 3) (Fin 3) ℝ)) :=
    EMetric.instIsCountablyGeneratedUniformity
  letI : FirstCountableTopology (Matrix (Fin 3) (Fin 3) ℝ) := inferInstance
  letI : SequentialSpace (Matrix (Fin 3) (Fin 3) ℝ) := inferInstance
  letI : UniformSpace (Matrix (Fin 3) (Fin 3) ℝ) :=
    (inferInstance : PseudoMetricSpace (Matrix (Fin 3) (Fin 3) ℝ)).toUniformSpace
  letI : IsUniformAddGroup (Matrix (Fin 3) (Fin 3) ℝ) :=
    IsUniformAddGroup.mk'
      (Metric.uniformContinuous_iff.2 fun ε hε => by
        refine ⟨ε / 2, by positivity, ?_⟩
        intro x y hxy
        rw [Prod.dist_eq] at hxy
        have h₁ : dist x.1 y.1 < ε / 2 :=
          lt_of_le_of_lt (le_max_left _ _) hxy
        have h₂ : dist x.2 y.2 < ε / 2 :=
          lt_of_le_of_lt (le_max_right _ _) hxy
        calc
          dist (x.1 + x.2) (y.1 + y.2) ≤
              dist x.1 y.1 + dist x.2 y.2 := dist_add_add_le _ _ _ _
          _ < ε := by linarith)
      (Metric.uniformContinuous_iff.2 fun ε hε =>
        ⟨ε, hε, fun x y hxy => by simpa only [dist_neg_neg] using hxy⟩)
  letI : FiniteDimensional ℝ (Matrix (Fin 3) (Fin 3) ℝ) := inferInstance
  letI : CompleteSpace (Matrix (Fin 3) (Fin 3) ℝ) :=
    FiniteDimensional.completeSpace ℝ _
  letI : CompleteSpace
      (Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ) :=
    (SeparatingDual.completeSpace_continuousLinearMap_iff ℝ
      (Matrix (Fin 3) (Fin 3) ℝ) (Matrix (Fin 3) (Fin 3) ℝ)).2
      (inferInstance : CompleteSpace (Matrix (Fin 3) (Fin 3) ℝ))
  let R : ℝ := ‖A‖ + 1
  have hR : 0 ≤ R := by
    dsimp [R]
    positivity
  have hA : ‖A‖ ≤ R := by
    dsimp [R]
    linarith
  apply Summable.of_norm_bounded
    (matrixExponentialDerivativeMajorant_summable R)
  intro n
  exact matrixExponentialDerivativeSeriesTerm_norm_le R hR A hA n

/-- The infinite matrix-exponential series is Fréchet differentiable
at every real 3×3 matrix. The proof applies the uniform derivative
majorant on an open norm ball and differentiates the exponential series
term by term. -/
theorem matrixExponential_hasFDerivAt
    (A : Matrix (Fin 3) (Fin 3) ℝ) :
    HasFDerivAt
      (fun X : Matrix (Fin 3) (Fin 3) ℝ => NormedSpace.exp X)
      (∑' n : ℕ, matrixExponentialDerivativeSeriesTerm A n)
      A := by
  let R : ℝ := ‖A‖ + 1
  have hR : 0 < R := by
    dsimp [R]
    positivity
  have hR_nonneg : 0 ≤ R := le_of_lt hR
  let s : Set (Matrix (Fin 3) (Fin 3) ℝ) :=
    Metric.ball 0 R
  have hs_open : IsOpen s := by
    exact Metric.isOpen_ball
  have hs_preconnected : IsPreconnected s := by
    exact (convex_ball (0 : Matrix (Fin 3) (Fin 3) ℝ) R).isPreconnected
  have hA_mem : A ∈ s := by
    dsimp [s, R]
    apply Metric.mem_ball.mpr
    simpa using (lt_add_one ‖A‖)
  have hzero_mem : (0 : Matrix (Fin 3) (Fin 3) ℝ) ∈ s := by
    exact Metric.mem_ball_self hR
  have hmajorant :
      Summable (matrixExponentialDerivativeMajorant R) :=
    matrixExponentialDerivativeMajorant_summable R
  have hbase :
      Summable (fun n : ℕ =>
        ((Nat.factorial n : ℝ)⁻¹) •
          (0 : Matrix (Fin 3) (Fin 3) ℝ) ^ n) := by
    rw [← summable_nat_add_iff 1]
    simpa using
      (summable_zero :
        Summable (fun _ : ℕ => (0 : Matrix (Fin 3) (Fin 3) ℝ)))
  have hseries :
      HasFDerivAt
        (fun X : Matrix (Fin 3) (Fin 3) ℝ =>
          ∑' n : ℕ, ((Nat.factorial n : ℝ)⁻¹) • X ^ n)
        (∑' n : ℕ, matrixExponentialDerivativeSeriesTerm A n)
        A := by
    exact hasFDerivAt_tsum_of_isPreconnected
      (u := matrixExponentialDerivativeMajorant R)
      (f := fun n X =>
        ((Nat.factorial n : ℝ)⁻¹) • X ^ n)
      (f' := fun n X =>
        matrixExponentialDerivativeSeriesTerm X n)
      (s := s) (x₀ := 0) (x := A)
      hmajorant hs_open hs_preconnected
      (fun n X _ => matrixExponentialSeriesTerm_hasFDerivAt n X)
      (fun n X hX => by
        apply matrixExponentialDerivativeSeriesTerm_norm_le R hR_nonneg X
        have hnorm : ‖X‖ < R := by
          have hdist : dist X (0 : Matrix (Fin 3) (Fin 3) ℝ) < R :=
            Metric.mem_ball.mp hX
          simpa using hdist
        exact le_of_lt hnorm)
      hzero_mem hbase hA_mem
  simpa [NormedSpace.exp_eq_tsum ℝ] using hseries

/-- The Fréchet derivative of the matrix exponential at the zero
matrix is the identity linear map. This is the analytic base point for
deriving the SO(3) left-Jacobian differential. -/

theorem matrixExponential_hasFDerivAt_zero :
    HasFDerivAt
      (fun A : Matrix (Fin 3) (Fin 3) ℝ => NormedSpace.exp A)
      (1 : Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ)
      0 := by
  exact hasFDerivAt_exp_zero_of_radius_pos
    (NormedSpace.expSeries_radius_pos ℝ (Matrix (Fin 3) (Fin 3) ℝ))

/-- The general derivative-series representation specializes at the
zero matrix to the identity operator. This follows by uniqueness of the
Fréchet derivative, rather than by an unproved manipulation of the
infinite operator series. -/
theorem matrixExponentialDerivativeSeries_zero :
    (∑' n : ℕ, matrixExponentialDerivativeSeriesTerm
      (0 : Matrix (Fin 3) (Fin 3) ℝ) n) =
      (1 : Matrix (Fin 3) (Fin 3) ℝ →L[ℝ]
        Matrix (Fin 3) (Fin 3) ℝ) := by
  exact (matrixExponential_hasFDerivAt 0).unique
    matrixExponential_hasFDerivAt_zero

theorem matrixExponential_mem_specialOrthogonalGroup_of_skew
    (A : Matrix (Fin 3) (Fin 3) ℝ)
    (hA : Aᵀ = -A) :
    NormedSpace.exp A ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ := by
  have htranspose (t : ℝ) :
      (t • A)ᵀ = -(t • A) := by
    simp [Matrix.transpose_smul, hA, smul_neg]
  have horth (t : ℝ) :
      NormedSpace.exp (t • A) *
          (NormedSpace.exp (t • A))ᵀ = 1 := by
    rw [← Matrix.exp_transpose, htranspose t, Matrix.exp_neg,
      Matrix.nonsing_inv_eq_ringInverse]
    exact Ring.mul_inverse_cancel _ (Matrix.isUnit_exp (t • A))
  let f : ℝ → ℝ := fun t => (NormedSpace.exp (t • A)).det
  have hfcont : Continuous f := by
    fun_prop
  have hdetSq (t : ℝ) : f t ^ 2 = 1 := by
    have h := congrArg Matrix.det (horth t)
    simpa [f, Matrix.det_mul, Matrix.det_transpose, pow_two] using h
  have hfzero : f 0 = 1 := by
    simp [f]
  have hfOne : f 1 = 1 := by
    have hcases : f 1 = 1 ∨ f 1 = -1 := by
      apply (mul_self_eq_one_iff).mp
      simpa [pow_two] using hdetSq 1
    rcases hcases with h | h
    · exact h
    · exfalso
      have hzero : (0 : ℝ) ∈ Set.Icc (f 1) (f 0) := by
        rw [h, hfzero]
        norm_num
      have himage :
          (0 : ℝ) ∈ f '' Set.Icc (0 : ℝ) 1 :=
        intermediate_value_Icc' (by norm_num) hfcont.continuousOn hzero
      change ∃ t ∈ Set.Icc (0 : ℝ) 1, f t = 0 at himage
      obtain ⟨t, ht, hft⟩ := himage
      have hsq := hdetSq t
      rw [hft] at hsq
      norm_num at hsq
  have hdet : (NormedSpace.exp A).det = 1 := by
    simpa [f] using hfOne
  have horthOne :
      NormedSpace.exp A ∈ Matrix.orthogonalGroup (Fin 3) ℝ := by
    rw [Matrix.mem_orthogonalGroup_iff]
    simpa using horth 1
  exact Matrix.mem_specialOrthogonalGroup_iff.mpr ⟨horthOne, hdet⟩


/-- For a skew matrix, the exponential is orthogonal, so its transpose
is its nonsingular inverse. -/
theorem matrixExponential_transpose_eq_nonsing_inv_of_skew
    (A : Matrix (Fin 3) (Fin 3) ℝ) (hA : Aᵀ = -A) :
    (NormedSpace.exp A)ᵀ = (NormedSpace.exp A)⁻¹ := by
  have hso := matrixExponential_mem_specialOrthogonalGroup_of_skew A hA
  have hord := (Matrix.mem_specialOrthogonalGroup_iff.mp hso).1
  have horth : NormedSpace.exp A * (NormedSpace.exp A)ᵀ = 1 := by
    rw [Matrix.mem_orthogonalGroup_iff] at hord
    exact hord
  have hdet : (NormedSpace.exp A).det = 1 :=
    (Matrix.mem_specialOrthogonalGroup_iff.mp hso).2
  have hdetUnit : IsUnit (NormedSpace.exp A).det := by
    rw [hdet]
    exact isUnit_one
  have hinv : (NormedSpace.exp A)⁻¹ * NormedSpace.exp A = 1 :=
    Matrix.nonsing_inv_mul (NormedSpace.exp A) hdetUnit
  calc
    (NormedSpace.exp A)ᵀ = 1 * (NormedSpace.exp A)ᵀ := by simp
    _ = ((NormedSpace.exp A)⁻¹ * NormedSpace.exp A) *
          (NormedSpace.exp A)ᵀ := by rw [hinv]
    _ = (NormedSpace.exp A)⁻¹ *
          (NormedSpace.exp A * (NormedSpace.exp A)ᵀ) := by rw [Matrix.mul_assoc]
    _ = (NormedSpace.exp A)⁻¹ := by rw [horth]; simp

/-- Transpose as a continuous linear map for the operator-norm matrix
space. Bundling it explicitly keeps the derivative's normed-space
instances identical to those used by the matrix exponential. -/
def cosseratSO3TransposeCLM :
    Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ where
  toLinearMap := {
    toFun := Matrix.transpose
    map_add' := Matrix.transpose_add
    map_smul' := Matrix.transpose_smul
  }
  cont := by
    apply continuous_pi
    intro i
    apply continuous_pi
    intro j
    fin_cases i <;> fin_cases j <;> fun_prop

set_option maxHeartbeats 2000000

/-- The world-left-trivialized Fréchet derivative of the matrix
exponential maps skew directions to skew matrices. The proof differentiates
the exact orthogonality identity along the affine skew line. Transpose is
handled through an explicitly bundled continuous linear map, avoiding
instance inference through the unbundled matrix transpose. -/
theorem matrixExponential_leftTrivializedDerivative_skew
    (A H : Matrix (Fin 3) (Fin 3) ℝ)
    (hA : Aᵀ = -A) (hH : Hᵀ = -H) :
    ((∑' n : ℕ, matrixExponentialDerivativeSeriesTerm A n) H *
        (NormedSpace.exp A)⁻¹)ᵀ =
      -((∑' n : ℕ, matrixExponentialDerivativeSeriesTerm A n) H *
        (NormedSpace.exp A)⁻¹) := by
  let dExp : Matrix (Fin 3) (Fin 3) ℝ →L[ℝ]
      Matrix (Fin 3) (Fin 3) ℝ :=
    ∑' n : ℕ, matrixExponentialDerivativeSeriesTerm A n
  let line : ℝ →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ :=
    ContinuousLinearMap.smulRight (ContinuousLinearMap.id ℝ ℝ) H
  have hExp :
      HasFDerivAt
        (fun X : Matrix (Fin 3) (Fin 3) ℝ => NormedSpace.exp X)
        dExp A := by
    simpa [dExp] using matrixExponential_hasFDerivAt A
  have hTranspose :
      HasFDerivAt
        (fun X : Matrix (Fin 3) (Fin 3) ℝ =>
          (NormedSpace.exp X)ᵀ)
        (cosseratSO3TransposeCLM.comp dExp) A := by
    exact cosseratSO3TransposeCLM.hasFDerivAt.comp A hExp
  have hProduct := hExp.mul' hTranspose
  have hLine :
      HasFDerivAt (fun t : ℝ => A + line t) line 0 := by
    exact line.hasFDerivAt.const_add A
  let path : ℝ → Matrix (Fin 3) (Fin 3) ℝ :=
    fun t => if t = 0 then A else A + line t
  have hPathEq : path = fun t => A + line t := by
    funext t
    by_cases ht : t = 0
    · subst t
      simp [path, line]
    · simp [path, ht]
  have hLinePath : HasFDerivAt path line 0 := by
    simpa [hPathEq] using hLine
  have hPathZero : path 0 = A := by
    simp [path, line]
  have hProductAt := hProduct
  rw [← hPathZero] at hProductAt
  have hComposition := hProductAt.comp 0 hLinePath
  change HasFDerivAt
    (fun t : ℝ => NormedSpace.exp (path t) *
      (NormedSpace.exp (path t))ᵀ) _ 0 at hComposition
  have hOrthogonalPath (t : ℝ) :
      NormedSpace.exp (path t) * (NormedSpace.exp (path t))ᵀ = 1 := by
    have hskew : (path t)ᵀ = -(path t) := by
      by_cases ht : t = 0
      · subst t
        simpa [path] using hA
      · have hskewLine : (A + line t)ᵀ = -(A + line t) := by
          simp [line, Matrix.transpose_add, Matrix.transpose_smul, hA, hH]
          <;> abel
        simpa [path, ht] using hskewLine
    have hso := matrixExponential_mem_specialOrthogonalGroup_of_skew
      (path t) hskew
    have hord := (Matrix.mem_specialOrthogonalGroup_iff.mp hso).1
    rw [Matrix.mem_orthogonalGroup_iff] at hord
    exact hord
  have hFunction :
      (fun t : ℝ =>
        NormedSpace.exp (path t) * (NormedSpace.exp (path t))ᵀ) =
        (fun _ : ℝ => (1 : Matrix (Fin 3) (Fin 3) ℝ)) := by
    funext t
    exact hOrthogonalPath t
  rw [hFunction] at hComposition
  have hZero := hComposition.unique
    (hasFDerivAt_const (1 : Matrix (Fin 3) (Fin 3) ℝ) (0 : ℝ))
  have hZeroApply :
      (NormedSpace.exp A • (cosseratSO3TransposeCLM.comp dExp) +
        MulOpposite.op (NormedSpace.exp A)ᵀ • dExp) H = 0 := by
    have h := congrArg
      (fun L : ℝ →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ => L 1) hZero
    rw [hPathZero] at h
    change (NormedSpace.exp A • (cosseratSO3TransposeCLM.comp dExp) +
      MulOpposite.op (NormedSpace.exp A)ᵀ • dExp) (line 1) = 0 at h
    simpa [line] using h
  have hDifferential :
      NormedSpace.exp A * (dExp H)ᵀ +
        dExp H * (NormedSpace.exp A)ᵀ = 0 := by
    have hCLM :
        NormedSpace.exp A * cosseratSO3TransposeCLM (dExp H) +
          dExp H * (NormedSpace.exp A)ᵀ = 0 := by
      change NormedSpace.exp A * cosseratSO3TransposeCLM (dExp H) +
        dExp H * (NormedSpace.exp A)ᵀ = 0 at hZeroApply
      exact hZeroApply
    have hTransposeEval : cosseratSO3TransposeCLM (dExp H) = (dExp H)ᵀ := rfl
    rw [hTransposeEval] at hCLM
    exact hCLM
  have hInv := matrixExponential_transpose_eq_nonsing_inv_of_skew A hA
  have hSum :
      dExp H * (NormedSpace.exp A)⁻¹ +
        NormedSpace.exp A * (dExp H)ᵀ = 0 := by
    simpa [hInv, add_comm] using hDifferential
  calc
    (dExp H * (NormedSpace.exp A)⁻¹)ᵀ =
        (dExp H * (NormedSpace.exp A)ᵀ)ᵀ := by rw [← hInv]
    _ = NormedSpace.exp A * (dExp H)ᵀ := by
      rw [Matrix.transpose_mul]
      simp
    _ = -(dExp H * (NormedSpace.exp A)⁻¹) := by
      exact (eq_neg_iff_add_eq_zero).2 (by simpa [add_comm, hInv] using hSum)

/-- The skew matrix associated with a three-component rotation vector. -/
def cosseratSO3Hat (v : CosseratSO3Vector) :
    Matrix (Fin 3) (Fin 3) ℝ :=
  !![0, -v 2, v 1; v 2, 0, -v 0; -v 1, v 0, 0]


/-- The hat map takes rotation vectors into the Lie algebra so(3). -/
theorem cosseratSO3Hat_skew (v : CosseratSO3Vector) :
    (cosseratSO3Hat v)ᵀ = -cosseratSO3Hat v := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [cosseratSO3Hat]



/-- The squared Euclidean rotation angle in the three hat coordinates.
This is the coordinate sum of squares and is intentionally not identified
with the default function-space norm on `Fin 3 → ℝ`. -/
def cosseratSO3SquaredAngle (v : CosseratSO3Vector) : ℝ :=
  v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2

/-- The Euclidean rotation angle associated with the three hat coordinates. -/
noncomputable def cosseratSO3Angle (v : CosseratSO3Vector) : ℝ :=
  Real.sqrt (cosseratSO3SquaredAngle v)

/-- The Euclidean angle is nonnegative. -/
theorem cosseratSO3Angle_nonneg (v : CosseratSO3Vector) :
    0 ≤ cosseratSO3Angle v :=
  Real.sqrt_nonneg _

/-- Squaring the Euclidean angle recovers the coordinate sum of squares. -/
theorem cosseratSO3Angle_sq (v : CosseratSO3Vector) :
    cosseratSO3Angle v ^ 2 = cosseratSO3SquaredAngle v := by
  unfold cosseratSO3Angle
  exact Real.sq_sqrt (by unfold cosseratSO3SquaredAngle; positivity)

/-- The Euclidean rotation angle vanishes exactly at the zero rotation
vector. The proof uses the nonnegative coordinate-square sum, rather than
identifying the function-space norm with the intended Euclidean norm. -/
theorem cosseratSO3Angle_eq_zero_iff (v : CosseratSO3Vector) :
    cosseratSO3Angle v = 0 ↔ v = 0 := by
  constructor
  · intro hzero
    have hsum : cosseratSO3SquaredAngle v = 0 := by
      rw [← cosseratSO3Angle_sq v, hzero]
      norm_num
    have h0 : v 0 = 0 := by
      have h0sq : v 0 ^ 2 = 0 := by
        dsimp [cosseratSO3SquaredAngle] at hsum
        nlinarith [sq_nonneg (v 0), sq_nonneg (v 1), sq_nonneg (v 2)]
      have hmul : v 0 * v 0 = 0 := by
        simpa [pow_two] using h0sq
      rcases mul_eq_zero.mp hmul with h | h
      · exact h
      · exact h
    have h1 : v 1 = 0 := by
      have h1sq : v 1 ^ 2 = 0 := by
        dsimp [cosseratSO3SquaredAngle] at hsum
        nlinarith [sq_nonneg (v 0), sq_nonneg (v 1), sq_nonneg (v 2)]
      have hmul : v 1 * v 1 = 0 := by
        simpa [pow_two] using h1sq
      rcases mul_eq_zero.mp hmul with h | h
      · exact h
      · exact h
    have h2 : v 2 = 0 := by
      have h2sq : v 2 ^ 2 = 0 := by
        dsimp [cosseratSO3SquaredAngle] at hsum
        nlinarith [sq_nonneg (v 0), sq_nonneg (v 1), sq_nonneg (v 2)]
      have hmul : v 2 * v 2 = 0 := by
        simpa [pow_two] using h2sq
      rcases mul_eq_zero.mp hmul with h | h
      · exact h
      · exact h
    ext i
    fin_cases i <;> assumption
  · rintro rfl
    simp [cosseratSO3Angle, cosseratSO3SquaredAngle]

/-- The Euclidean cross product in the rotation-vector coordinates. -/
def cosseratSO3Cross
    (v w : CosseratSO3Vector) : CosseratSO3Vector :=
  ![v 1 * w 2 - v 2 * w 1,
    v 2 * w 0 - v 0 * w 2,
    v 0 * w 1 - v 1 * w 0]

/-- The Lie bracket on so(3), transported through the hat coordinates,
is the ordinary three-dimensional cross product. This fixes the adjoint
operator convention needed to reduce the exponential differential to a
three-dimensional Jacobian series. -/
theorem cosseratSO3Hat_cross_eq_commutator
    (v w : CosseratSO3Vector) :
    cosseratSO3Hat (cosseratSO3Cross v w) =
      cosseratSO3Hat v * cosseratSO3Hat w -
        cosseratSO3Hat w * cosseratSO3Hat v := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [cosseratSO3Cross, cosseratSO3Hat,
      Matrix.mul_apply, Fin.sum_univ_succ] <;> ring

/-- Repeated cross products represent repeated adjoint actions
under the hat-map Lie algebra isomorphism. -/
def cosseratSO3CrossIterate
    (v w : CosseratSO3Vector) : ℕ → CosseratSO3Vector
  | 0 => w
  | n + 1 => cosseratSO3Cross v (cosseratSO3CrossIterate v w n)

/-- The matrix adjoint iterates of two hat matrices remain in so(3),
and their coordinates are exactly the iterated cross products. -/
theorem matrixAdjointIterate_hat_eq_crossIterate
    (v w : CosseratSO3Vector) (n : ℕ) :
    matrixAdjointIterate (cosseratSO3Hat v) (cosseratSO3Hat w) n =
      cosseratSO3Hat (cosseratSO3CrossIterate v w n) := by
  induction n with
  | zero =>
      simp [matrixAdjointIterate, cosseratSO3CrossIterate]
  | succ n ih =>
      simp only [matrixAdjointIterate, cosseratSO3CrossIterate]
      rw [ih]
      change
        cosseratSO3Hat v * cosseratSO3Hat (cosseratSO3CrossIterate v w n) -
          cosseratSO3Hat (cosseratSO3CrossIterate v w n) * cosseratSO3Hat v =
        cosseratSO3Hat
          (cosseratSO3Cross v (cosseratSO3CrossIterate v w n))
      rw [← cosseratSO3Hat_cross_eq_commutator]

/-- The hat matrix satisfies the cubic minimal-polynomial identity
K³ = -(v 0² + v 1² + v 2²) K. This is the algebraic reduction that makes the matrix
exponential and the adjoint exponential series finite-dimensional closed
forms in the SO(3) coordinates. -/
theorem cosseratSO3Hat_cube
    (v : CosseratSO3Vector) :
    cosseratSO3Hat v * cosseratSO3Hat v * cosseratSO3Hat v =
      (-(v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2)) • cosseratSO3Hat v := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [cosseratSO3Hat, Matrix.mul_apply, Fin.sum_univ_succ] <;> ring


/-- The vector triple-product identity in the rotation-vector coordinates.
It is the coordinate form of the quadratic hat-matrix identity and is the
algebraic reduction needed for Rodrigues' formula. -/
theorem cosseratSO3Cross_triple_product
    (v w : CosseratSO3Vector) :
    cosseratSO3Cross v (cosseratSO3Cross v w) =
      fun i =>
        v i * (v 0 * w 0 + v 1 * w 1 + v 2 * w 2) -
          (v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2) * w i := by
  ext i
  fin_cases i <;>
    simp [cosseratSO3Cross] <;> ring

/-- A triple cross product is a scalar multiple of the first
cross product. This is the odd-power recurrence underlying the SO(3)
adjoint-series reduction. -/
theorem cosseratSO3Cross_triple_iterate
    (v w : CosseratSO3Vector) :
    cosseratSO3Cross v (cosseratSO3Cross v (cosseratSO3Cross v w)) =
      (-(v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2)) • cosseratSO3Cross v w := by
  have horth :
      v 0 * cosseratSO3Cross v w 0 +
        v 1 * cosseratSO3Cross v w 1 +
        v 2 * cosseratSO3Cross v w 2 = 0 := by
    simp [cosseratSO3Cross]
    ring
  have htriple := cosseratSO3Cross_triple_product v (cosseratSO3Cross v w)
  ext i
  have hi := congrFun htriple i
  rw [horth] at hi
  rw [hi]
  simp only [Pi.smul_apply]
  ring

/-- Iterated adjoint-coordinate cross products satisfy the cubic
recurrence inherited from the hat-matrix minimal polynomial. -/
theorem cosseratSO3CrossIterate_add_three
    (v w : CosseratSO3Vector) (n : ℕ) :
    cosseratSO3CrossIterate v w (n + 3) =
      (-(v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2)) •
        cosseratSO3CrossIterate v w (n + 1) := by
  simp only [cosseratSO3CrossIterate]
  rw [cosseratSO3Cross_triple_iterate]


/-- Odd iterates of the adjoint cross-product operator are scalar multiples
of the first cross product. -/
theorem cosseratSO3CrossIterate_odd
    (v w : CosseratSO3Vector) (n : ℕ) :
    cosseratSO3CrossIterate v w (2 * n + 1) =
      (-(v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2)) ^ n • cosseratSO3Cross v w := by
  induction n with
  | zero => simp [cosseratSO3CrossIterate]
  | succ n ih =>
      have hrec := cosseratSO3CrossIterate_add_three v w (2 * n)
      rw [show 2 * (n + 1) + 1 = 2 * n + 3 by omega, hrec, ih]
      simp [pow_succ, smul_smul, mul_comm, mul_left_comm, mul_assoc]

/-- Positive even iterates are scalar multiples of the double cross product. -/
theorem cosseratSO3CrossIterate_even
    (v w : CosseratSO3Vector) (n : ℕ) :
    cosseratSO3CrossIterate v w (2 * n + 2) =
      (-(v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2)) ^ n •
        cosseratSO3Cross v (cosseratSO3Cross v w) := by
  rw [show 2 * n + 2 = (2 * n + 1) + 1 by omega]
  change cosseratSO3Cross v (cosseratSO3CrossIterate v w (2 * n + 1)) =
    (-(v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2)) ^ n •
      cosseratSO3Cross v (cosseratSO3Cross v w)
  rw [cosseratSO3CrossIterate_odd]
  ext i
  fin_cases i <;> simp [cosseratSO3Cross, Pi.smul_apply] <;> ring

/-- The square of the SO(3) hat matrix acts as
v × (v × w) = v (v · w) - (v 0² + v 1² + v 2²) w. -/
theorem cosseratSO3Hat_square_apply
    (v w : CosseratSO3Vector) :
    Matrix.mulVec (cosseratSO3Hat v)
        (Matrix.mulVec (cosseratSO3Hat v) w) =
      fun i =>
        v i * (v 0 * w 0 + v 1 * w 1 + v 2 * w 2) -
          (v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2) * w i := by
  ext i
  fin_cases i <;>
    simp [Matrix.mulVec, Matrix.vecHead, Matrix.vecTail, cosseratSO3Hat] <;> ring


/-- Higher powers of a skew hat matrix obey the same cubic recurrence.
This reduces every power of K to the span of K and K², and is the
algebraic prerequisite for summing the Rodrigues series. -/
theorem cosseratSO3Hat_pow_add_three
    (v : CosseratSO3Vector) (n : ℕ) :
    cosseratSO3Hat v ^ (n + 3) =
      (-(v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2)) •
        cosseratSO3Hat v ^ (n + 1) := by
  have hcube :
      cosseratSO3Hat v ^ 3 =
        (-(v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2)) • cosseratSO3Hat v := by
    simpa [pow_succ, pow_two] using cosseratSO3Hat_cube v
  calc
    cosseratSO3Hat v ^ (n + 3) =
        cosseratSO3Hat v ^ n * cosseratSO3Hat v ^ 3 := by
      rw [pow_add]
    _ = cosseratSO3Hat v ^ n *
        ((-(v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2)) • cosseratSO3Hat v) := by
      rw [hcube]
    _ = (-(v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2)) •
        (cosseratSO3Hat v ^ n * cosseratSO3Hat v) := by
      rw [mul_smul_comm]
    _ = (-(v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2)) •
        cosseratSO3Hat v ^ (n + 1) := by
      rw [← pow_succ]


/-- Odd powers of a skew hat matrix are scalar multiples of K. -/
theorem cosseratSO3Hat_pow_odd
    (v : CosseratSO3Vector) (n : ℕ) :
    cosseratSO3Hat v ^ (2 * n + 1) =
      (-(v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2)) ^ n • cosseratSO3Hat v := by
  induction n with
  | zero => simp
  | succ n ih =>
      have hrec := cosseratSO3Hat_pow_add_three v (2 * n)
      rw [show 2 * (n + 1) + 1 = 2 * n + 3 by omega, hrec, ih]
      simp [pow_succ, smul_smul, mul_comm, mul_left_comm, mul_assoc]

/-- Positive even powers of a skew hat matrix are scalar multiples of K². -/
theorem cosseratSO3Hat_pow_even
    (v : CosseratSO3Vector) (n : ℕ) :
    cosseratSO3Hat v ^ (2 * n + 2) =
      (-(v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2)) ^ n •
        (cosseratSO3Hat v * cosseratSO3Hat v) := by
  induction n with
  | zero => simp [pow_two]
  | succ n ih =>
      have hrec := cosseratSO3Hat_pow_add_three v (2 * n + 1)
      rw [show 2 * (n + 1) + 2 = (2 * n + 1) + 3 by omega,
        hrec, ih]
      simp [pow_succ, smul_smul, mul_comm, mul_left_comm, mul_assoc]





/-- The hat map is linear and continuous in the finite-dimensional
rotation-vector coordinates. Keeping it as a continuous linear map makes
the chain rule for the exponential available without introducing a
coordinate-wise derivative assumption. -/
def cosseratSO3HatCLM :
    CosseratSO3Vector →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ where
  toLinearMap :=
    { toFun := cosseratSO3Hat
      map_add' := by
        intro x y
        ext i j
        fin_cases i <;> fin_cases j <;> simp [cosseratSO3Hat] <;> ring
      map_smul' := by
        intro c x
        ext i j
        fin_cases i <;> fin_cases j <;> simp [cosseratSO3Hat] }
  cont := by
    change Continuous (fun v : CosseratSO3Vector => cosseratSO3Hat v)
    apply continuous_pi
    intro i
    apply continuous_pi
    intro j
    fin_cases i <;> fin_cases j <;> simp [cosseratSO3Hat] <;> continuity

/-- The concrete SO(3) exponential chart is Fréchet differentiable
at every rotation vector. Its derivative is obtained by composing the
general matrix-exponential derivative with the continuous hat map. -/
theorem cosseratSO3Exponential_matrix_hasFDerivAt
    (v : CosseratSO3Vector) :
    HasFDerivAt
      (fun w : CosseratSO3Vector =>
        NormedSpace.exp (cosseratSO3Hat w))
      ((∑' n : ℕ,
          matrixExponentialDerivativeSeriesTerm (cosseratSO3Hat v) n).comp
        cosseratSO3HatCLM)
      v := by
  exact (matrixExponential_hasFDerivAt (cosseratSO3Hat v)).comp v
    cosseratSO3HatCLM.hasFDerivAt

/-- Right multiplication by the inverse of Exp(hat(v)) is the
world-left trivialization from the ambient matrix space to the identity
tangent space. -/
def cosseratSO3WorldLeftTrivialization
    (v : CosseratSO3Vector) :
    Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ :=
  ContinuousLinearMap.mulLeftRight ℝ
    (Matrix (Fin 3) (Fin 3) ℝ) 1
    (NormedSpace.exp (cosseratSO3Hat v))⁻¹

/-- World-left trivialization of the exponential-chart differential.
This is the matrix-valued linear operator whose three-dimensional
coordinate representation is the SO(3) left Jacobian. -/
def cosseratSO3LeftTrivializedExponentialDerivative
    (v : CosseratSO3Vector) :
    CosseratSO3Vector →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ :=
  (cosseratSO3WorldLeftTrivialization v).comp
    ((∑' n : ℕ,
        matrixExponentialDerivativeSeriesTerm (cosseratSO3Hat v) n).comp
      cosseratSO3HatCLM)

/-- The world-left-trivialized exponential chart is differentiable at its
base point, with derivative given by the exact matrix-valued operator
above. The right factor fixes the base orientation to the identity. -/
theorem cosseratSO3LeftTrivializedExponential_hasFDerivAt
    (v : CosseratSO3Vector) :
    HasFDerivAt
      (fun w : CosseratSO3Vector =>
        cosseratSO3WorldLeftTrivialization v
          (NormedSpace.exp (cosseratSO3Hat w)))
      (cosseratSO3LeftTrivializedExponentialDerivative v)
      v := by
  have hT :
      HasFDerivAt
        (fun X : Matrix (Fin 3) (Fin 3) ℝ =>
          cosseratSO3WorldLeftTrivialization v X)
        (cosseratSO3WorldLeftTrivialization v)
        (NormedSpace.exp (cosseratSO3Hat v)) :=
    (cosseratSO3WorldLeftTrivialization v).hasFDerivAt
  have hExp := cosseratSO3Exponential_matrix_hasFDerivAt v
  have hComp := hT.comp v hExp
  convert hComp using 1 <;> rfl

/-- The world-left-trivialized exponential differential preserves
the SO(3) tangent space at every skew base point, for every skew
perturbation. This includes nonzero rotation angles. -/
theorem cosseratSO3LeftTrivializedExponentialDerivative_skew
    (v w : CosseratSO3Vector) :
    (cosseratSO3LeftTrivializedExponentialDerivative v w)ᵀ =
      -(cosseratSO3LeftTrivializedExponentialDerivative v w) := by
  change
    ((1 * ((∑' n : ℕ, matrixExponentialDerivativeSeriesTerm
      (cosseratSO3Hat v) n) (cosseratSO3Hat w)) *
      (NormedSpace.exp (cosseratSO3Hat v))⁻¹)ᵀ) =
    -(1 * ((∑' n : ℕ, matrixExponentialDerivativeSeriesTerm
      (cosseratSO3Hat v) n) (cosseratSO3Hat w)) *
      (NormedSpace.exp (cosseratSO3Hat v))⁻¹)
  simpa only [one_mul] using
    (matrixExponential_leftTrivializedDerivative_skew
      (cosseratSO3Hat v) (cosseratSO3Hat w)
      (cosseratSO3Hat_skew v) (cosseratSO3Hat_skew w))

/-- Coordinate extraction inverse to the hat map on its image.
For an arbitrary matrix this reads the three independent skew entries;
the proof that the world-left-trivialized derivative has skew image is
a separate tangent-space obligation. -/
def cosseratSO3VeeCLM :
    Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] CosseratSO3Vector where
  toLinearMap :=
    { toFun := fun A => ![A 2 1, A 0 2, A 1 0]
      map_add' := by
        intro A B
        ext i
        fin_cases i <;> simp
      map_smul' := by
        intro c A
        ext i
        fin_cases i <;> simp }
  cont := by
    apply continuous_pi
    intro i
    fin_cases i <;> simp <;> fun_prop

/-- The vee map is a left inverse of the hat map. -/
theorem cosseratSO3Vee_hat (v : CosseratSO3Vector) :
    cosseratSO3VeeCLM (cosseratSO3Hat v) = v := by
  ext i
  fin_cases i <;> simp [cosseratSO3VeeCLM, cosseratSO3Hat]

/-- On skew-symmetric matrices, hat and vee are inverse coordinate
maps. This isolates the algebraic coordinate identification from the
analytic obligation that the left-trivialized derivative has skew image. -/
theorem cosseratSO3Hat_vee_of_skew
    (A : Matrix (Fin 3) (Fin 3) ℝ)
    (hA : Aᵀ = -A) :
    cosseratSO3Hat (cosseratSO3VeeCLM A) = A := by
  have hentry (i j : Fin 3) : A i j = -A j i := by
    have h := congrArg (fun M : Matrix (Fin 3) (Fin 3) ℝ => M j i) hA
    simpa [Matrix.transpose_apply] using h
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [cosseratSO3Hat, cosseratSO3VeeCLM] <;>
    linarith [hentry 0 0, hentry 0 1, hentry 0 2,
      hentry 1 0, hentry 1 1, hentry 1 2,
      hentry 2 0, hentry 2 1, hentry 2 2]

/-- Three-dimensional coordinate operator induced by the exact
world-left-trivialized exponential differential. Its convention is fixed
by right multiplication with Exp(hat(v))⁻¹. Once skew-image preservation
is proved, this operator is exactly the repository's SO(3) left Jacobian. -/
def cosseratSO3LeftJacobian
    (v : CosseratSO3Vector) :
    CosseratSO3Vector →L[ℝ] CosseratSO3Vector :=
  cosseratSO3VeeCLM.comp
    (cosseratSO3LeftTrivializedExponentialDerivative v)

/-- The SO(3) left Jacobian is now the exact hat-coordinate
representation of the world-left-trivialized exponential differential,
not merely an arbitrary vee projection. -/
theorem cosseratSO3Hat_leftJacobian_eq_world_derivative
    (v w : CosseratSO3Vector) :
    cosseratSO3Hat (cosseratSO3LeftJacobian v w) =
      cosseratSO3LeftTrivializedExponentialDerivative v w := by
  apply cosseratSO3Hat_vee_of_skew
  exact cosseratSO3LeftTrivializedExponentialDerivative_skew v w

/-- At zero rotation, the world-left-trivialized differential is
the identity in rotation-vector coordinates. This fixes the normalization
of the left Jacobian independently of its nonzero-angle closed form. -/
theorem cosseratSO3LeftJacobian_zero :
    cosseratSO3LeftJacobian (0 : CosseratSO3Vector) =
      ContinuousLinearMap.id ℝ CosseratSO3Vector := by
  ext δ i
  change cosseratSO3VeeCLM
    ((ContinuousLinearMap.mulLeftRight ℝ
      (Matrix (Fin 3) (Fin 3) ℝ) 1
      (NormedSpace.exp (cosseratSO3Hat (0 : CosseratSO3Vector)))⁻¹)
      ((∑' n : ℕ, matrixExponentialDerivativeSeriesTerm
        (cosseratSO3Hat (0 : CosseratSO3Vector)) n)
        (cosseratSO3Hat δ))) i = δ i
  have hhat0 :
      cosseratSO3Hat (0 : CosseratSO3Vector) = 0 := by
    ext r c
    fin_cases r <;> fin_cases c <;> simp [cosseratSO3Hat]
  rw [hhat0, matrixExponentialDerivativeSeries_zero]
  simp [cosseratSO3VeeCLM, cosseratSO3Hat]
  fin_cases i <;> rfl

/-- The coordinate Jacobian is the vee extraction of the
world-left-trivialized tangent matrix. -/
theorem cosseratSO3LeftJacobian_apply
    (v δ : CosseratSO3Vector) :
    cosseratSO3LeftJacobian v δ =
      cosseratSO3VeeCLM
        (cosseratSO3LeftTrivializedExponentialDerivative v δ) := rfl

/-- Conditional matrix representation of the vector-coordinate left
Jacobian. The only additional hypothesis is that the exact
world-left-trivialized derivative lies in so(3). -/
theorem cosseratSO3LeftJacobian_matrix_representation
    (v δ : CosseratSO3Vector)
    (hskew :
      (cosseratSO3LeftTrivializedExponentialDerivative v δ)ᵀ =
        -cosseratSO3LeftTrivializedExponentialDerivative v δ) :
    cosseratSO3Hat (cosseratSO3LeftJacobian v δ) =
      cosseratSO3LeftTrivializedExponentialDerivative v δ := by
  rw [cosseratSO3LeftJacobian_apply]
  exact cosseratSO3Hat_vee_of_skew
    (cosseratSO3LeftTrivializedExponentialDerivative v δ) hskew

/-- At the identity rotation, the Fréchet derivative of the concrete
matrix-exponential SO(3) chart is exactly the hat map. This is the
zero-rotation base case for the general left-Jacobian differential. -/
theorem cosseratSO3Exponential_matrix_hasFDerivAt_zero :
    HasFDerivAt
      (fun v : CosseratSO3Vector =>
        NormedSpace.exp (cosseratSO3Hat v))
      cosseratSO3HatCLM
      0 := by
  have hExp := matrixExponential_hasFDerivAt_zero
  have hHat :
      HasFDerivAt cosseratSO3Hat cosseratSO3HatCLM 0 :=
    cosseratSO3HatCLM.hasFDerivAt
  have hHat_zero : cosseratSO3Hat (0 : CosseratSO3Vector) = 0 := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [cosseratSO3Hat]
  have hExp_at_hat_zero :
      HasFDerivAt
        (fun A : Matrix (Fin 3) (Fin 3) ℝ => NormedSpace.exp A)
        (1 : Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ)
        (cosseratSO3Hat 0) := by
    simpa [hHat_zero] using hExp
  have hComp := hExp_at_hat_zero.comp 0 hHat
  convert hComp using 1 <;> rfl

/-- The concrete SO(3) exponential, defined by the matrix exponential of
the skew matrix associated with the rotation vector. -/
def cosseratSO3Exponential (v : CosseratSO3Vector) : CosseratSO3 :=
  ⟨NormedSpace.exp (cosseratSO3Hat v),
    matrixExponential_mem_specialOrthogonalGroup_of_skew
      (cosseratSO3Hat v) (cosseratSO3Hat_skew v)⟩

@[simp] theorem cosseratSO3Exponential_zero :
    cosseratSO3Exponential (0 : CosseratSO3Vector) = 1 := by
  apply Subtype.ext
  have hzero : cosseratSO3Hat (0 : CosseratSO3Vector) =
      (0 : Matrix (Fin 3) (Fin 3) ℝ) := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [cosseratSO3Hat]
  change NormedSpace.exp (cosseratSO3Hat 0) = 1
  rw [hzero, NormedSpace.exp_zero]

/-- A concrete world-frame SO(3) retraction given by Exp(δθ). -/
def cosseratSO3ExponentialRetraction : CosseratSO3Retraction where
  increment := cosseratSO3Exponential
  increment_zero := cosseratSO3Exponential_zero

end ConcreteSO3Exponential

/-- World-frame left multiplication of a base orientation by a
rotation-valued increment. -/
def cosseratWorldLeftRotationUpdate
    (increment base : CosseratSO3) : CosseratSO3 :=
  increment * base

/-- The world-frame update remains in SO(3), including its determinant-one
and orthogonality invariants. -/
theorem cosseratWorldLeftRotationUpdate_isProper
    (increment base : CosseratSO3) :
    (cosseratWorldLeftRotationUpdate increment base).val ∈
      Matrix.specialOrthogonalGroup (Fin 3) ℝ :=
  (cosseratWorldLeftRotationUpdate increment base).property

/-- The matrix representation of the world-frame left update is ordinary
matrix multiplication in the same order as the Python and C++ references. -/
@[simp] theorem cosseratWorldLeftRotationUpdate_val
    (increment base : CosseratSO3) :
    (cosseratWorldLeftRotationUpdate increment base).val =
      increment.val * base.val := rfl

/-- Orthogonality and determinant one are both available from the SO(3)
subtype invariant. -/
theorem cosseratWorldLeftRotationUpdate_orthogonal_det
    (increment base : CosseratSO3) :
    (cosseratWorldLeftRotationUpdate increment base).val ∈
        Matrix.orthogonalGroup (Fin 3) ℝ ∧
      (cosseratWorldLeftRotationUpdate increment base).val.det = 1 := by
  exact Matrix.mem_specialOrthogonalGroup_iff.mp
    (cosseratWorldLeftRotationUpdate_isProper increment base)

/-- The node-local chart splits six coordinates into world translation and
a three-vector rotation increment.  The increment map is applied on the
left of the node's base orientation, matching the chosen world-frame
convention. -/
def cosseratSO3NodeChart
    (retraction : CosseratSO3Retraction)
    (base : CosseratSO3NodeConfiguration)
    (coordinates : Fin 6 → ℝ) : CosseratSO3NodeConfiguration where
  position := fun i => base.position i + coordinates ⟨i.val, by omega⟩
  orientation :=
    cosseratWorldLeftRotationUpdate
      (retraction.increment (fun i => coordinates ⟨i.val + 3, by omega⟩))
      base.orientation

/-- Every orientation produced by the six-coordinate node chart is a
proper rotation.  This is a type-level invariant, not a floating-point
projection or post-update correction. -/
theorem cosseratSO3NodeChart_orientation_isProper
    (retraction : CosseratSO3Retraction)
    (base : CosseratSO3NodeConfiguration)
    (coordinates : Fin 6 → ℝ) :
    (cosseratSO3NodeChart retraction base coordinates).orientation.val ∈
      Matrix.specialOrthogonalGroup (Fin 3) ℝ :=
  (cosseratSO3NodeChart retraction base coordinates).orientation.property

/-- The zero local coordinate leaves the node configuration unchanged. -/
theorem cosseratSO3NodeChart_zero
    (retraction : CosseratSO3Retraction)
    (base : CosseratSO3NodeConfiguration) :
    cosseratSO3NodeChart retraction base (0 : Fin 6 → ℝ) = base := by
  cases base with
  | mk position orientation =>
      have hincrement :
          retraction.increment (fun _ : Fin 3 => (0 : ℝ)) = 1 := by
        change retraction.increment (0 : CosseratSO3Vector) = 1
        exact retraction.increment_zero
      simp [cosseratSO3NodeChart, cosseratWorldLeftRotationUpdate,
        hincrement]

/-- Relative edge rotation, formed entirely inside SO(3).  The rest-relative
rotation is also an SO(3) element, so inverse and multiplication preserve
the proper-rotation invariant without unconstrained matrix assumptions. -/
def cosseratSO3RelativeEdgeRotation
    (left right restRelative : CosseratSO3) : CosseratSO3 :=
  left⁻¹ * right * restRelative⁻¹

/-- The relative edge rotation is a proper rotation. -/
theorem cosseratSO3RelativeEdgeRotation_isProper
    (left right restRelative : CosseratSO3) :
    (cosseratSO3RelativeEdgeRotation left right restRelative).val ∈
      Matrix.specialOrthogonalGroup (Fin 3) ℝ :=
  (cosseratSO3RelativeEdgeRotation left right restRelative).property

/-- Relative rotation under independent world-frame left increments.
Expanding the inverse of the left-updated source orientation gives
R_left⁻¹ Δ_left⁻¹ Δ_right R_right R_rest⁻¹, fixing the perturbation
convention used by the analytic strain Jacobians. -/
theorem cosseratSO3RelativeEdgeRotation_worldLeftUpdates
    (leftIncrement rightIncrement left right restRelative : CosseratSO3) :
    cosseratSO3RelativeEdgeRotation
        (cosseratWorldLeftRotationUpdate leftIncrement left)
        (cosseratWorldLeftRotationUpdate rightIncrement right)
        restRelative =
      left⁻¹ * leftIncrement⁻¹ * rightIncrement * right *
        restRelative⁻¹ := by
  simp [cosseratSO3RelativeEdgeRotation,
    cosseratWorldLeftRotationUpdate, mul_assoc]

/-- A principal logarithm is defined only on an explicit admissible subset
of SO(3).  The predicate is intentionally supplied by the model so that
the branch/cut-locus convention cannot be silently widened.  This structure
does not yet assert a differential formula. -/
structure CosseratSO3PrincipalLog where
  principalDomain : CosseratSO3 → Prop
  domain_isOpen : IsOpen {rotation | principalDomain rotation}
  value : (rotation : CosseratSO3) → principalDomain rotation →
    CosseratSO3Vector

/-- The half-trace of a proper rotation is the cosine of its principal
rotation angle. -/
def cosseratSO3PrincipalTraceCosine
    (rotation : CosseratSO3) : ℝ :=
  (Matrix.trace rotation.val - 1) / 2

/-- The principal angle associated with an SO(3) matrix, taking values in
[0, π]. -/
noncomputable def cosseratSO3PrincipalAngle
    (rotation : CosseratSO3) : ℝ :=
  Real.arccos (cosseratSO3PrincipalTraceCosine rotation)

/-- The π cut locus, characterized by the principal angle reaching π. -/
def cosseratSO3PrincipalCutLocus
    (rotation : CosseratSO3) : Prop :=
  cosseratSO3PrincipalAngle rotation = Real.pi

/-- The principal-logarithm chart domain: proper rotations whose trace is
strictly greater than -1. This is the open complement of the π cut locus. -/
def cosseratSO3PrincipalDomain
    (rotation : CosseratSO3) : Prop :=
  -1 < Matrix.trace rotation.val

/-- Every diagonal entry of a real orthogonal matrix is at most one.
The row norm identity follows from A * Aᵀ = I. -/
theorem cosseratSO3_diagonal_le_one
    (rotation : CosseratSO3) (i : Fin 3) :
    rotation.val i i ≤ 1 := by
  have hOrthogonal :
      rotation.val * (Matrix.transpose rotation.val) = 1 :=
    Iff.mp (Matrix.mem_orthogonalGroup_iff (Fin 3) ℝ)
      (Matrix.mem_specialOrthogonalGroup_iff.mp rotation.property).1
  have hrow :
      ∑ j : Fin 3, (rotation.val i j) ^ 2 = 1 := by
    have h := congrArg
      (fun M : Matrix (Fin 3) (Fin 3) ℝ => M i i) hOrthogonal
    simpa [Matrix.mul_apply, Matrix.transpose_apply, pow_two] using h
  have hsingle :
      (rotation.val i i) ^ 2 ≤
        ∑ j : Fin 3, (rotation.val i j) ^ 2 :=
    Finset.single_le_sum
      (fun j _ => sq_nonneg (rotation.val i j))
      (Finset.mem_univ i)
  have hsq : (rotation.val i i) ^ 2 ≤ 1 := by
    simpa [hrow] using hsingle
  nlinarith [sq_nonneg (rotation.val i i - 1)]

/-- The trace of a three-dimensional proper rotation is at most three. -/
theorem cosseratSO3_trace_le_three
    (rotation : CosseratSO3) :
    Matrix.trace rotation.val ≤ 3 := by
  calc
    Matrix.trace rotation.val =
        ∑ i : Fin 3, rotation.val i i := by
      simp [Matrix.trace]
    _ ≤ ∑ i : Fin 3, (1 : ℝ) := by
      apply Finset.sum_le_sum
      intro i hi
      exact cosseratSO3_diagonal_le_one rotation i
    _ = 3 := by norm_num

/-- A proper rotation with trace three is the identity. The proof
uses the orthogonal row-norm identities: equality in the diagonal bounds
forces every diagonal entry to one, and then every off-diagonal entry
vanishes. -/
theorem cosseratSO3_eq_one_of_trace_eq_three
    (rotation : CosseratSO3)
    (hTrace : Matrix.trace rotation.val = 3) :
    rotation.val = 1 := by
  let M := rotation.val
  have hsum : M 0 0 + (M 1 1 + M 2 2) = 3 := by
    change (∑ i : Fin 3, M i i) = 3 at hTrace
    rw [Fin.sum_univ_succ, Fin.sum_univ_succ] at hTrace
    simpa using hTrace
  have hdiag0 : M 0 0 = 1 := by
    have h1 := cosseratSO3_diagonal_le_one rotation 1
    have h2 := cosseratSO3_diagonal_le_one rotation 2
    have h0 := cosseratSO3_diagonal_le_one rotation 0
    linarith
  have hdiag1 : M 1 1 = 1 := by
    have h0 := cosseratSO3_diagonal_le_one rotation 0
    have h2 := cosseratSO3_diagonal_le_one rotation 2
    have h1 := cosseratSO3_diagonal_le_one rotation 1
    linarith
  have hdiag2 : M 2 2 = 1 := by
    have h0 := cosseratSO3_diagonal_le_one rotation 0
    have h1 := cosseratSO3_diagonal_le_one rotation 1
    have h2 := cosseratSO3_diagonal_le_one rotation 2
    linarith
  have hOrth :
      M * Matrix.transpose M = 1 :=
    (Matrix.mem_orthogonalGroup_iff (Fin 3) ℝ).mp
      (Matrix.mem_specialOrthogonalGroup_iff.mp rotation.property).1
  have hRowNorm (i : Fin 3) :
      ∑ j : Fin 3, M i j ^ 2 = 1 := by
    have h := congrArg
      (fun A : Matrix (Fin 3) (Fin 3) ℝ => A i i) hOrth
    simpa [Matrix.mul_apply, Matrix.transpose_apply, pow_two] using h
  have hRow0 :
      M 0 0 ^ 2 + (M 0 1 ^ 2 + M 0 2 ^ 2) = 1 := by
    simpa [Fin.sum_univ_succ] using hRowNorm 0
  have hRow1 :
      M 1 0 ^ 2 + (M 1 1 ^ 2 + M 1 2 ^ 2) = 1 := by
    simpa [Fin.sum_univ_succ] using hRowNorm 1
  have hRow2 :
      M 2 0 ^ 2 + (M 2 1 ^ 2 + M 2 2 ^ 2) = 1 := by
    simpa [Fin.sum_univ_succ] using hRowNorm 2
  have hOff01 : M 0 1 = 0 := by
    rw [hdiag0] at hRow0
    nlinarith [sq_nonneg (M 0 1), sq_nonneg (M 0 2)]
  have hOff02 : M 0 2 = 0 := by
    rw [hdiag0] at hRow0
    nlinarith [sq_nonneg (M 0 1), sq_nonneg (M 0 2)]
  have hOff10 : M 1 0 = 0 := by
    rw [hdiag1] at hRow1
    nlinarith [sq_nonneg (M 1 0), sq_nonneg (M 1 2)]
  have hOff12 : M 1 2 = 0 := by
    rw [hdiag1] at hRow1
    nlinarith [sq_nonneg (M 1 0), sq_nonneg (M 1 2)]
  have hOff20 : M 2 0 = 0 := by
    rw [hdiag2] at hRow2
    nlinarith [sq_nonneg (M 2 0), sq_nonneg (M 2 1)]
  have hOff21 : M 2 1 = 0 := by
    rw [hdiag2] at hRow2
    nlinarith [sq_nonneg (M 2 0), sq_nonneg (M 2 1)]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [M, hdiag0, hdiag1, hdiag2,
      hOff01, hOff02, hOff10, hOff12, hOff20, hOff21]

/-- A proper three-dimensional rotation has a reciprocal
characteristic polynomial. This is the coefficient-level SO(3)
constraint obtained from det(R)=1 and R⁻¹=Rᵀ. -/
theorem cosseratSO3_charpoly_self_reciprocal
    (rotation : CosseratSO3) :
    rotation.val.charpoly = -rotation.val.charpolyRev := by
  let M := rotation.val
  have hProperty :=
    (Matrix.mem_specialOrthogonalGroup_iff.mp rotation.property)
  have hOrthogonal : M * Matrix.transpose M = 1 :=
    (Matrix.mem_orthogonalGroup_iff (Fin 3) ℝ).mp hProperty.1
  have hdet : M.det = 1 := hProperty.2
  have hUnitDet : IsUnit M.det := by
    rw [hdet]
    exact isUnit_one
  have hUnit : IsUnit M :=
    (Matrix.isUnit_iff_isUnit_det M).2 hUnitDet
  have hInv : M⁻¹ = Matrix.transpose M :=
    Matrix.inv_eq_right_inv hOrthogonal
  have hChar := Matrix.charpoly_inv M hUnit
  rw [hInv, Matrix.charpoly_transpose] at hChar
  norm_num [Fintype.card_fin, hdet] at hChar
  simpa [M] using hChar

/-- The linear characteristic-polynomial coefficient of a proper
three-dimensional rotation equals its trace. -/
theorem cosseratSO3_charpoly_coeff_one_eq_trace
    (rotation : CosseratSO3) :
    rotation.val.charpoly.coeff 1 = Matrix.trace rotation.val := by
  have h := congrArg
    (fun p : Polynomial ℝ => p.coeff 1)
    (cosseratSO3_charpoly_self_reciprocal rotation)
  simpa [Matrix.coeff_charpolyRev_eq_neg_trace] using h

/-- The quadratic characteristic-polynomial coefficient is minus the
trace, by the general trace/coefficient identity. -/
theorem cosseratSO3_charpoly_coeff_two_eq_neg_trace
    (rotation : CosseratSO3) :
    rotation.val.charpoly.coeff 2 = -Matrix.trace rotation.val := by
  have h := Matrix.trace_eq_neg_charpoly_coeff rotation.val
  have h' : Matrix.trace rotation.val =
      -rotation.val.charpoly.coeff 2 := by
    simpa [Fintype.card_fin] using h
  linarith

/-- The constant coefficient of the characteristic polynomial of a
proper three-dimensional rotation is -1. -/
theorem cosseratSO3_charpoly_coeff_zero
    (rotation : CosseratSO3) :
    rotation.val.charpoly.coeff 0 = -1 := by
  have h := Matrix.det_eq_sign_charpoly_coeff rotation.val
  have hdet :
      Matrix.det rotation.val = 1 :=
    (Matrix.mem_specialOrthogonalGroup_iff.mp rotation.property).2
  rw [hdet] at h
  norm_num [Fintype.card_fin] at h
  linarith

/-- The leading characteristic-polynomial coefficient of a proper
three-dimensional rotation is one. -/
theorem cosseratSO3_charpoly_coeff_three
    (rotation : CosseratSO3) :
    rotation.val.charpoly.coeff 3 = 1 := by
  have hdeg :
      rotation.val.charpoly.natDegree = 3 := by
    simpa using Matrix.charpoly_natDegree_eq_dim rotation.val
  simpa only [hdeg] using
    (Matrix.charpoly_monic rotation.val).coeff_natDegree

/-- Cayley-Hamilton specialized to a proper three-dimensional
rotation, with the reciprocal characteristic-polynomial coefficients
already established above. -/
theorem cosseratSO3_cayleyHamilton
    (rotation : CosseratSO3) :
    rotation.val ^ 3 -
        Matrix.trace rotation.val • rotation.val ^ 2 +
      Matrix.trace rotation.val • rotation.val - 1 = 0 := by
  let M := rotation.val
  let t := Matrix.trace M
  have hdeg : M.charpoly.natDegree = 3 := by
    simpa [Fintype.card_fin] using Matrix.charpoly_natDegree_eq_dim M
  have hCoeff0 : M.charpoly.coeff 0 = -1 :=
    cosseratSO3_charpoly_coeff_zero rotation
  have hCoeff1 : M.charpoly.coeff 1 = Matrix.trace M :=
    cosseratSO3_charpoly_coeff_one_eq_trace rotation
  have hCoeff2 : M.charpoly.coeff 2 = -Matrix.trace M :=
    cosseratSO3_charpoly_coeff_two_eq_neg_trace rotation
  have hCoeff3 : M.charpoly.coeff 3 = 1 :=
    cosseratSO3_charpoly_coeff_three rotation
  have hEval := Matrix.aeval_self_charpoly M
  rw [Polynomial.aeval_eq_sum_range, hdeg] at hEval
  have hEval' :
      (-1 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ) +
        t • M + (-t) • M ^ 2 + (1 : ℝ) • M ^ 3 = 0 := by
    simpa [t, Finset.sum_range_succ, hCoeff0, hCoeff1,
      hCoeff2, hCoeff3, pow_zero, pow_one] using hEval
  calc
    M ^ 3 - t • M ^ 2 + t • M - 1 =
        (-1 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ) +
          t • M + (-t) • M ^ 2 + (1 : ℝ) • M ^ 3 := by
      simp only [sub_eq_add_neg, neg_smul, one_smul]
      abel
    _ = 0 := hEval'

/-- The half-trace cosine belongs to (-1, 1] on the declared principal
domain. The lower bound is exactly the exclusion of the π cut locus. -/
theorem cosseratSO3PrincipalTraceCosine_mem_Ioc
    (rotation : CosseratSO3)
    (hDomain : cosseratSO3PrincipalDomain rotation) :
    cosseratSO3PrincipalTraceCosine rotation ∈ Set.Ioc (-1) 1 := by
  constructor
  · unfold cosseratSO3PrincipalTraceCosine cosseratSO3PrincipalDomain at *
    linarith
  · unfold cosseratSO3PrincipalTraceCosine
    have htrace := cosseratSO3_trace_le_three rotation
    linarith

/-- The explicit trace condition is equivalent to having principal angle
strictly below π. -/
theorem cosseratSO3PrincipalDomain_iff_angle_lt_pi
    (rotation : CosseratSO3) :
    cosseratSO3PrincipalDomain rotation ↔
      cosseratSO3PrincipalAngle rotation < Real.pi := by
  rw [cosseratSO3PrincipalAngle, Real.arccos_lt_pi]
  unfold cosseratSO3PrincipalDomain cosseratSO3PrincipalTraceCosine
  constructor <;> intro h <;> linarith

/-- The angle reaches π exactly on the trace-defined cut locus. -/
theorem cosseratSO3PrincipalCutLocus_iff_trace_le_neg_one
    (rotation : CosseratSO3) :
    cosseratSO3PrincipalCutLocus rotation ↔
      Matrix.trace rotation.val ≤ -1 := by
  rw [cosseratSO3PrincipalCutLocus, cosseratSO3PrincipalAngle,
    Real.arccos_eq_pi]
  unfold cosseratSO3PrincipalTraceCosine
  constructor <;> intro h <;> linarith

/-- The declared principal domain is exactly the complement of the π
cut locus. -/
theorem cosseratSO3PrincipalDomain_iff_not_cutLocus
    (rotation : CosseratSO3) :
    cosseratSO3PrincipalDomain rotation ↔
      ¬ cosseratSO3PrincipalCutLocus rotation := by
  rw [cosseratSO3PrincipalCutLocus_iff_trace_le_neg_one]
  unfold cosseratSO3PrincipalDomain
  constructor <;> intro h <;> linarith

/-- The principal-logarithm domain is open in the relative topology of SO(3).
Its defining function is the continuous matrix trace. -/
theorem cosseratSO3PrincipalDomain_isOpen :
    IsOpen {rotation : CosseratSO3 |
      cosseratSO3PrincipalDomain rotation} := by
  have htrace : Continuous
      (fun rotation : CosseratSO3 => Matrix.trace rotation.val) := by
    fun_prop [Matrix.trace]
  change IsOpen {rotation : CosseratSO3 |
    (-1 : ℝ) < Matrix.trace rotation.val}
  exact isOpen_lt continuous_const htrace

/-- The principal angle is nonnegative. -/
theorem cosseratSO3PrincipalAngle_nonneg
    (rotation : CosseratSO3) :
    0 ≤ cosseratSO3PrincipalAngle rotation :=
  Real.arccos_nonneg _

/-- The principal angle is strictly below π on the declared domain. -/
theorem cosseratSO3PrincipalAngle_lt_pi
    (rotation : CosseratSO3)
    (hDomain : cosseratSO3PrincipalDomain rotation) :
    cosseratSO3PrincipalAngle rotation < Real.pi :=
  (cosseratSO3PrincipalDomain_iff_angle_lt_pi rotation).mp hDomain

/-- Cosine of the principal angle recovers the half-trace on the domain. -/
theorem cosseratSO3PrincipalAngle_cos
    (rotation : CosseratSO3)
    (hDomain : cosseratSO3PrincipalDomain rotation) :
    Real.cos (cosseratSO3PrincipalAngle rotation) =
      cosseratSO3PrincipalTraceCosine rotation := by
  have hcos := cosseratSO3PrincipalTraceCosine_mem_Ioc rotation hDomain
  exact Real.cos_arccos (le_of_lt hcos.1) hcos.2

/-- The principal angle is zero exactly when the trace is three. -/
theorem cosseratSO3PrincipalAngle_eq_zero_iff
    (rotation : CosseratSO3) :
    cosseratSO3PrincipalAngle rotation = 0 ↔
      Matrix.trace rotation.val = 3 := by
  rw [cosseratSO3PrincipalAngle, Real.arccos_eq_zero]
  unfold cosseratSO3PrincipalTraceCosine
  constructor
  · intro h
    have htrace := cosseratSO3_trace_le_three rotation
    linarith
  · intro h
    linarith

/-- The sine of the principal angle is strictly positive away from the
identity-angle case on the declared domain. -/
theorem cosseratSO3PrincipalAngle_sin_pos
    (rotation : CosseratSO3)
    (hDomain : cosseratSO3PrincipalDomain rotation)
    (hAngle : 0 < cosseratSO3PrincipalAngle rotation) :
    0 < Real.sin (cosseratSO3PrincipalAngle rotation) :=
  Real.sin_pos_of_pos_of_lt_pi hAngle
    (cosseratSO3PrincipalAngle_lt_pi rotation hDomain)

/-- The skew-symmetric part of a rotation matrix, normalized by one half.
Its vee coordinates are sin(theta) times the rotation axis. -/
def cosseratSO3PrincipalSkewPart
    (rotation : CosseratSO3) :
    Matrix (Fin 3) (Fin 3) ℝ :=
  (1 / 2 : ℝ) • (rotation.val - Matrix.transpose rotation.val)

/-- The normalized skew part is skew-symmetric. -/
theorem cosseratSO3PrincipalSkewPart_skew
    (rotation : CosseratSO3) :
    Matrix.transpose (cosseratSO3PrincipalSkewPart rotation) =
      -cosseratSO3PrincipalSkewPart rotation := by
  ext i j
  simp [cosseratSO3PrincipalSkewPart, Matrix.transpose_apply]
  ring

/-- On skew matrices, the hat of the vee coordinates reconstructs the
matrix. -/
theorem cosseratSO3PrincipalSkewPart_hat_vee
    (rotation : CosseratSO3) :
    cosseratSO3Hat
        (cosseratSO3VeeCLM (cosseratSO3PrincipalSkewPart rotation)) =
      cosseratSO3PrincipalSkewPart rotation :=
  cosseratSO3Hat_vee_of_skew
    (cosseratSO3PrincipalSkewPart rotation)
    (cosseratSO3PrincipalSkewPart_skew rotation)

/-- The concrete principal logarithm vector on the open trace>-1 branch.
At zero principal angle it is assigned the identity value zero; at positive
angle it is theta/sin(theta) times the vee coordinates of
(R - Rᵀ)/2, i.e. theta/(2 sin(theta)) vee(R - Rᵀ). -/
noncomputable def cosseratSO3PrincipalLogValue
    (rotation : CosseratSO3)
    (hDomain : cosseratSO3PrincipalDomain rotation) :
    CosseratSO3Vector :=
  let θ := cosseratSO3PrincipalAngle rotation
  if hθ : θ = 0 then 0 else
    (θ / Real.sin θ) •
      cosseratSO3VeeCLM (cosseratSO3PrincipalSkewPart rotation)

/-- Away from the identity-angle case, the concrete principal logarithm
is the standard axis-angle formula. -/
theorem cosseratSO3PrincipalLogValue_eq_formula
    (rotation : CosseratSO3)
    (hDomain : cosseratSO3PrincipalDomain rotation)
    (hAngle : cosseratSO3PrincipalAngle rotation ≠ 0) :
    cosseratSO3PrincipalLogValue rotation hDomain =
      (cosseratSO3PrincipalAngle rotation /
        Real.sin (cosseratSO3PrincipalAngle rotation)) •
        cosseratSO3VeeCLM (cosseratSO3PrincipalSkewPart rotation) := by
  simp [cosseratSO3PrincipalLogValue, hAngle]

/-- At the zero-angle point, the concrete principal logarithm
takes the zero rotation-vector value. -/
theorem cosseratSO3PrincipalLogValue_eq_zero_of_angle_eq_zero
    (rotation : CosseratSO3)
    (hDomain : cosseratSO3PrincipalDomain rotation)
    (hAngle : cosseratSO3PrincipalAngle rotation = 0) :
    cosseratSO3PrincipalLogValue rotation hDomain = 0 := by
  simp [cosseratSO3PrincipalLogValue, hAngle]

/-- In hat coordinates, the nonzero-angle principal logarithm is exactly
the scaled skew part of the rotation matrix. This is the matrix-valued
axis-angle logarithm formula. -/
theorem cosseratSO3PrincipalLogValue_hat_eq_formula
    (rotation : CosseratSO3)
    (hDomain : cosseratSO3PrincipalDomain rotation)
    (hAngle : cosseratSO3PrincipalAngle rotation ≠ 0) :
    cosseratSO3Hat (cosseratSO3PrincipalLogValue rotation hDomain) =
      (cosseratSO3PrincipalAngle rotation /
        Real.sin (cosseratSO3PrincipalAngle rotation)) •
        cosseratSO3PrincipalSkewPart rotation := by
  rw [cosseratSO3PrincipalLogValue_eq_formula rotation hDomain hAngle]
  change cosseratSO3HatCLM
      ((cosseratSO3PrincipalAngle rotation /
        Real.sin (cosseratSO3PrincipalAngle rotation)) •
        cosseratSO3VeeCLM (cosseratSO3PrincipalSkewPart rotation)) = _
  rw [map_smul]
  exact congrArg
    (fun M : Matrix (Fin 3) (Fin 3) ℝ =>
      (cosseratSO3PrincipalAngle rotation /
        Real.sin (cosseratSO3PrincipalAngle rotation)) • M)
    (cosseratSO3PrincipalSkewPart_hat_vee rotation)

/-- The square of the skew part of a proper three-dimensional
rotation is determined by its trace. This is the matrix identity needed
to reconstruct the Rodrigues formula from the principal logarithm. -/
theorem cosseratSO3PrincipalSkewPart_mul_self
    (rotation : CosseratSO3) :
    cosseratSO3PrincipalSkewPart rotation *
        cosseratSO3PrincipalSkewPart rotation =
      ((1 + cosseratSO3PrincipalTraceCosine rotation) / 2) •
        (rotation.val + Matrix.transpose rotation.val -
          (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)) := by
  let M := rotation.val
  let MT := Matrix.transpose M
  let t := Matrix.trace M
  let c := cosseratSO3PrincipalTraceCosine rotation
  let S := cosseratSO3PrincipalSkewPart rotation
  have hProperty :=
    (Matrix.mem_specialOrthogonalGroup_iff.mp rotation.property)
  have hOrth : M * MT = 1 :=
    (Matrix.mem_orthogonalGroup_iff (Fin 3) ℝ).mp hProperty.1
  have hOrthT : MT * M = 1 :=
    (Matrix.mem_orthogonalGroup_iff' (Fin 3) ℝ).mp hProperty.1
  have hCayley := cosseratSO3_cayleyHamilton rotation
  have hRightRaw := congrArg (fun A : Matrix (Fin 3) (Fin 3) ℝ => A * MT) hCayley
  have hRight :
      M ^ 2 - t • M + t • (1 : Matrix (Fin 3) (Fin 3) ℝ) - MT = 0 := by
    simpa [M, t, Matrix.sub_mul, Matrix.add_mul, smul_mul_assoc,
      Matrix.mul_assoc, pow_succ, hOrth] using hRightRaw
  have hLeftRaw := congrArg Matrix.transpose hRight
  have hLeft :
      MT ^ 2 - t • MT + t • (1 : Matrix (Fin 3) (Fin 3) ℝ) - M = 0 := by
    simpa [MT, Matrix.transpose_sub, Matrix.transpose_add,
      Matrix.transpose_smul, Matrix.transpose_one,
      Matrix.transpose_mul, Matrix.transpose_transpose, pow_two] using hLeftRaw
  have hCombined :
      M ^ 2 + MT ^ 2 -
          (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ) =
        (t + 1) •
          (M + MT - (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)) := by
    ext i j
    have hRightEntry :=
      congrArg (fun A : Matrix (Fin 3) (Fin 3) ℝ => A i j) hRight
    have hLeftEntry :=
      congrArg (fun A : Matrix (Fin 3) (Fin 3) ℝ => A i j) hLeft
    simp [Matrix.sub_apply, Matrix.smul_apply] at hRightEntry hLeftEntry
    simp [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply]
    nlinarith [hRightEntry, hLeftEntry]
  have hSkewExpand :
      (M - MT) * (M - MT) =
        M ^ 2 + MT ^ 2 -
          (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ) := by
    calc
      (M - MT) * (M - MT) =
          M * (M - MT) - MT * (M - MT) := by
            rw [Matrix.sub_mul]
      _ = (M * M - M * MT) - (MT * M - MT * MT) := by
            rw [Matrix.mul_sub, Matrix.mul_sub]
      _ = M ^ 2 + MT ^ 2 -
          (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ) := by
            rw [hOrth, hOrthT, pow_two]
            rw [pow_two]
            module
  have hSkewProduct :
      S * S =
        (1 / 4 : ℝ) •
          (M ^ 2 + MT ^ 2 -
            (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)) := by
    change
      ((1 / 2 : ℝ) • (M - MT)) *
          ((1 / 2 : ℝ) • (M - MT)) = _
    calc
      _ = (1 / 4 : ℝ) • ((M - MT) * (M - MT)) := by
        rw [smul_mul_assoc, mul_smul_comm, smul_smul]
        norm_num
      _ = _ := congrArg
        (fun A : Matrix (Fin 3) (Fin 3) ℝ => (1 / 4 : ℝ) • A)
        hSkewExpand
  have htc : t = 2 * c + 1 := by
    dsimp [c, t, cosseratSO3PrincipalTraceCosine]
    ring
  change S * S =
    ((1 + c) / 2) •
      (M + MT - (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ))
  calc
    S * S =
        (1 / 4 : ℝ) •
          (M ^ 2 + MT ^ 2 -
            (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)) :=
      hSkewProduct
    _ = (1 / 4 : ℝ) •
        ((t + 1) •
          (M + MT - (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ))) := by
      rw [hCombined]
    _ = ((1 / 4 : ℝ) * (t + 1)) •
        (M + MT - (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)) := by
      rw [smul_smul]
    _ = ((1 + c) / 2) •
        (M + MT - (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)) := by
      congr 1
      rw [htc]
      ring

/-- The squared norm of the skew part, expressed invariantly
through the half-trace cosine. -/
theorem cosseratSO3PrincipalSkewPart_trace_mul_self
    (rotation : CosseratSO3) :
    Matrix.trace
        (cosseratSO3PrincipalSkewPart rotation *
          cosseratSO3PrincipalSkewPart rotation) =
      -2 * (1 - cosseratSO3PrincipalTraceCosine rotation ^ 2) := by
  let M := rotation.val
  let c := cosseratSO3PrincipalTraceCosine rotation
  have hTrace : Matrix.trace M = 2 * c + 1 := by
    dsimp [c, cosseratSO3PrincipalTraceCosine]
    ring
  rw [cosseratSO3PrincipalSkewPart_mul_self]
  simp only [Matrix.trace_smul, Matrix.trace_sub, Matrix.trace_add,
    Matrix.trace_transpose, Matrix.trace_one]
  rw [hTrace]
  norm_num [Fintype.card_fin]
  dsimp [c]
  ring

/-- The denominator in the axis-angle formula is nonzero at every
nonzero angle in the principal domain. -/
theorem cosseratSO3PrincipalAngle_sin_ne_zero
    (rotation : CosseratSO3)
    (hDomain : cosseratSO3PrincipalDomain rotation)
    (hAngle : cosseratSO3PrincipalAngle rotation ≠ 0) :
    Real.sin (cosseratSO3PrincipalAngle rotation) ≠ 0 := by
  have hpos : 0 < cosseratSO3PrincipalAngle rotation :=
    lt_of_le_of_ne (cosseratSO3PrincipalAngle_nonneg rotation)
      (Ne.symm hAngle)
  exact ne_of_gt
    (cosseratSO3PrincipalAngle_sin_pos rotation hDomain hpos)

/-- The scalar factor in the nonzero-angle axis-angle logarithm,
written as a function of the half-trace cosine. The open interval excludes
both endpoints, so the square-root denominator is nonzero. -/
noncomputable def cosseratSO3PrincipalLogScale (c : ℝ) : ℝ :=
  (Real.arccos /
    (fun y : ℝ => Real.sqrt ((fun x : ℝ => 1 - x ^ 2) y))) c

/-- Derivative of the scalar factor in the explicit principal-log formula.
This is the nonzero-angle branch: the point c = 1 is excluded and is treated
separately by the removable-limit argument. -/
theorem cosseratSO3PrincipalLogScale_hasDerivAt
    (c : ℝ) (hc : c ∈ Set.Ioo (-1) 1) :
    HasDerivAt cosseratSO3PrincipalLogScale
      ((c * Real.arccos c - Real.sqrt (1 - c ^ 2)) /
        Real.sqrt (1 - c ^ 2) ^ 3) c := by
  have hleft : 0 < 1 - c := by linarith [hc.2]
  have hright : 0 < 1 + c := by linarith [hc.1]
  have hrad : 0 < 1 - c ^ 2 := by
    nlinarith [mul_pos hleft hright]
  have hroot : Real.sqrt (1 - c ^ 2) ≠ 0 :=
    ne_of_gt (Real.sqrt_pos.2 hrad)
  have hpow := (hasDerivAt_id c).pow 2
  have hpoly := hpow.const_sub (1 : ℝ)
  have hroot' := hpoly.sqrt (ne_of_gt hrad)
  have hcne : c ≠ -1 := by linarith [hc.1]
  have hcne' : c ≠ 1 := by linarith [hc.2]
  have harccos :
      HasDerivAt Real.arccos
        (-(1 / Real.sqrt (1 - c ^ 2))) c :=
    Real.hasDerivAt_arccos hcne hcne'
  have hquotient := harccos.div hroot' hroot
  change HasDerivAt
    (Real.arccos /
      (fun y : ℝ => Real.sqrt ((fun x : ℝ => 1 - x ^ 2) y))) _ c
  convert hquotient using 1 <;> simp [id] <;> field_simp [hroot] <;> ring_nf

/-- Derivative coefficient of the scalar principal-log scale. -/
noncomputable def cosseratSO3PrincipalLogScaleDerivative (c : ℝ) : ℝ :=
  (c * Real.arccos c - Real.sqrt (1 - c ^ 2)) /
    Real.sqrt (1 - c ^ 2) ^ 3

/-- The concrete principal logarithm as an implementation of the existing
open-domain interface. The matrix-level totalization remains only an
adapter; outside this explicit branch the logarithm is not defined. -/
noncomputable def cosseratSO3ConcretePrincipalLog :
    CosseratSO3PrincipalLog where
  principalDomain := cosseratSO3PrincipalDomain
  domain_isOpen := cosseratSO3PrincipalDomain_isOpen
  value := cosseratSO3PrincipalLogValue

/-- A total extension of the principal logarithm. Its value is meaningful
as the principal logarithm only on the explicitly declared open domain. The
zero value outside the domain is solely an extension for compatibility with
the total matrix-level energy interface. -/
noncomputable def CosseratSO3PrincipalLog.totalizedValue
    (logarithm : CosseratSO3PrincipalLog)
    (rotation : CosseratSO3) : CosseratSO3Vector := by
  classical
  exact if h : logarithm.principalDomain rotation then
    logarithm.value rotation h
  else 0

/-- On the declared principal domain, totalization agrees exactly with the
proof-carrying principal logarithm. -/
theorem CosseratSO3PrincipalLog.totalizedValue_eq
    (logarithm : CosseratSO3PrincipalLog)
    (rotation : CosseratSO3)
    (hDomain : logarithm.principalDomain rotation) :
    logarithm.totalizedValue rotation = logarithm.value rotation hDomain := by
  unfold CosseratSO3PrincipalLog.totalizedValue
  rw [dif_pos hDomain]

/-- Matrix-level adapter for the principal logarithm. Non-SO(3) matrices and
SO(3) matrices outside the declared branch domain are assigned zero only to
make the legacy energy interface total. -/
noncomputable def CosseratSO3PrincipalLog.matrixExtension
    (logarithm : CosseratSO3PrincipalLog)
    (matrix : CosseratConstitutiveMatrix3) : CosseratSO3Vector := by
  classical
  exact if h : matrix ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ then
    logarithm.totalizedValue ⟨matrix, h⟩
  else 0

/-- The matrix adapter agrees with the principal logarithm on SO(3) and
inside the explicitly declared open branch domain. -/
theorem CosseratSO3PrincipalLog.matrixExtension_eq_value
    (logarithm : CosseratSO3PrincipalLog)
    (matrix : CosseratConstitutiveMatrix3)
    (hSO3 : matrix ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (hDomain : logarithm.principalDomain ⟨matrix, hSO3⟩) :
    logarithm.matrixExtension matrix =
      logarithm.value ⟨matrix, hSO3⟩ hDomain := by
  unfold CosseratSO3PrincipalLog.matrixExtension
  rw [dif_pos hSO3]
  exact logarithm.totalizedValue_eq ⟨matrix, hSO3⟩ hDomain

/-- Curvature strain is only constructed when the relative rotation lies in
the declared principal-logarithm domain. -/
def cosseratSO3CurvatureStrain
    (logarithm : CosseratSO3PrincipalLog)
    (left right restRelative : CosseratSO3)
    (hDomain : logarithm.principalDomain
      (cosseratSO3RelativeEdgeRotation left right restRelative))
    (restLength : ℝ) : CosseratSO3Vector :=
  fun i => logarithm.value
    (cosseratSO3RelativeEdgeRotation left right restRelative) hDomain i /
      restLength

/-- A natural power of a negated matrix is the corresponding
power of the matrix scalar -1 times the original matrix power. -/
theorem matrixNegPow_eq_mul
    (A : Matrix (Fin 3) (Fin 3) ℝ) (n : ℕ) :
    (-A) ^ n = (-1 : Matrix (Fin 3) (Fin 3) ℝ) ^ n * A ^ n := by
  rw [neg_pow]

/-- Powers of the scalar matrix -1 are scalar multiples of the
identity matrix, with the corresponding real sign coefficient. -/
theorem matrixNegOnePow_eq_smul (n : ℕ) :
    (-1 : Matrix (Fin 3) (Fin 3) ℝ) ^ n =
      ((-1 : ℝ) ^ n) • (1 : Matrix (Fin 3) (Fin 3) ℝ) := by
  induction n with
  | zero =>
      simp
  | succ n ih =>
      rw [pow_succ, ih, pow_succ]
      simp [Matrix.smul_one_eq_diagonal, Matrix.diagonal_one,
        smul_mul_assoc, mul_smul_comm, smul_smul]

/-- A natural power of a negated matrix is the corresponding real
scalar sign times the power of the original matrix. -/
theorem matrixNegPow_eq_smul
    (A : Matrix (Fin 3) (Fin 3) ℝ) (n : ℕ) :
    (-A) ^ n = ((-1 : ℝ) ^ n) • A ^ n := by
  rw [matrixNegPow_eq_mul, matrixNegOnePow_eq_smul]
  simp [smul_mul_assoc]

/-- The exponents on a fixed reindexed anti-diagonal reduce to
the same left and right powers, independently of the inner index. -/
theorem matrixExponentialAntiDiagonal_exponents
    (p r k : ℕ) (hr : r < p) (hk : k ≤ r) :
    (p - k).pred - (r - k) = p - 1 - r ∧
      (r - k) + k = r := by
  constructor
  · have hkp : k < p := lt_of_le_of_lt hk hr
    have hpred : (p - k).pred = p - k - 1 := by simp [Nat.pred_eq_sub_one]
    rw [hpred]
    omega
  · exact Nat.sub_add_cancel hk

/-- Evaluating the n-th Fréchet derivative-series term in a direction
exposes its finite sum of noncommutative matrix monomials. -/
theorem matrixExponentialDerivativeSeriesTerm_apply
    (A H : Matrix (Fin 3) (Fin 3) ℝ) (n : ℕ) :
    matrixExponentialDerivativeSeriesTerm A n H =
      ((Nat.factorial n : ℝ)⁻¹) •
        ∑ i ∈ Finset.range n, A ^ (n.pred - i) * H * A ^ i := by
  change ((matrixExponentialDerivativeSeriesTerm A n).toLinearMap H) = _
  rw [matrixExponentialDerivativeSeriesTerm,
    ContinuousLinearMap.toLinearMap_smul,
    ContinuousLinearMap.toLinearMap_sum]
  rw [LinearMap.smul_apply, LinearMap.sum_apply]
  simp [ContinuousLinearMap.mulLeftRight_apply, mul_assoc]

/-- Real-valued form of the finite coefficient identity used to collect
one fixed monomial on a Cauchy anti-diagonal. The index p is the total
anti-diagonal degree; r is the right-hand power of A. -/
theorem matrixExponentialAntiDiagonalCoefficient_sum
    (p r : ℕ) (hp : 0 < p) (hr : r < p) :
    (∑ j ∈ Finset.range (r + 1),
      ((-1 : ℝ) ^ j /
        ((Nat.factorial (p - j) : ℝ) *
          (Nat.factorial j : ℝ)))) =
      (-1 : ℝ) ^ r * ( (p - 1).choose r : ℝ) /
        (Nat.factorial p : ℝ) := by
  have h := matrixAdjointSeriesCoefficient_sum (p - 1) r (by omega)
  have hreal :
      (∑ j ∈ Finset.range (r + 1),
        ((-1 : ℝ) ^ j /
          ((Nat.factorial (p - 1 + 1 - j) : ℝ) *
            (Nat.factorial j : ℝ)))) =
        (-1 : ℝ) ^ r * ((p - 1).choose r : ℝ) /
          (Nat.factorial (p - 1 + 1) : ℝ) := by
    exact_mod_cast h
  simpa [Nat.sub_add_cancel (by omega : 1 ≤ p)] using hreal


/-- Expand one Cauchy-product summand into its monomials, combining
the right power contributed by the inverse exponential. -/
theorem matrixExponentialDerivativeSeriesTerm_mul_expTerm
    (A H : Matrix (Fin 3) (Fin 3) ℝ) (p n : ℕ) :
    matrixExponentialDerivativeSeriesTerm A n H *
        ((Nat.factorial (p - n) : ℝ)⁻¹) • (-A) ^ (p - n) =
      ∑ i ∈ Finset.range n,
        (((Nat.factorial n : ℝ)⁻¹) *
          ((Nat.factorial (p - n) : ℝ)⁻¹) *
          ((-1 : ℝ) ^ (p - n))) •
          (A ^ (n.pred - i) * H * A ^ (i + (p - n))) := by
  rw [matrixExponentialDerivativeSeriesTerm_apply]
  rw [Finset.smul_sum, matrixNegPow_eq_smul]
  simp only [mul_smul_comm, smul_smul]
  rw [Finset.sum_mul, Finset.smul_sum]
  simp only [smul_mul_assoc, smul_smul]
  apply Finset.sum_congr rfl
  intro i hi
  simp only [mul_assoc]
  rw [← pow_add]
  congr 1
  ring



/-- The coefficient identity in inverse-factorial form, matching the
scalar factors produced by the derivative/inverse-exponential product. -/
theorem matrixExponentialAntiDiagonalCoefficient_sum_inv
    (p r : ℕ) (hp : 0 < p) (hr : r < p) :
    (∑ j ∈ Finset.range (r + 1),
      ((Nat.factorial (p - j) : ℝ)⁻¹ *
        (Nat.factorial j : ℝ)⁻¹ *
        ((-1 : ℝ) ^ j))) =
      ((-1 : ℝ) ^ r * ((p - 1).choose r : ℝ)) *
        (Nat.factorial p : ℝ)⁻¹ := by
  have hterm (j : ℕ) :
      (Nat.factorial (p - j) : ℝ)⁻¹ *
          (Nat.factorial j : ℝ)⁻¹ *
          ((-1 : ℝ) ^ j) =
        (((-1 : ℝ) ^ j) /
            ((Nat.factorial (p - j) : ℝ) *
              (Nat.factorial j : ℝ))) := by
    have hp0 : (Nat.factorial p : ℝ) ≠ 0 := by positivity
    have hj0 : (Nat.factorial j : ℝ) ≠ 0 := by positivity
    have hq0 : (Nat.factorial (p - j) : ℝ) ≠ 0 := by positivity
    field_simp
  calc
    (∑ j ∈ Finset.range (r + 1),
        (Nat.factorial (p - j) : ℝ)⁻¹ *
          (Nat.factorial j : ℝ)⁻¹ *
          ((-1 : ℝ) ^ j)) =
      (((-1 : ℝ) ^ r * ((p - 1).choose r : ℝ)) /
        (Nat.factorial p : ℝ)) := by
        simp_rw [hterm]
        simpa [div_eq_mul_inv, mul_assoc] using
          (matrixExponentialAntiDiagonalCoefficient_sum p r hp hr)

/-- The finite Cauchy anti-diagonal is the corresponding factorial-scaled
iterated commutator. This is the finite algebraic identification needed
before summing over all anti-diagonal degrees. -/
theorem matrixExponentialDerivativeSeries_antiDiagonal_eq_adjoint
    (A H : Matrix (Fin 3) (Fin 3) ℝ) (p : ℕ) (hp : 0 < p) :
    (∑ n ∈ Finset.range (p + 1),
      matrixExponentialDerivativeSeriesTerm A n H *
        ((Nat.factorial (p - n) : ℝ)⁻¹) • (-A) ^ (p - n)) =
      matrixAdjointSeriesTerm A H (p - 1) := by
  simp_rw [matrixExponentialDerivativeSeriesTerm_mul_expTerm]
  rw [sum_range_range_reindex_right]
  rw [matrixAdjointSeriesTerm]
  have hfact : p - 1 + 1 = p := Nat.sub_add_cancel (by omega)
  rw [hfact, matrixAdjointIterate_eq_binomial_sum_right]
  simp only [hfact]
  rw [Finset.smul_sum]
  simp_rw [← Nat.cast_smul_eq_nsmul ℝ, smul_smul]
  apply Finset.sum_congr rfl
  intro r hr
  have hrp : r < p := Finset.mem_range.mp hr
  calc
    (∑ k ∈ Finset.range (r + 1),
        (((Nat.factorial (p - k) : ℝ)⁻¹) *
          ((Nat.factorial (p - (p - k)) : ℝ)⁻¹) *
          ((-1 : ℝ) ^ (p - (p - k)))) •
          (A ^ ((p - k).pred - (r - k)) * H *
            A ^ ((r - k) + (p - (p - k))))) =
      (∑ k ∈ Finset.range (r + 1),
        (((Nat.factorial (p - k) : ℝ)⁻¹) *
          ((Nat.factorial k : ℝ)⁻¹) *
          ((-1 : ℝ) ^ k)) •
          (A ^ (p - 1 - r) * H * A ^ r)) := by
        apply Finset.sum_congr rfl
        intro k hk
        have hkr : k ≤ r :=
          Nat.le_of_lt_succ (Finset.mem_range.mp hk)
        have hkp : k ≤ p := le_trans hkr (Nat.le_of_lt hrp)
        have hsub : p - (p - k) = k := by omega
        obtain ⟨hleft, hright⟩ :=
          matrixExponentialAntiDiagonal_exponents p r k hrp hkr
        rw [hsub, hleft, hright]
    _ = (∑ k ∈ Finset.range (r + 1),
          ((Nat.factorial (p - k) : ℝ)⁻¹) *
            ((Nat.factorial k : ℝ)⁻¹) *
            ((-1 : ℝ) ^ k)) •
          (A ^ (p - 1 - r) * H * A ^ r) := by
        rw [Finset.sum_smul]
    _ = (((-1 : ℝ) ^ r * ((p - 1).choose r : ℝ)) *
          (Nat.factorial p : ℝ)⁻¹) •
          (A ^ (p - 1 - r) * H * A ^ r) := by
        rw [matrixExponentialAntiDiagonalCoefficient_sum_inv p r hp hrp]
    _ = ((Nat.factorial p : ℝ)⁻¹ *
          (((p - 1).choose r : ℝ) *
            ((-1 : ℝ) ^ r))) •
          (A ^ (p - 1 - r) * H * A ^ r) := by
        apply congrArg (fun c : ℝ =>
          c • (A ^ (p - 1 - r) * H * A ^ r))
        ring


/-- Multiplying the Fréchet derivative series by exp(-A) gives the
absolutely convergent iterated-commutator series. The finite
anti-diagonal identity above is summed using the factorial majorant. -/
theorem matrixExponentialDerivativeSeries_mul_exp_neg_eq_adjointSeries
    (A H : Matrix (Fin 3) (Fin 3) ℝ) :
    (∑' n : ℕ, matrixExponentialDerivativeSeriesTerm A n H) *
        NormedSpace.exp (-A) =
      ∑' k : ℕ, matrixAdjointSeriesTerm A H k := by
  let antiDiagonal : ℕ → Matrix (Fin 3) (Fin 3) ℝ := fun p =>
    ∑ kl ∈ antidiagonal p,
      matrixExponentialDerivativeSeriesTerm A kl.1 H *
        ((Nat.factorial kl.2 : ℝ)⁻¹) • (-A) ^ kl.2
  have hzero : antiDiagonal 0 = 0 := by
    change
      (∑ kl ∈ antidiagonal 0,
        matrixExponentialDerivativeSeriesTerm A kl.1 H *
          ((Nat.factorial kl.2 : ℝ)⁻¹) • (-A) ^ kl.2) = 0
    rw [matrixExponentialDerivativeSeries_antiDiagonal_eq_range]
    simp [matrixExponentialDerivativeSeriesTerm]
    rfl
  have hsucc (p : ℕ) :
      antiDiagonal (p + 1) = matrixAdjointSeriesTerm A H p := by
    change
      (∑ kl ∈ antidiagonal (p + 1),
        matrixExponentialDerivativeSeriesTerm A kl.1 H *
          ((Nat.factorial kl.2 : ℝ)⁻¹) • (-A) ^ kl.2) =
        matrixAdjointSeriesTerm A H p
    rw [matrixExponentialDerivativeSeries_antiDiagonal_eq_range]
    exact matrixExponentialDerivativeSeries_antiDiagonal_eq_adjoint
      A H (p + 1) (by omega)
  have hsum : Summable antiDiagonal := by
    rw [← summable_nat_add_iff 1]
    simpa only [hsucc] using matrixAdjointSeriesTerm_summable A H
  calc
    (∑' n : ℕ, matrixExponentialDerivativeSeriesTerm A n H) *
        NormedSpace.exp (-A) = ∑' p : ℕ, antiDiagonal p := by
      rw [matrixExponentialDerivativeSeries_mul_exp_neg_antiDiagonal]
    _ = antiDiagonal 0 + ∑' p : ℕ, antiDiagonal (p + 1) :=
      hsum.tsum_eq_zero_add
    _ = ∑' k : ℕ, matrixAdjointSeriesTerm A H k := by
      rw [hzero]
      simp_rw [hsucc]
      simp

end


/-- The SO(3) left Jacobian is the factorial-scaled series of
iterated cross products. This is the vector-coordinate form of the
matrix derivative-times-inverse identity. -/
theorem cosseratSO3LeftJacobian_eq_crossIterateSeries
    (v w : CosseratSO3Vector) :
    cosseratSO3LeftJacobian v w =
      ∑' k : ℕ,
        ((Nat.factorial (k + 1) : ℝ)⁻¹) •
          cosseratSO3CrossIterate v w k := by
  let A : Matrix (Fin 3) (Fin 3) ℝ := cosseratSO3Hat v
  let H : Matrix (Fin 3) (Fin 3) ℝ := cosseratSO3Hat w
  have hDsum : Summable (matrixExponentialDerivativeSeriesTerm A) :=
    matrixExponentialDerivativeSeriesTerm_summable A
  have hEval :
      (∑' n : ℕ, matrixExponentialDerivativeSeriesTerm A n) H =
        ∑' n : ℕ, matrixExponentialDerivativeSeriesTerm A n H :=
    tsum_apply hDsum H
  have hAdjSum : Summable (matrixAdjointSeriesTerm A H) :=
    matrixAdjointSeriesTerm_summable A H
  have hMatrix :
      cosseratSO3Hat (cosseratSO3LeftJacobian v w) =
        ∑' k : ℕ, matrixAdjointSeriesTerm A H k := by
    rw [cosseratSO3Hat_leftJacobian_eq_world_derivative]
    change
      1 * ((∑' n : ℕ, matrixExponentialDerivativeSeriesTerm A n) H) *
        (NormedSpace.exp A)⁻¹ =
        ∑' k : ℕ, matrixAdjointSeriesTerm A H k
    rw [one_mul, hEval, ← Matrix.exp_neg A]
    exact matrixExponentialDerivativeSeries_mul_exp_neg_eq_adjointSeries A H
  calc
    cosseratSO3LeftJacobian v w =
        cosseratSO3VeeCLM (cosseratSO3Hat (cosseratSO3LeftJacobian v w)) :=
      (cosseratSO3Vee_hat (cosseratSO3LeftJacobian v w)).symm
    _ = cosseratSO3VeeCLM (∑' k : ℕ, matrixAdjointSeriesTerm A H k) := by
      rw [hMatrix]
    _ = ∑' k : ℕ, cosseratSO3VeeCLM (matrixAdjointSeriesTerm A H k) :=
      cosseratSO3VeeCLM.map_tsum hAdjSum
    _ = ∑' k : ℕ,
        ((Nat.factorial (k + 1) : ℝ)⁻¹) •
          cosseratSO3CrossIterate v w k := by
      apply tsum_congr
      intro k
      simp [matrixAdjointSeriesTerm, A, H,
        matrixAdjointIterate_hat_eq_crossIterate, cosseratSO3Vee_hat]


/-- The even coefficient series in the SO(3) left-Jacobian reduction.
The identity follows by shifting the cosine Taylor series by one term
and scaling by the inverse squared angle. -/
theorem cosseratSO3LeftJacobian_evenCoefficient_hasSum
    (θ : ℝ) (hθ : θ ≠ 0) :
    HasSum
      (fun n : ℕ =>
        (-θ ^ 2) ^ n / (Nat.factorial (2 * n + 2) : ℝ))
      ((1 - Real.cos θ) / θ ^ 2) := by
  let f : ℕ → ℝ := fun n =>
    (-1 : ℝ) ^ n * θ ^ (2 * n) / (Nat.factorial (2 * n) : ℝ)
  have hshift :
      HasSum (fun n : ℕ => f (n + 1)) (Real.cos θ - 1) := by
    simpa [f, Finset.sum_range_one] using
      (hasSum_nat_add_iff' 1).mpr (Real.hasSum_cos θ)
  have hscaled := hshift.const_smul (-((θ ^ 2)⁻¹))
  convert hscaled using 1
  · ext n
    simp only [smul_eq_mul, f]
    rw [show 2 * (n + 1) = 2 * n + 2 by omega]
    rw [pow_succ, pow_add]
    field_simp [hθ]
    simp [neg_mul, mul_pow, pow_mul, pow_two]
    <;> ring
  · simp only [smul_eq_mul, div_eq_mul_inv]
    field_simp [hθ]
    <;> ring

/-- The odd coefficient series in the SO(3) left-Jacobian reduction.
The identity follows by shifting the sine Taylor series by one term
and scaling by the inverse cubed angle. -/
theorem cosseratSO3LeftJacobian_oddCoefficient_hasSum
    (θ : ℝ) (hθ : θ ≠ 0) :
    HasSum
      (fun n : ℕ =>
        (-1 : ℝ) ^ n * θ ^ (2 * n) / (Nat.factorial (2 * n + 3) : ℝ))
      ((θ - Real.sin θ) / θ ^ 3) := by
  let f : ℕ → ℝ := fun n =>
    (-1 : ℝ) ^ n * θ ^ (2 * n + 1) / (Nat.factorial (2 * n + 1) : ℝ)
  have hshift :
      HasSum (fun n : ℕ => f (n + 1)) (Real.sin θ - θ) := by
    simpa [f, Finset.sum_range_one] using
      (hasSum_nat_add_iff' 1).mpr (Real.hasSum_sin θ)
  have hscaled := hshift.const_smul (-((θ ^ 3)⁻¹))
  convert hscaled using 1
  · ext n
    simp only [smul_eq_mul, f]
    rw [show 2 * (n + 1) + 1 = 2 * n + 3 by omega]
    rw [pow_succ, pow_add]
    field_simp [hθ]
    simp [neg_mul, mul_pow, pow_mul, pow_two, pow_three]
    <;> ring
  · simp only [smul_eq_mul, div_eq_mul_inv]
    field_simp [hθ]
    <;> ring


/-- A scalar HasSum can be transported to the one-dimensional vector
subspace generated by a fixed rotation vector. This is the linear-map
step used when converting the reduced scalar Taylor series into the
SO(3) left-Jacobian vector series. -/
theorem cosseratSO3LeftJacobian_scalarSeries_smul
    (v : CosseratSO3Vector) {f : ℕ → ℝ} {s : ℝ}
    (h : HasSum f s) :
    HasSum (fun n => f n • v) (s • v) := by
  exact h.map
    (ContinuousLinearMap.toSpanSingleton ℝ v).toLinearMap
    (ContinuousLinearMap.toSpanSingleton ℝ v).continuous


/-- The odd matrix-exponential series term reduces to the first power
of the skew hat matrix. The scalar coefficient is written in the
rotation-angle convention used by the Rodrigues formula. -/
private theorem cosseratSO3ExpSeries_oddTerm
    (v : CosseratSO3Vector) (n : ℕ) :
    NormedSpace.expSeries ℝ (Matrix (Fin 3) (Fin 3) ℝ)
        (2 * n + 1) (fun _ => cosseratSO3Hat v) =
      (((-1 : ℝ) ^ n * cosseratSO3Angle v ^ (2 * n)) /
        (Nat.factorial (2 * n + 1) : ℝ)) • cosseratSO3Hat v := by
  rw [NormedSpace.expSeries_apply_eq, cosseratSO3Hat_pow_odd]
  simp only [smul_smul]
  apply congrArg (fun c : ℝ => c • cosseratSO3Hat v)
  have hangle :
      v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 =
        cosseratSO3Angle v ^ 2 := by
    simpa [cosseratSO3SquaredAngle] using
      (cosseratSO3Angle_sq v).symm
  rw [hangle]
  have hpow :
      (-(cosseratSO3Angle v ^ 2)) ^ n =
        (-1 : ℝ) ^ n * cosseratSO3Angle v ^ (2 * n) := by
    rw [show -(cosseratSO3Angle v ^ 2) =
      (-1 : ℝ) * cosseratSO3Angle v ^ 2 by ring]
    rw [mul_pow, pow_mul]
  rw [hpow]
  simp only [div_eq_mul_inv]
  ring

/-- The positive even matrix-exponential series term reduces to the
square of the skew hat matrix. -/
private theorem cosseratSO3ExpSeries_evenTailTerm
    (v : CosseratSO3Vector) (n : ℕ) :
    NormedSpace.expSeries ℝ (Matrix (Fin 3) (Fin 3) ℝ)
        (2 * n + 2) (fun _ => cosseratSO3Hat v) =
      ((-(cosseratSO3Angle v ^ 2)) ^ n /
        (Nat.factorial (2 * n + 2) : ℝ)) •
          (cosseratSO3Hat v * cosseratSO3Hat v) := by
  rw [NormedSpace.expSeries_apply_eq, cosseratSO3Hat_pow_even]
  simp only [smul_smul]
  apply congrArg (fun c : ℝ =>
    c • (cosseratSO3Hat v * cosseratSO3Hat v))
  have hangle :
      v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 =
        cosseratSO3Angle v ^ 2 := by
    simpa [cosseratSO3SquaredAngle] using
      (cosseratSO3Angle_sq v).symm
  rw [hangle]
  simp only [div_eq_mul_inv]
  ring

noncomputable section
section RodriguesExponential

open scoped Matrix Matrix.Norms.Operator

attribute [local instance] Matrix.linftyOpNormedAlgebra
attribute [local instance] Matrix.linftyOpNormedAddCommGroup
attribute [local instance] Matrix.linftyOpNormedRing
attribute [local instance] Matrix.instCompleteSpace

local instance : SeminormedAddCommGroup
    (Matrix (Fin 3) (Fin 3) ℝ) :=
  Matrix.linftyOpSeminormedAddCommGroup
local instance : NormedSpace ℝ
    (Matrix (Fin 3) (Fin 3) ℝ) :=
  Matrix.linftyOpNormedSpace

set_option diagnostics true in

/-- The matrix exponential of a three-dimensional skew hat matrix is
given by the Rodrigues closed form. This is an exact-real theorem for
nonzero angle; the zero-angle value is handled by exp_zero. -/
theorem cosseratSO3Exponential_matrix_eq_rodrigues
    (v : CosseratSO3Vector)
    (hθ : cosseratSO3Angle v ≠ 0) :
    NormedSpace.exp (cosseratSO3Hat v) =
      1 +
        (Real.sin (cosseratSO3Angle v) / cosseratSO3Angle v) •
          cosseratSO3Hat v +
        ((1 - Real.cos (cosseratSO3Angle v)) /
          cosseratSO3Angle v ^ 2) •
          (cosseratSO3Hat v * cosseratSO3Hat v) := by
  let θ := cosseratSO3Angle v
  let K := cosseratSO3Hat v
  have hθ' : θ ≠ 0 := by simpa [θ] using hθ
  have hEvenCoeff :=
    cosseratSO3LeftJacobian_evenCoefficient_hasSum θ hθ'
  have hEvenMapped :
      HasSum
        (fun n : ℕ =>
          ((-(θ ^ 2)) ^ n / (Nat.factorial (2 * n + 2) : ℝ)) •
            (K * K))
        (((1 - Real.cos θ) / θ ^ 2) • (K * K)) :=
    hEvenCoeff.map
      (ContinuousLinearMap.toSpanSingleton ℝ (K * K)).toLinearMap
      (ContinuousLinearMap.toSpanSingleton ℝ (K * K)).continuous
  have hEvenTail :
      HasSum
        (fun n : ℕ =>
          NormedSpace.expSeries ℝ (Matrix (Fin 3) (Fin 3) ℝ)
            (2 * n + 2) (fun _ => K))
        (((1 - Real.cos θ) / θ ^ 2) • (K * K)) := by
    refine HasSum.congr_fun hEvenMapped (fun n => ?_)
    simpa [θ, K] using cosseratSO3ExpSeries_evenTailTerm v n
  have hEvenShift :
      HasSum
        (fun n : ℕ =>
          NormedSpace.expSeries ℝ (Matrix (Fin 3) (Fin 3) ℝ)
            (2 * (n + 1)) (fun _ => K))
        (((1 - Real.cos θ) / θ ^ 2) • (K * K)) := by
    exact HasSum.congr_fun hEvenTail (fun n => by
      rw [show 2 * (n + 1) = 2 * n + 2 by omega])
  have hzero :
      NormedSpace.expSeries ℝ (Matrix (Fin 3) (Fin 3) ℝ)
        (2 * 0) (fun _ => K) = 1 := by
    rw [NormedSpace.expSeries_apply_eq K 0]
    simp
  have hEven :
      HasSum
        (fun n : ℕ =>
          NormedSpace.expSeries ℝ (Matrix (Fin 3) (Fin 3) ℝ)
            (2 * n) (fun _ => K))
        (1 + ((1 - Real.cos θ) / θ ^ 2) • (K * K)) := by
    rw [← hasSum_nat_add_iff' 1]
    simpa [Finset.sum_range_one, hzero] using hEvenShift
  have hOddCoeff := (Real.hasSum_sin θ).div_const θ
  have hOddMapped :
      HasSum
        (fun n : ℕ =>
          (((-1 : ℝ) ^ n * θ ^ (2 * n + 1) /
            (Nat.factorial (2 * n + 1) : ℝ)) / θ) • K)
        ((Real.sin θ / θ) • K) :=
    hOddCoeff.map
      (ContinuousLinearMap.toSpanSingleton ℝ K).toLinearMap
      (ContinuousLinearMap.toSpanSingleton ℝ K).continuous
  have hOdd :
      HasSum
        (fun n : ℕ =>
          NormedSpace.expSeries ℝ (Matrix (Fin 3) (Fin 3) ℝ)
            (2 * n + 1) (fun _ => K))
        ((Real.sin θ / θ) • K) := by
    refine HasSum.congr_fun hOddMapped (fun n => ?_)
    rw [cosseratSO3ExpSeries_oddTerm]
    simp only [θ, K, smul_eq_mul, div_eq_mul_inv]
    apply congrArg (fun c : ℝ => c • K)
    calc
      (-1 : ℝ) ^ n * θ ^ (2 * n) *
          (Nat.factorial (2 * n + 1) : ℝ)⁻¹ =
        (-1 : ℝ) ^ n * θ ^ (2 * n) * (θ * θ⁻¹) *
          (Nat.factorial (2 * n + 1) : ℝ)⁻¹ := by
            rw [mul_inv_cancel₀ hθ']
            ring
      _ = (-1 : ℝ) ^ n * θ ^ (2 * n + 1) *
            (Nat.factorial (2 * n + 1) : ℝ)⁻¹ * θ⁻¹ := by
            rw [pow_succ]
            ring
  have hfull :
      HasSum
        (fun n : ℕ =>
          NormedSpace.expSeries ℝ (Matrix (Fin 3) (Fin 3) ℝ)
            n (fun _ => K))
        ((1 + ((1 - Real.cos θ) / θ ^ 2) • (K * K)) +
          (Real.sin θ / θ) • K) :=
    HasSum.even_add_odd
      (f := fun n =>
        NormedSpace.expSeries ℝ (Matrix (Fin 3) (Fin 3) ℝ)
          n (fun _ => K))
      hEven hOdd
  have hExp :
      NormedSpace.exp K =
        (1 + ((1 - Real.cos θ) / θ ^ 2) • (K * K)) +
          (Real.sin θ / θ) • K := by
    exact (NormedSpace.expSeries_hasSum_exp K).unique hfull
  calc
    NormedSpace.exp K =
        (1 + ((1 - Real.cos θ) / θ ^ 2) • (K * K)) +
          (Real.sin θ / θ) • K := hExp
    _ = 1 + (Real.sin θ / θ) • K +
          ((1 - Real.cos θ) / θ ^ 2) • (K * K) := by abel

/-- Matrix exponential fixed to the operator-norm algebra instance
used by the exact Rodrigues theorem. Later analytic sections use this
named map rather than re-elaborating the exponential under a different
local matrix module instance. -/
noncomputable def cosseratSO3MatrixExp
    (A : Matrix (Fin 3) (Fin 3) ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  NormedSpace.exp A

@[simp] theorem cosseratSO3MatrixExp_zero :
    cosseratSO3MatrixExp (0 : Matrix (Fin 3) (Fin 3) ℝ) = 1 := by
  simp [cosseratSO3MatrixExp]

/-- Rodrigues formula for the named matrix exponential, with the exact
same normed-algebra structure as the original series theorem. -/
theorem cosseratSO3MatrixExp_hat_eq_rodrigues
    (v : CosseratSO3Vector)
    (hθ : cosseratSO3Angle v ≠ 0) :
    cosseratSO3MatrixExp (cosseratSO3Hat v) =
      1 +
        (Real.sin (cosseratSO3Angle v) / cosseratSO3Angle v) •
          cosseratSO3Hat v +
        ((1 - Real.cos (cosseratSO3Angle v)) /
          cosseratSO3Angle v ^ 2) •
          (cosseratSO3Hat v * cosseratSO3Hat v) := by
  simpa [cosseratSO3MatrixExp] using
    cosseratSO3Exponential_matrix_eq_rodrigues v hθ

end RodriguesExponential
end

/-- The odd-indexed terms of the left-Jacobian adjoint series sum to the
first-cross-product coefficient in the nonzero-angle closed form. -/
theorem cosseratSO3LeftJacobian_crossIterate_odd_hasSum
    (v w : CosseratSO3Vector) (hθ : cosseratSO3Angle v ≠ 0) :
    HasSum
      (fun n : ℕ =>
        ((Nat.factorial (2 * n + 2) : ℝ)⁻¹) •
          cosseratSO3CrossIterate v w (2 * n + 1))
      (((1 - Real.cos (cosseratSO3Angle v)) /
        cosseratSO3Angle v ^ 2) • cosseratSO3Cross v w) := by
  have hcoeff :=
    cosseratSO3LeftJacobian_evenCoefficient_hasSum
      (cosseratSO3Angle v) hθ
  have hvector :=
    cosseratSO3LeftJacobian_scalarSeries_smul
      (cosseratSO3Cross v w) hcoeff
  have hangle :
      v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 = cosseratSO3Angle v ^ 2 := by
    simpa [cosseratSO3SquaredAngle] using
      (cosseratSO3Angle_sq v).symm
  convert hvector using 1
  ext n
  rw [cosseratSO3CrossIterate_odd, hangle]
  simp only [div_eq_mul_inv, smul_smul]
  congr 1
  ring_nf

/-- The positive even-indexed terms of the left-Jacobian adjoint series
sum to the double-cross-product coefficient in the nonzero-angle
closed form. -/
theorem cosseratSO3LeftJacobian_crossIterate_even_hasSum
    (v w : CosseratSO3Vector) (hθ : cosseratSO3Angle v ≠ 0) :
    HasSum
      (fun n : ℕ =>
        ((Nat.factorial (2 * n + 3) : ℝ)⁻¹) •
          cosseratSO3CrossIterate v w (2 * n + 2))
      (((cosseratSO3Angle v - Real.sin (cosseratSO3Angle v)) /
        cosseratSO3Angle v ^ 3) •
        cosseratSO3Cross v (cosseratSO3Cross v w)) := by
  have hcoeff :=
    cosseratSO3LeftJacobian_oddCoefficient_hasSum
      (cosseratSO3Angle v) hθ
  have hvector :=
    cosseratSO3LeftJacobian_scalarSeries_smul
      (cosseratSO3Cross v (cosseratSO3Cross v w)) hcoeff
  have hangle :
      v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 = cosseratSO3Angle v ^ 2 := by
    simpa [cosseratSO3SquaredAngle] using
      (cosseratSO3Angle_sq v).symm
  convert hvector using 1
  ext n
  have hpower :
      (-(cosseratSO3Angle v ^ 2)) ^ n =
        (-1 : ℝ) ^ n * cosseratSO3Angle v ^ (2 * n) := by
    have hneg :
        -(cosseratSO3Angle v ^ 2) =
          (-1 : ℝ) * cosseratSO3Angle v ^ 2 := by ring
    rw [hneg, mul_pow, pow_mul]
  rw [cosseratSO3CrossIterate_even, hangle, hpower]
  simp only [div_eq_mul_inv, smul_smul]
  congr 1
  ring_nf

/-- The nonzero-angle closed form of the world-left SO(3) left Jacobian.
The first-cross coefficient is obtained from the even-indexed sine/cosine
series, and the double-cross coefficient from the odd-indexed series.
The zero-angle case is stated separately by
`cosseratSO3LeftJacobian_zero`. -/
theorem cosseratSO3LeftJacobian_apply_closedForm
    (v w : CosseratSO3Vector)
    (hθ : cosseratSO3Angle v ≠ 0) :
    cosseratSO3LeftJacobian v w =
      w +
        (((1 - Real.cos (cosseratSO3Angle v)) /
            cosseratSO3Angle v ^ 2) • cosseratSO3Cross v w +
          ((cosseratSO3Angle v - Real.sin (cosseratSO3Angle v)) /
            cosseratSO3Angle v ^ 3) •
            cosseratSO3Cross v (cosseratSO3Cross v w)) := by
  let tail : ℕ → CosseratSO3Vector := fun n =>
    ((Nat.factorial (n + 2) : ℝ)⁻¹) •
      cosseratSO3CrossIterate v w (n + 1)
  have htail :
      HasSum tail
        ((((1 - Real.cos (cosseratSO3Angle v)) /
            cosseratSO3Angle v ^ 2) • cosseratSO3Cross v w) +
          (((cosseratSO3Angle v - Real.sin (cosseratSO3Angle v)) /
            cosseratSO3Angle v ^ 3) •
            cosseratSO3Cross v (cosseratSO3Cross v w))) := by
    refine HasSum.even_add_odd ?_ ?_
    · convert
        cosseratSO3LeftJacobian_crossIterate_odd_hasSum v w hθ using 1 <;>
        ext n <;> simp [tail]
    · convert
        cosseratSO3LeftJacobian_crossIterate_even_hasSum v w hθ using 1 <;>
        ext n <;> simp [tail]
  have hfull :
      HasSum
        (fun k : ℕ =>
          ((Nat.factorial (k + 1) : ℝ)⁻¹) •
            cosseratSO3CrossIterate v w k)
        (w +
          (((1 - Real.cos (cosseratSO3Angle v)) /
              cosseratSO3Angle v ^ 2) • cosseratSO3Cross v w +
            ((cosseratSO3Angle v - Real.sin (cosseratSO3Angle v)) /
              cosseratSO3Angle v ^ 3) •
              cosseratSO3Cross v (cosseratSO3Cross v w))) := by
    rw [← hasSum_nat_add_iff' 1]
    simpa [tail, cosseratSO3CrossIterate] using htail
  rw [cosseratSO3LeftJacobian_eq_crossIterateSeries]
  exact hfull.tsum_eq

/-- The cross-product operator is linear in its second argument.
This explicit lemma keeps the later inverse-Jacobian calculation independent
of coordinate expansion. -/
theorem cosseratSO3Cross_add_right
    (v x y : CosseratSO3Vector) :
    cosseratSO3Cross v (x + y) =
      cosseratSO3Cross v x + cosseratSO3Cross v y := by
  ext i
  fin_cases i <;> simp [cosseratSO3Cross] <;> ring

/-- Scalar linearity of the cross-product operator in its second argument. -/
theorem cosseratSO3Cross_smul_right
    (v : CosseratSO3Vector) (a : ℝ) (x : CosseratSO3Vector) :
    cosseratSO3Cross v (a • x) = a • cosseratSO3Cross v x := by
  ext i
  fin_cases i <;> simp [cosseratSO3Cross, Pi.smul_apply] <;> ring

/-- On the non-singular trigonometric domain, the closed-form candidate
for the inverse left Jacobian is a right inverse of the exact
world-left SO(3) Jacobian. The angle-zero case is handled separately by
`cosseratSO3LeftJacobian_zero`; the condition `sin θ ≠ 0` excludes the
principal cut locus at θ = π. -/
theorem cosseratSO3LeftJacobian_apply_inverseClosedForm
    (v w : CosseratSO3Vector)
    (hθ : cosseratSO3Angle v ≠ 0)
    (hSin : Real.sin (cosseratSO3Angle v) ≠ 0) :
    cosseratSO3LeftJacobian v
      (w + (-((1 / 2 : ℝ))) • cosseratSO3Cross v w +
        ((1 / cosseratSO3Angle v ^ 2) -
          (1 + Real.cos (cosseratSO3Angle v)) /
            (2 * cosseratSO3Angle v * Real.sin (cosseratSO3Angle v))) •
          cosseratSO3Cross v (cosseratSO3Cross v w)) = w := by
  let θ := cosseratSO3Angle v
  let a := (1 - Real.cos θ) / θ ^ 2
  let b := (θ - Real.sin θ) / θ ^ 3
  let c := 1 / θ ^ 2 - (1 + Real.cos θ) / (2 * θ * Real.sin θ)
  let Kw := cosseratSO3Cross v w
  let K2w := cosseratSO3Cross v Kw
  let x := w + (-((1 / 2 : ℝ))) • Kw + c • K2w
  have hθne : θ ≠ 0 := by simpa [θ] using hθ
  have hSinNe : Real.sin θ ≠ 0 := by simpa [θ] using hSin
  have hsquared :
      v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 = θ ^ 2 := by
    simpa [θ, cosseratSO3SquaredAngle] using
      (cosseratSO3Angle_sq v).symm
  have hK3 : cosseratSO3Cross v K2w = (-θ ^ 2) • Kw := by
    simpa [Kw, K2w, hsquared] using
      cosseratSO3Cross_triple_iterate v w
  have hKx :
      cosseratSO3Cross v x =
        (1 - c * θ ^ 2) • Kw + (-((1 / 2 : ℝ))) • K2w := by
    calc
      cosseratSO3Cross v x =
          cosseratSO3Cross v (w + (-((1 / 2 : ℝ))) • Kw + c • K2w) := rfl
      _ = cosseratSO3Cross v w +
          (-((1 / 2 : ℝ))) • cosseratSO3Cross v Kw +
          c • cosseratSO3Cross v K2w := by
        rw [cosseratSO3Cross_add_right, cosseratSO3Cross_add_right,
          cosseratSO3Cross_smul_right, cosseratSO3Cross_smul_right]
      _ = (1 - c * θ ^ 2) • Kw +
          (-((1 / 2 : ℝ))) • K2w := by
        rw [hK3]
        dsimp [Kw, K2w]
        ext i
        fin_cases i <;> simp [Pi.add_apply, Pi.smul_apply] <;> ring
  have hK2x :
      cosseratSO3Cross v (cosseratSO3Cross v x) =
        (θ ^ 2 / 2) • Kw + (1 - c * θ ^ 2) • K2w := by
    calc
      cosseratSO3Cross v (cosseratSO3Cross v x) =
          cosseratSO3Cross v
            ((1 - c * θ ^ 2) • Kw + (-((1 / 2 : ℝ))) • K2w) := by
        rw [hKx]
      _ = (1 - c * θ ^ 2) • cosseratSO3Cross v Kw +
          (-((1 / 2 : ℝ))) • cosseratSO3Cross v K2w := by
        rw [cosseratSO3Cross_add_right, cosseratSO3Cross_smul_right,
          cosseratSO3Cross_smul_right]
      _ = (θ ^ 2 / 2) • Kw + (1 - c * θ ^ 2) • K2w := by
        rw [hK3]
        dsimp [Kw, K2w]
        ext i
        fin_cases i <;> simp [Pi.add_apply, Pi.smul_apply] <;> ring
  have hcoeff1 :
      (-((1 / 2 : ℝ))) + a * (1 - c * θ ^ 2) + b * (θ ^ 2 / 2) = 0 := by
    dsimp [a, b, c]
    field_simp [hθne, hSinNe]
    linear_combination -θ * (Real.sin_sq_add_cos_sq θ)
  have hcoeff2 :
      c - a / 2 + b * (1 - c * θ ^ 2) = 0 := by
    dsimp [a, b, c]
    field_simp [hθne, hSinNe]
    ring
  have hclosed := cosseratSO3LeftJacobian_apply_closedForm v x hθ
  have hclosed' :
      cosseratSO3LeftJacobian v x =
        x + a • cosseratSO3Cross v x +
          b • cosseratSO3Cross v (cosseratSO3Cross v x) := by
    simpa only [θ, a, b, add_assoc] using hclosed
  rw [hclosed', hK2x, hKx]
  calc
    x + a • ((1 - c * θ ^ 2) • Kw + (-((1 / 2 : ℝ))) • K2w) +
        b • ((θ ^ 2 / 2) • Kw + (1 - c * θ ^ 2) • K2w) =
      w +
        ((-((1 / 2 : ℝ))) + a * (1 - c * θ ^ 2) +
          b * (θ ^ 2 / 2)) • Kw +
        (c - a / 2 + b * (1 - c * θ ^ 2)) • K2w := by
      dsimp [x]
      ext i
      simp [Pi.add_apply, Pi.smul_apply, smul_smul, add_smul, smul_add]
      ring
    _ = w := by rw [hcoeff1, hcoeff2]; simp


/-- The same closed-form candidate is also a left inverse of the exact
world-left SO(3) Jacobian on the non-singular trigonometric domain.
Together with the right-inverse theorem, this establishes the
two-sided inverse action. -/
theorem cosseratSO3LeftJacobian_apply_closedForm_leftInverse
    (v w : CosseratSO3Vector)
    (hθ : cosseratSO3Angle v ≠ 0)
    (hSin : Real.sin (cosseratSO3Angle v) ≠ 0) :
    cosseratSO3LeftJacobian v w +
      (-((1 / 2 : ℝ))) •
        cosseratSO3Cross v (cosseratSO3LeftJacobian v w) +
      ((1 / cosseratSO3Angle v ^ 2) -
        (1 + Real.cos (cosseratSO3Angle v)) /
          (2 * cosseratSO3Angle v * Real.sin (cosseratSO3Angle v))) •
        cosseratSO3Cross v (cosseratSO3Cross v (cosseratSO3LeftJacobian v w)) = w := by
  let θ := cosseratSO3Angle v
  let a := (1 - Real.cos θ) / θ ^ 2
  let b := (θ - Real.sin θ) / θ ^ 3
  let c := 1 / θ ^ 2 - (1 + Real.cos θ) / (2 * θ * Real.sin θ)
  let Kw := cosseratSO3Cross v w
  let K2w := cosseratSO3Cross v Kw
  let y := w + a • Kw + b • K2w
  have hθne : θ ≠ 0 := by simpa [θ] using hθ
  have hSinNe : Real.sin θ ≠ 0 := by simpa [θ] using hSin
  have hsquared :
      v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 = θ ^ 2 := by
    simpa [θ, cosseratSO3SquaredAngle] using
      (cosseratSO3Angle_sq v).symm
  have hK3 : cosseratSO3Cross v K2w = (-θ ^ 2) • Kw := by
    simpa [Kw, K2w, hsquared] using
      cosseratSO3Cross_triple_iterate v w
  have hKy :
      cosseratSO3Cross v y =
        (1 - b * θ ^ 2) • Kw + a • K2w := by
    calc
      cosseratSO3Cross v y =
          cosseratSO3Cross v (w + a • Kw + b • K2w) := rfl
      _ = cosseratSO3Cross v w +
          a • cosseratSO3Cross v Kw +
          b • cosseratSO3Cross v K2w := by
        rw [cosseratSO3Cross_add_right, cosseratSO3Cross_add_right,
          cosseratSO3Cross_smul_right, cosseratSO3Cross_smul_right]
      _ = (1 - b * θ ^ 2) • Kw + a • K2w := by
        rw [hK3]
        dsimp [Kw, K2w]
        ext i
        fin_cases i <;> simp [Pi.add_apply, Pi.smul_apply] <;> ring
  have hK2y :
      cosseratSO3Cross v (cosseratSO3Cross v y) =
        (-a * θ ^ 2) • Kw + (1 - b * θ ^ 2) • K2w := by
    calc
      cosseratSO3Cross v (cosseratSO3Cross v y) =
          cosseratSO3Cross v
            ((1 - b * θ ^ 2) • Kw + a • K2w) := by
        rw [hKy]
      _ = (1 - b * θ ^ 2) • cosseratSO3Cross v Kw +
          a • cosseratSO3Cross v K2w := by
        rw [cosseratSO3Cross_add_right, cosseratSO3Cross_smul_right,
          cosseratSO3Cross_smul_right]
      _ = (-a * θ ^ 2) • Kw + (1 - b * θ ^ 2) • K2w := by
        rw [hK3]
        dsimp [Kw, K2w]
        ext i
        fin_cases i <;> simp [Pi.add_apply, Pi.smul_apply] <;> ring
  have hcoeff1 :
      (-((1 / 2 : ℝ))) + a * (1 - c * θ ^ 2) + b * (θ ^ 2 / 2) = 0 := by
    dsimp [a, b, c]
    field_simp [hθne, hSinNe]
    linear_combination -θ * (Real.sin_sq_add_cos_sq θ)
  have hcoeff2 :
      c - a / 2 + b * (1 - c * θ ^ 2) = 0 := by
    dsimp [a, b, c]
    field_simp [hθne, hSinNe]
    ring
  have hclosed := cosseratSO3LeftJacobian_apply_closedForm v w hθ
  have hclosed' :
      cosseratSO3LeftJacobian v w = y := by
    simpa [y, θ, a, b, add_assoc] using hclosed
  rw [hclosed']
  calc
    y + (-((1 / 2 : ℝ))) • cosseratSO3Cross v y +
        c • cosseratSO3Cross v (cosseratSO3Cross v y) =
      w +
        ((-((1 / 2 : ℝ))) + a + b * (θ ^ 2 / 2) - c * a * θ ^ 2) • Kw +
        (b - a / 2 + c * (1 - b * θ ^ 2)) • K2w := by
      rw [hK2y, hKy]
      dsimp [y]
      ext i
      simp [Pi.add_apply, Pi.smul_apply, smul_smul, add_smul, smul_add]
      ring
    _ = w := by
      have hcoeff1' :
          (-((1 / 2 : ℝ))) + a + b * (θ ^ 2 / 2) - c * a * θ ^ 2 = 0 := by
        convert hcoeff1 using 1 <;> ring
      have hcoeff2' :
          b - a / 2 + c * (1 - b * θ ^ 2) = 0 := by
        convert hcoeff2 using 1 <;> ring
      rw [hcoeff1', hcoeff2']
      simp


/-- On the open principal-angle interval, the closed-form candidate is a
two-sided inverse of the exact world-left SO(3) left Jacobian. Positivity
of sine on (0, π) discharges the non-singularity hypothesis used by the
two algebraic inverse-action theorems. The zero-angle case is separate. -/
theorem cosseratSO3LeftJacobian_apply_closedForm_principal_twoSidedInverse
    (v w : CosseratSO3Vector)
    (hθlo : 0 < cosseratSO3Angle v)
    (hθhi : cosseratSO3Angle v < Real.pi) :
    cosseratSO3LeftJacobian v
        (w + (-((1 / 2 : ℝ))) • cosseratSO3Cross v w +
          ((1 / cosseratSO3Angle v ^ 2) -
            (1 + Real.cos (cosseratSO3Angle v)) /
              (2 * cosseratSO3Angle v * Real.sin (cosseratSO3Angle v))) •
            cosseratSO3Cross v (cosseratSO3Cross v w)) = w ∧
      cosseratSO3LeftJacobian v w +
        (-((1 / 2 : ℝ))) •
          cosseratSO3Cross v (cosseratSO3LeftJacobian v w) +
        ((1 / cosseratSO3Angle v ^ 2) -
          (1 + Real.cos (cosseratSO3Angle v)) /
            (2 * cosseratSO3Angle v * Real.sin (cosseratSO3Angle v))) •
          cosseratSO3Cross v
            (cosseratSO3Cross v (cosseratSO3LeftJacobian v w)) = w := by
  have hθ : cosseratSO3Angle v ≠ 0 := ne_of_gt hθlo
  have hSinPos :
      0 < Real.sin (cosseratSO3Angle v) :=
    Real.sin_pos_of_pos_of_lt_pi hθlo hθhi
  have hSin : Real.sin (cosseratSO3Angle v) ≠ 0 :=
    ne_of_gt hSinPos
  exact
    ⟨cosseratSO3LeftJacobian_apply_inverseClosedForm v w hθ hSin,
      cosseratSO3LeftJacobian_apply_closedForm_leftInverse v w hθ hSin⟩


/-- Piecewise value of the quadratic coefficient in the inverse
left-Jacobian formula. At zero it is assigned the analytic removable-limit
value 1/12; away from zero the trigonometric expression is used. Continuity
at zero is established by
`cosseratSO3LeftJacobianInverseCoefficient_continuousAt_zero` below. -/
noncomputable def cosseratSO3LeftJacobianInverseCoefficient (θ : ℝ) : ℝ :=
  Function.update
    (fun x : ℝ => 1 / x ^ 2 - (1 + Real.cos x) / (2 * x * Real.sin x))
    0 (1 / 12 : ℝ) θ

private noncomputable def cosseratSO3InverseJacobianTaylorNumerator (x : ℝ) : ℝ :=
  Real.sin x - x * Real.cos x

/-- The cubic Taylor coefficient of sin x - x cos x is 1/3.
This supplies the removable limit of the inverse-Jacobian coefficient. -/
private theorem cosseratSO3InverseJacobianTaylorNumerator_ratio :
    Filter.Tendsto
      (fun x : ℝ =>
        cosseratSO3InverseJacobianTaylorNumerator x / x ^ 3)
      (nhdsWithin (0 : ℝ) {x : ℝ | x ≠ 0}) (𝓝 (1 / 3 : ℝ)) := by
  let f : ℝ → ℝ := cosseratSO3InverseJacobianTaylorNumerator
  have hD1 : deriv f = fun x => x * Real.sin x := by
    funext x
    change deriv (fun x : ℝ => Real.sin x - x * Real.cos x) x = _
    simp [deriv_sub, deriv_mul]
  have hD2 :
      deriv (fun x : ℝ => x * Real.sin x) =
        fun x => Real.sin x + x * Real.cos x := by
    funext x
    simp [deriv_mul]
  have hD3 :
      deriv (fun x : ℝ => Real.sin x + x * Real.cos x) =
        fun x => 2 * Real.cos x - x * Real.sin x := by
    funext x
    simp [deriv_add, deriv_mul]
    ring
  have hIter1 :
      iteratedDeriv 1 f = fun x => x * Real.sin x := by
    simp [iteratedDeriv_one, hD1]
  have hIter2 :
      iteratedDeriv 2 f =
        fun x => Real.sin x + x * Real.cos x := by
    rw [show 2 = 1 + 1 by norm_num, iteratedDeriv_succ, hIter1, hD2]
  have hIter3 :
      iteratedDeriv 3 f =
        fun x => 2 * Real.cos x - x * Real.sin x := by
    rw [show 3 = 2 + 1 by norm_num, iteratedDeriv_succ, hIter2, hD3]
  have hF0 : f 0 = 0 := by
    simp [f, cosseratSO3InverseJacobianTaylorNumerator]
  have hD0 : deriv f 0 = 0 := by
    rw [hD1]
    simp
  have hIter2At0 : iteratedDeriv 2 f 0 = 0 := by
    rw [hIter2]
    simp
  have hIter3At0 : iteratedDeriv 3 f 0 = 2 := by
    rw [hIter3]
    simp
  have hSmooth : ContDiff ℝ 3 f := by
    change ContDiff ℝ 3
      (fun x : ℝ => Real.sin x - x * Real.cos x)
    fun_prop
  have hTaylor :=
    Real.taylor_tendsto (convex_univ : Convex ℝ (Set.univ : Set ℝ))
      (mem_univ (0 : ℝ)) hSmooth.contDiffOn
  have hRemainderTaylor :
      Filter.Tendsto
        (fun x : ℝ =>
          (f x - (2⁻¹ * (2 + 1)⁻¹ * x ^ 3 * 2)) / x ^ 3)
        (nhds (0 : ℝ)) (nhds 0) := by
    simpa [hF0, hD0, hIter2At0, hIter3At0] using hTaylor
  have hTaylorPolynomial :
      (fun x : ℝ => (f x - x ^ 3 / 3) / x ^ 3) =
        (fun x : ℝ =>
          (f x - (2⁻¹ * (2 + 1)⁻¹ * x ^ 3 * 2)) / x ^ 3) := by
    funext x
    congr 1
    ring
  have hRemainderFull :
      Filter.Tendsto
        (fun x : ℝ => (f x - x ^ 3 / 3) / x ^ 3)
        (nhds (0 : ℝ)) (nhds 0) := by
    rw [hTaylorPolynomial]
    exact hRemainderTaylor
  have hRemainder :
      Filter.Tendsto
        (fun x : ℝ => (f x - x ^ 3 / 3) / x ^ 3)
        (nhdsWithin (0 : ℝ) {x : ℝ | x ≠ 0}) (nhds 0) :=
    tendsto_nhdsWithin_of_tendsto_nhds hRemainderFull
  have hAdded :
      Filter.Tendsto
        (fun x : ℝ => (f x - x ^ 3 / 3) / x ^ 3 + 1 / 3)
        (nhdsWithin (0 : ℝ) {x : ℝ | x ≠ 0}) (nhds (1 / 3 : ℝ)) := by
    simpa using hRemainder.add_const (1 / 3 : ℝ)
  have hEq :
      (fun x : ℝ => f x / x ^ 3) =ᶠ[nhdsWithin (0 : ℝ) {x : ℝ | x ≠ 0}]
        (fun x => (f x - x ^ 3 / 3) / x ^ 3 + 1 / 3) := by
    filter_upwards
      [eventually_nhdsWithin_of_forall
        (s := {x : ℝ | x ≠ 0}) (a := (0 : ℝ))
        (p := fun x => x ≠ 0) (fun _ hx => hx)] with x hx
    field_simp [hx]
    ring
  exact hAdded.congr' hEq.symm

/-- The inverse-left-Jacobian scalar coefficient has the analytic
removable value 1/12 at zero. The proof uses the half-angle reduction
and the cubic Taylor limit above, rather than a numerical approximation. -/
theorem cosseratSO3LeftJacobianInverseCoefficient_continuousAt_zero :
    ContinuousAt cosseratSO3LeftJacobianInverseCoefficient 0 := by
  have hhalf :
      Filter.Tendsto (fun θ : ℝ => θ / 2)
        (nhdsWithin (0 : ℝ) {x : ℝ | x ≠ 0}) (nhdsWithin (0 : ℝ) {x : ℝ | x ≠ 0}) := by
    rw [tendsto_nhdsWithin_iff]
    have hid : Filter.Tendsto (fun θ : ℝ => θ)
        (nhds (0 : ℝ)) (nhds (0 : ℝ)) := Filter.tendsto_id
    have hidWithin :
        Filter.Tendsto (fun θ : ℝ => θ)
          (nhdsWithin (0 : ℝ) {x : ℝ | x ≠ 0}) (nhds (0 : ℝ)) :=
      tendsto_nhdsWithin_of_tendsto_nhds hid
    constructor
    · simpa using hidWithin.div_const 2
    · exact eventually_nhdsWithin_of_forall
        (s := {x : ℝ | x ≠ 0}) (a := (0 : ℝ))
        (p := fun θ => θ / 2 ≠ 0)
        (fun θ hθ => div_ne_zero hθ (by norm_num))
  have hNumerator :
      Filter.Tendsto
        (fun θ : ℝ =>
          cosseratSO3InverseJacobianTaylorNumerator (θ / 2) / (θ / 2) ^ 3)
        (nhdsWithin (0 : ℝ) {x : ℝ | x ≠ 0}) (𝓝 (1 / 3 : ℝ)) := by
    have hcomp :=
      cosseratSO3InverseJacobianTaylorNumerator_ratio.comp hhalf
    have hFunctions :
        ((fun x : ℝ =>
            cosseratSO3InverseJacobianTaylorNumerator x / x ^ 3) ∘
          (fun θ : ℝ => θ / 2)) =ᶠ[nhdsWithin (0 : ℝ) {x : ℝ | x ≠ 0}]
          (fun θ : ℝ =>
            cosseratSO3InverseJacobianTaylorNumerator (θ / 2) /
              (θ / 2) ^ 3) := by
      filter_upwards [] with θ
      rfl
    exact Filter.Tendsto.congr' hFunctions hcomp
  have hSine :=
    Real.tendsto_sin_div_nhdsNE_zero.comp hhalf
  have hDenominator :
      Filter.Tendsto
        (fun θ : ℝ => 4 * (Real.sin (θ / 2) / (θ / 2)))
        (nhdsWithin (0 : ℝ) {x : ℝ | x ≠ 0}) (𝓝 4) := by
    simpa using hSine.const_mul 4
  have hLimit :
      Filter.Tendsto
        (fun θ : ℝ =>
          (cosseratSO3InverseJacobianTaylorNumerator (θ / 2) / (θ / 2) ^ 3) /
            (4 * (Real.sin (θ / 2) / (θ / 2))))
        (nhdsWithin (0 : ℝ) {x : ℝ | x ≠ 0}) (𝓝 (1 / 12 : ℝ)) := by
    have htemp :
        Filter.Tendsto
          (fun θ : ℝ =>
            (cosseratSO3InverseJacobianTaylorNumerator (θ / 2) / (θ / 2) ^ 3) /
              (4 * (Real.sin (θ / 2) / (θ / 2))))
          (nhdsWithin (0 : ℝ) {x : ℝ | x ≠ 0}) (𝓝 ((1 / 3 : ℝ) / 4)) :=
      hNumerator.div hDenominator (by norm_num)
    have hRatio : (1 / 3 : ℝ) / 4 = 1 / 12 := by norm_num
    simpa only [hRatio] using htemp
  have hSinePositive :
      ∀ᶠ θ in nhdsWithin (0 : ℝ) {x : ℝ | x ≠ 0}, 0 < Real.sin (θ / 2) / (θ / 2) :=
    hSine.eventually (Ioi_mem_nhds (by norm_num))
  have hCoefficientEq :
      (fun θ : ℝ =>
        1 / θ ^ 2 - (1 + Real.cos θ) / (2 * θ * Real.sin θ)) =ᶠ[nhdsWithin (0 : ℝ) {x : ℝ | x ≠ 0}]
        (fun θ =>
          (cosseratSO3InverseJacobianTaylorNumerator (θ / 2) / (θ / 2) ^ 3) /
            (4 * (Real.sin (θ / 2) / (θ / 2)))) := by
    filter_upwards
      [eventually_nhdsWithin_of_forall
        (s := {x : ℝ | x ≠ 0}) (a := (0 : ℝ))
        (p := fun θ => θ ≠ 0) (fun _ hθ => hθ),
       hSinePositive,
       (Real.tendsto_sin_div_nhdsNE_zero).eventually
         (Ioi_mem_nhds (show (0 : ℝ) < 1 by norm_num)),
       (tendsto_nhdsWithin_iff.mp hhalf).2] with θ hθ hpos hThetaPos hx
    have hsine : Real.sin (θ / 2) ≠ 0 := by
      intro hs
      simp [hs] at hpos
    have hsinDouble :
        Real.sin θ = 2 * Real.sin (θ / 2) * Real.cos (θ / 2) := by
      calc
        Real.sin θ = Real.sin (2 * (θ / 2)) := by congr 1; ring
        _ = 2 * Real.sin (θ / 2) * Real.cos (θ / 2) := by
          rw [Real.sin_two_mul]
    have hcosDouble :
        Real.cos θ = 2 * Real.cos (θ / 2) ^ 2 - 1 := by
      calc
        Real.cos θ = Real.cos (2 * (θ / 2)) := by congr 1; ring
        _ = 2 * Real.cos (θ / 2) ^ 2 - 1 := by
          rw [Real.cos_two_mul]
    have hcosHalfNe : Real.cos (θ / 2) ≠ 0 := by
      intro hc
      have hsinZero : Real.sin θ = 0 := by rw [hsinDouble, hc]; ring
      have hsinZeroQuot : Real.sin θ / θ = 0 := by
        simp [hsinZero, hθ]
      rw [hsinZeroQuot] at hThetaPos
      norm_num at hThetaPos
    rw [hsinDouble, hcosDouble]
    field_simp [hθ, hx, hsine, hcosHalfNe]
    simp [cosseratSO3InverseJacobianTaylorNumerator]
    ring_nf
  change ContinuousAt
    (Function.update
      (fun x : ℝ => 1 / x ^ 2 - (1 + Real.cos x) / (2 * x * Real.sin x))
      0 (1 / 12 : ℝ)) 0
  rw [continuousAt_update_same]
  exact hLimit.congr' hCoefficientEq.symm

/-- The inverse-Jacobian candidate using the piecewise coefficient, whose
zero-angle value is assigned to the analytic removable limit 1/12. -/
noncomputable def cosseratSO3LeftJacobianInverseCandidate
    (v w : CosseratSO3Vector) : CosseratSO3Vector :=
  w + (-((1 / 2 : ℝ))) • cosseratSO3Cross v w +
    cosseratSO3LeftJacobianInverseCoefficient (cosseratSO3Angle v) •
      cosseratSO3Cross v (cosseratSO3Cross v w)

/-- On the zero-angle point, the extended inverse candidate is the identity
and is a two-sided inverse action of the exact left Jacobian. -/
theorem cosseratSO3LeftJacobianInverseCandidate_zero
    (w : CosseratSO3Vector) :
    cosseratSO3LeftJacobian (0 : CosseratSO3Vector)
        (cosseratSO3LeftJacobianInverseCandidate 0 w) = w ∧
      cosseratSO3LeftJacobianInverseCandidate 0
        (cosseratSO3LeftJacobian 0 w) = w := by
  rw [cosseratSO3LeftJacobian_zero]
  simp [cosseratSO3LeftJacobianInverseCandidate,
    cosseratSO3LeftJacobianInverseCoefficient, cosseratSO3Cross]
  ext i
  fin_cases i <;> simp [Matrix.vecHead, Matrix.vecTail]

/-- The extended inverse candidate is a two-sided inverse on the complete
open principal-angle ball 0 ≤ theta < pi, including the zero-angle point.
The nonzero case uses the already-proved trigonometric inverse theorem. -/
theorem cosseratSO3LeftJacobianInverseCandidate_principal_twoSidedInverse
    (v w : CosseratSO3Vector)
    (hθhi : cosseratSO3Angle v < Real.pi) :
    cosseratSO3LeftJacobian v
        (cosseratSO3LeftJacobianInverseCandidate v w) = w ∧
      cosseratSO3LeftJacobianInverseCandidate v
        (cosseratSO3LeftJacobian v w) = w := by
  by_cases hzero : cosseratSO3Angle v = 0
  · have hv : v = 0 :=
      (cosseratSO3Angle_eq_zero_iff v).mp hzero
    subst v
    exact cosseratSO3LeftJacobianInverseCandidate_zero w
  · have hθlo : 0 < cosseratSO3Angle v :=
      lt_of_le_of_ne (cosseratSO3Angle_nonneg v) (Ne.symm hzero)
    have hprincipal :=
      cosseratSO3LeftJacobian_apply_closedForm_principal_twoSidedInverse
        v w hθlo hθhi
    simpa [cosseratSO3LeftJacobianInverseCandidate,
      cosseratSO3LeftJacobianInverseCoefficient, hzero] using hprincipal




noncomputable section PrincipalLogDifferential

open Filter
open scoped Matrix Matrix.Norms.Operator Topology

attribute [local instance] Matrix.linftyOpNormedAlgebra
attribute [local instance] Matrix.linftyOpNormedAddCommGroup
attribute [local instance] Matrix.linftyOpNormedRing
attribute [local instance] Matrix.instCompleteSpace

local instance : SeminormedAddCommGroup
    (Matrix (Fin 3) (Fin 3) ℝ) :=
  Matrix.linftyOpSeminormedAddCommGroup
local instance : NormedSpace ℝ
    (Matrix (Fin 3) (Fin 3) ℝ) :=
  Matrix.linftyOpNormedSpace
local instance : AddCommGroup (Matrix (Fin 3) (Fin 3) ℝ) :=
  Matrix.linftyOpSeminormedAddCommGroup.toAddCommGroup
local instance : AddCommMonoid (Matrix (Fin 3) (Fin 3) ℝ) :=
  Matrix.linftyOpSeminormedAddCommGroup.toAddCommGroup.toAddCommMonoid
local instance : Module ℝ (Matrix (Fin 3) (Fin 3) ℝ) :=
  Matrix.linftyOpNormedSpace.toModule
local instance : TopologicalSpace (Matrix (Fin 3) (Fin 3) ℝ) :=
  PseudoMetricSpace.toUniformSpace.toTopologicalSpace
local instance : AddCommGroup CosseratSO3Vector :=
  Pi.normedAddCommGroup.toAddCommGroup
local instance : AddCommMonoid CosseratSO3Vector :=
  Pi.normedAddCommGroup.toAddCommGroup.toAddCommMonoid
local instance : Module ℝ CosseratSO3Vector :=
  Pi.normedSpace.toModule
local instance : TopologicalSpace CosseratSO3Vector :=
  PseudoMetricSpace.toUniformSpace.toTopologicalSpace

local instance : NormedAddCommGroup
    (Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ) :=
  ContinuousLinearMap.toNormedAddCommGroup
local instance : NormedSpace ℝ
    (Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ) :=
  ContinuousLinearMap.toNormedSpace

/-- Continuous-linear representation of the matrix trace in the same
operator-norm topology used by the exponential differential. -/
def cosseratSO3TraceCLM :
    Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] ℝ where
  toLinearMap := Matrix.traceLinearMap (Fin 3) ℝ ℝ
  cont := by
    change Continuous (fun M : Matrix (Fin 3) (Fin 3) ℝ => Matrix.trace M)
    fun_prop [Matrix.trace]

/-- Linear half-trace cosine on the ambient matrix space. -/
def cosseratSO3PrincipalTraceCosineMatrixCLM :
    Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] ℝ :=
  (1 / 2 : ℝ) • cosseratSO3TraceCLM

/-- Affine half-trace cosine on the ambient matrix space. It agrees with
the SO(3) half-trace cosine on proper rotations. -/
def cosseratSO3PrincipalTraceCosineMatrix
    (M : Matrix (Fin 3) (Fin 3) ℝ) : ℝ :=
  cosseratSO3PrincipalTraceCosineMatrixCLM M - (1 / 2 : ℝ)

/-- The ambient half-trace cosine has the scaled trace map as its exact
Fréchet derivative. -/
theorem cosseratSO3PrincipalTraceCosineMatrix_hasFDerivAt
    (M : Matrix (Fin 3) (Fin 3) ℝ) :
    HasFDerivAt cosseratSO3PrincipalTraceCosineMatrix
      cosseratSO3PrincipalTraceCosineMatrixCLM M := by
  have hlinear :
      HasFDerivAt cosseratSO3PrincipalTraceCosineMatrixCLM
        cosseratSO3PrincipalTraceCosineMatrixCLM M :=
    cosseratSO3PrincipalTraceCosineMatrixCLM.hasFDerivAt
  have hconst :
      HasFDerivAt
        (fun _ : Matrix (Fin 3) (Fin 3) ℝ => (1 / 2 : ℝ))
        (0 : Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] ℝ) M :=
    hasFDerivAt_const (1 / 2 : ℝ) M
  have hshift := hlinear.sub hconst
  have hderiv :
      cosseratSO3PrincipalTraceCosineMatrixCLM - 0 =
        cosseratSO3PrincipalTraceCosineMatrixCLM := by
    ext X
    simp
  have hshift' := hshift.congr_fderiv hderiv
  change HasFDerivAt
    (fun X : Matrix (Fin 3) (Fin 3) ℝ =>
      cosseratSO3PrincipalTraceCosineMatrixCLM X - (1 / 2 : ℝ))
    cosseratSO3PrincipalTraceCosineMatrixCLM M
  exact hshift'

/-- The vee coordinate extraction, constructed with the same normed
vector-space structure as the exponential chart domain. -/
def cosseratSO3PrincipalVeeCLM :
    Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] CosseratSO3Vector where
  toLinearMap :=
    { toFun := fun A => ![A 2 1, A 0 2, A 1 0]
      map_add' := by
        intro A B
        ext i
        fin_cases i <;> simp
      map_smul' := by
        intro c A
        ext i
        fin_cases i <;> simp }
  cont := by
    apply continuous_pi
    intro i
    fin_cases i <;> simp <;> fun_prop

/-- Transpose as a continuous linear map in the unified matrix structure. -/
def cosseratSO3PrincipalTransposeCLM :
    Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] Matrix (Fin 3) (Fin 3) ℝ where
  toLinearMap :=
    { toFun := Matrix.transpose
      map_add' := Matrix.transpose_add
      map_smul' := Matrix.transpose_smul }
  cont := by
    apply continuous_pi
    intro i
    apply continuous_pi
    intro j
    fin_cases i <;> fin_cases j <;> fun_prop

/-- The principal-branch vee map has the same pointwise coordinates as
the earlier algebraic vee map. -/
theorem cosseratSO3PrincipalVeeCLM_eq_veeCLM
    (A : Matrix (Fin 3) (Fin 3) ℝ) :
    cosseratSO3PrincipalVeeCLM A = cosseratSO3VeeCLM A := by
  ext i
  fin_cases i <;> rfl

/-- The principal-branch vee map is inverse to hat on rotation vectors. -/
theorem cosseratSO3PrincipalVeeCLM_hat
    (v : CosseratSO3Vector) :
    cosseratSO3PrincipalVeeCLM (cosseratSO3Hat v) = v := by
  ext i
  fin_cases i <;> simp [cosseratSO3PrincipalVeeCLM, cosseratSO3Hat]

/-- Continuous-linear extraction of the vee coordinates of the
normalized skew part, built in the operator-norm matrix topology. -/
def cosseratSO3PrincipalSkewCoordinatesCLM :
    Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] CosseratSO3Vector :=
  cosseratSO3PrincipalVeeCLM.comp
    ((1 / 2 : ℝ) •
      (ContinuousLinearMap.id ℝ (Matrix (Fin 3) (Fin 3) ℝ) -
        cosseratSO3PrincipalTransposeCLM))

/-- Ambient analytic extension of the nonzero-angle principal logarithm.
Its restriction to the declared SO(3) branch agrees with the
proof-carrying principal logarithm. -/
noncomputable def cosseratSO3PrincipalLogMatrixExtension
    (M : Matrix (Fin 3) (Fin 3) ℝ) : CosseratSO3Vector :=
  cosseratSO3PrincipalLogScale
      (cosseratSO3PrincipalTraceCosineMatrix M) •
    cosseratSO3PrincipalSkewCoordinatesCLM M

/-- Exact continuous-linear map appearing as the ambient Fréchet
derivative of the nonzero-angle principal-log extension. -/
noncomputable def cosseratSO3PrincipalLogMatrixExtensionFDeriv
    (M : Matrix (Fin 3) (Fin 3) ℝ) :
    Matrix (Fin 3) (Fin 3) ℝ →L[ℝ] CosseratSO3Vector :=
  cosseratSO3PrincipalLogScale
      (cosseratSO3PrincipalTraceCosineMatrix M) •
      cosseratSO3PrincipalSkewCoordinatesCLM +
    ((ContinuousLinearMap.toSpanSingleton ℝ
        (cosseratSO3PrincipalLogScaleDerivative
          (cosseratSO3PrincipalTraceCosineMatrix M))).comp
      cosseratSO3PrincipalTraceCosineMatrixCLM).smulRight
        (cosseratSO3PrincipalSkewCoordinatesCLM M)

/-- The ambient principal-log extension is Fréchet differentiable when
its half-trace cosine lies in (-1,1). -/
theorem cosseratSO3PrincipalLogMatrixExtension_hasFDerivAt
    (M : Matrix (Fin 3) (Fin 3) ℝ)
    (hc : cosseratSO3PrincipalTraceCosineMatrix M ∈ Set.Ioo (-1) 1) :
    HasFDerivAt cosseratSO3PrincipalLogMatrixExtension
      (cosseratSO3PrincipalLogMatrixExtensionFDeriv M) M := by
  let c := cosseratSO3PrincipalTraceCosineMatrix M
  have hscale : HasDerivAt cosseratSO3PrincipalLogScale
      (cosseratSO3PrincipalLogScaleDerivative c) c := by
    simpa [c, cosseratSO3PrincipalLogScaleDerivative] using
      cosseratSO3PrincipalLogScale_hasDerivAt c hc
  have hcF :
      HasFDerivAt cosseratSO3PrincipalTraceCosineMatrix
        cosseratSO3PrincipalTraceCosineMatrixCLM M :=
    cosseratSO3PrincipalTraceCosineMatrix_hasFDerivAt M
  have hscaleF :
      HasFDerivAt
        (fun X : Matrix (Fin 3) (Fin 3) ℝ =>
          cosseratSO3PrincipalLogScale
            (cosseratSO3PrincipalTraceCosineMatrix X))
        ((ContinuousLinearMap.toSpanSingleton ℝ
            (cosseratSO3PrincipalLogScaleDerivative c)).comp
          cosseratSO3PrincipalTraceCosineMatrixCLM) M :=
    hscale.hasFDerivAt.comp M hcF
  have hskew :
      HasFDerivAt
        (fun X : Matrix (Fin 3) (Fin 3) ℝ =>
          cosseratSO3PrincipalSkewCoordinatesCLM X)
        cosseratSO3PrincipalSkewCoordinatesCLM M :=
    cosseratSO3PrincipalSkewCoordinatesCLM.hasFDerivAt
  have h := hscaleF.smul hskew
  change HasFDerivAt
    (fun X : Matrix (Fin 3) (Fin 3) ℝ =>
      cosseratSO3PrincipalLogScale
        (cosseratSO3PrincipalTraceCosineMatrix X) •
        cosseratSO3PrincipalSkewCoordinatesCLM X)
    (cosseratSO3PrincipalLogScale c •
        cosseratSO3PrincipalSkewCoordinatesCLM +
      ((ContinuousLinearMap.toSpanSingleton ℝ
          (cosseratSO3PrincipalLogScaleDerivative c)).comp
        cosseratSO3PrincipalTraceCosineMatrixCLM).smulRight
          (cosseratSO3PrincipalSkewCoordinatesCLM M)) M
  exact h

/-- Trace of the SO(3) hat matrix. -/
theorem cosseratSO3Hat_trace (v : CosseratSO3Vector) :
    Matrix.trace (cosseratSO3Hat v) = 0 := by
  change (∑ i : Fin 3, cosseratSO3Hat v i i) = 0
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ]
  simp [cosseratSO3Hat]

/-- The three diagonal entries of the squared SO(3) hat matrix. -/
theorem cosseratSO3Hat_mul_self_diag (v : CosseratSO3Vector) :
    (cosseratSO3Hat v * cosseratSO3Hat v) 0 0 =
        -(v 1 ^ 2 + v 2 ^ 2) ∧
    (cosseratSO3Hat v * cosseratSO3Hat v)
        (Fin.succ 0) (Fin.succ 0) =
        -(v 0 ^ 2 + v 2 ^ 2) ∧
    (cosseratSO3Hat v * cosseratSO3Hat v)
        (Fin.succ (Fin.succ 0)) (Fin.succ (Fin.succ 0)) =
        -(v 0 ^ 2 + v 1 ^ 2) := by
  have h00 :
      (cosseratSO3Hat v * cosseratSO3Hat v) 0 0 =
        -(v 1 ^ 2 + v 2 ^ 2) := by
    rw [Matrix.mul_apply]
    change (∑ k : Fin 3,
      cosseratSO3Hat v 0 k * cosseratSO3Hat v k 0) = _
    rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ]
    simp [cosseratSO3Hat] <;> ring
  have h11 :
      (cosseratSO3Hat v * cosseratSO3Hat v)
          (Fin.succ 0) (Fin.succ 0) =
        -(v 0 ^ 2 + v 2 ^ 2) := by
    rw [Matrix.mul_apply]
    change (∑ k : Fin 3,
      cosseratSO3Hat v (Fin.succ 0) k *
        cosseratSO3Hat v k (Fin.succ 0)) = _
    rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ]
    simp [cosseratSO3Hat] <;> ring
  have h22 :
      (cosseratSO3Hat v * cosseratSO3Hat v)
          (Fin.succ (Fin.succ 0)) (Fin.succ (Fin.succ 0)) =
        -(v 0 ^ 2 + v 1 ^ 2) := by
    rw [Matrix.mul_apply]
    change (∑ k : Fin 3,
      cosseratSO3Hat v (Fin.succ (Fin.succ 0)) k *
        cosseratSO3Hat v k (Fin.succ (Fin.succ 0))) = _
    rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ]
    simp [cosseratSO3Hat] <;> ring
  exact ⟨h00, h11, h22⟩

/-- Trace of the square of a hat matrix. Its value is twice the
negative squared rotation angle, with the angle normalization fixed
independently of the ambient function-space norm. -/
theorem cosseratSO3Hat_mul_self_trace (v : CosseratSO3Vector) :
    Matrix.trace (cosseratSO3Hat v * cosseratSO3Hat v) =
      -2 * cosseratSO3Angle v ^ 2 := by
  rcases cosseratSO3Hat_mul_self_diag v with ⟨h00, h11, h22⟩
  change (∑ i : Fin 3,
    (cosseratSO3Hat v * cosseratSO3Hat v) i i) = _
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ]
  rw [h00, h11, h22, cosseratSO3Angle_sq]
  simp [cosseratSO3SquaredAngle]
  ring

/-- The rotation-vector angle of the concrete principal logarithm
equals the principal angle of the input rotation. The zero-angle branch is
handled separately, so no division by sin(theta) is used at the identity. -/
theorem cosseratSO3PrincipalLogValue_angle_eq
    (rotation : CosseratSO3)
    (hDomain : cosseratSO3PrincipalDomain rotation) :
    cosseratSO3Angle (cosseratSO3PrincipalLogValue rotation hDomain) =
      cosseratSO3PrincipalAngle rotation := by
  let θ := cosseratSO3PrincipalAngle rotation
  let v := cosseratSO3PrincipalLogValue rotation hDomain
  let S := cosseratSO3PrincipalSkewPart rotation
  change cosseratSO3Angle v = θ
  by_cases hθzero : θ = 0
  · have hV : v = 0 := by
      exact cosseratSO3PrincipalLogValue_eq_zero_of_angle_eq_zero
        rotation hDomain (by simpa [θ] using hθzero)
    rw [hV, hθzero]
    simp [cosseratSO3Angle, cosseratSO3SquaredAngle]
  · have hθpos : 0 < θ := by
      exact lt_of_le_of_ne
        (by simpa [θ] using cosseratSO3PrincipalAngle_nonneg rotation)
        (Ne.symm hθzero)
    have hθpi : θ < Real.pi := by
      simpa [θ] using cosseratSO3PrincipalAngle_lt_pi rotation hDomain
    have hSinPos : 0 < Real.sin θ :=
      Real.sin_pos_of_pos_of_lt_pi hθpos hθpi
    have hSinNe : Real.sin θ ≠ 0 := ne_of_gt hSinPos
    have hCos :
        Real.cos θ = cosseratSO3PrincipalTraceCosine rotation := by
      simpa [θ] using
        cosseratSO3PrincipalAngle_cos rotation hDomain
    have hTraceS :
        Matrix.trace (S * S) = -2 * Real.sin θ ^ 2 := by
      calc
        Matrix.trace (S * S) =
            -2 * (1 - cosseratSO3PrincipalTraceCosine rotation ^ 2) := by
          simpa [S] using
            cosseratSO3PrincipalSkewPart_trace_mul_self rotation
        _ = -2 * Real.sin θ ^ 2 := by
          rw [← hCos]
          nlinarith [Real.sin_sq_add_cos_sq θ]
    have hHat :
        cosseratSO3Hat v = (θ / Real.sin θ) • S := by
      simpa [v, θ, S] using
        cosseratSO3PrincipalLogValue_hat_eq_formula
          rotation hDomain (by simpa [θ] using hθzero)
    have hTraceHat :
        Matrix.trace (cosseratSO3Hat v * cosseratSO3Hat v) =
          -2 * θ ^ 2 := by
      calc
        Matrix.trace (cosseratSO3Hat v * cosseratSO3Hat v) =
            (θ / Real.sin θ) ^ 2 * Matrix.trace (S * S) := by
          rw [hHat, smul_mul_assoc, mul_smul_comm,
            smul_smul, Matrix.trace_smul]
          ring
        _ = -2 * θ ^ 2 := by
          rw [hTraceS]
          field_simp [hSinNe]
    have hAngleTrace := cosseratSO3Hat_mul_self_trace v
    rw [hTraceHat] at hAngleTrace
    have hAngleSq :
        cosseratSO3Angle v ^ 2 = θ ^ 2 := by
      linarith
    have hAngleNonneg := cosseratSO3Angle_nonneg v
    have hθnonneg : 0 ≤ θ := le_of_lt hθpos
    nlinarith

/-- The ambient half-trace cosine of the exponential is cos(theta). -/
theorem cosseratSO3PrincipalTraceCosineMatrix_exponential_eq_cos
    (v : CosseratSO3Vector)
    (hθ : cosseratSO3Angle v ≠ 0) :
    cosseratSO3PrincipalTraceCosineMatrix
        (cosseratSO3MatrixExp (cosseratSO3Hat v)) =
      Real.cos (cosseratSO3Angle v) := by
  let θ := cosseratSO3Angle v
  have hθ' : θ ≠ 0 := by simpa [θ] using hθ
  have htrace :
      Matrix.trace (cosseratSO3MatrixExp (cosseratSO3Hat v)) =
        1 + 2 * Real.cos θ := by
    rw [cosseratSO3MatrixExp_hat_eq_rodrigues v hθ]
    simp only [Matrix.trace_add, Matrix.trace_one, Matrix.trace_smul,
      cosseratSO3Hat_trace, cosseratSO3Hat_mul_self_trace]
    simp only [smul_eq_mul, θ]
    norm_num [Fintype.card_fin]
    field_simp [hθ']
    ring
  change (1 / 2 : ℝ) *
      Matrix.trace (cosseratSO3MatrixExp (cosseratSO3Hat v)) - 1 / 2 =
        Real.cos (cosseratSO3Angle v)
  rw [htrace]
  dsimp [θ]
  ring

/-- The vee coordinates of the normalized skew part of the Rodrigues
rotation are sin(theta)/theta times the original rotation vector. -/
theorem cosseratSO3PrincipalSkewCoordinatesCLM_exponential
    (v : CosseratSO3Vector)
    (hθ : cosseratSO3Angle v ≠ 0) :
    cosseratSO3PrincipalSkewCoordinatesCLM
        (cosseratSO3MatrixExp (cosseratSO3Hat v)) =
      (Real.sin (cosseratSO3Angle v) / cosseratSO3Angle v) • v := by
  let θ := cosseratSO3Angle v
  let K := cosseratSO3Hat v
  let a := Real.sin θ / θ
  let b := (1 - Real.cos θ) / θ ^ 2
  have hRod :
      cosseratSO3MatrixExp K = 1 + a • K + b • (K * K) := by
    simpa [θ, K, a, b] using
      cosseratSO3MatrixExp_hat_eq_rodrigues v hθ
  have hKskew : Kᵀ = -K := by
    simpa [K] using cosseratSO3Hat_skew v
  have hK2symm : (K * K)ᵀ = K * K := by
    rw [Matrix.transpose_mul, hKskew]
    simp
  have hSkew :
      (1 / 2 : ℝ) •
        (cosseratSO3MatrixExp K - (cosseratSO3MatrixExp K)ᵀ) =
          a • K := by
    rw [hRod]
    simp only [Matrix.transpose_add, Matrix.transpose_smul,
      Matrix.transpose_one, hKskew, hK2symm, smul_neg]
    ext i j
    simp [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
    ring
  change cosseratSO3PrincipalVeeCLM
      ((1 / 2 : ℝ) •
        (cosseratSO3MatrixExp K - (cosseratSO3MatrixExp K)ᵀ)) = _
  rw [hSkew, map_smul, cosseratSO3PrincipalVeeCLM_hat]

/-- The scalar axis-angle factor equals theta/sin(theta) on the
nonzero principal interval. -/
theorem cosseratSO3PrincipalLogScale_cos
    (θ : ℝ) (hθ : 0 < θ) (hθπ : θ < Real.pi) :
    cosseratSO3PrincipalLogScale (Real.cos θ) =
      θ / Real.sin θ := by
  have hArc : Real.arccos (Real.cos θ) = θ :=
    Real.arccos_cos (le_of_lt hθ) (le_of_lt hθπ)
  have hSin : 0 < Real.sin θ :=
    Real.sin_pos_of_pos_of_lt_pi hθ hθπ
  have hRad : 1 - Real.cos θ ^ 2 = Real.sin θ ^ 2 := by
    nlinarith [Real.sin_sq_add_cos_sq θ]
  have hSqrt :
      Real.sqrt (1 - Real.cos θ ^ 2) = Real.sin θ := by
    rw [hRad, Real.sqrt_sq_eq_abs, abs_of_pos hSin]
  change Real.arccos (Real.cos θ) /
      Real.sqrt (1 - Real.cos θ ^ 2) = _
  rw [hArc, hSqrt]

/-- The concrete ambient logarithm is a left inverse of the exponential
chart throughout the open rotation-vector ball of radius pi. -/
theorem cosseratSO3PrincipalLogMatrixExtension_exponential_eq
    (v : CosseratSO3Vector)
    (hθπ : cosseratSO3Angle v < Real.pi) :
    cosseratSO3PrincipalLogMatrixExtension
        (cosseratSO3MatrixExp (cosseratSO3Hat v)) = v := by
  by_cases hzero : cosseratSO3Angle v = 0
  · have hv : v = 0 :=
      (cosseratSO3Angle_eq_zero_iff v).mp hzero
    subst v
    have hK : cosseratSO3Hat (0 : CosseratSO3Vector) = 0 := by
      ext i j
      fin_cases i <;> fin_cases j <;> simp [cosseratSO3Hat]
    have hExp : cosseratSO3MatrixExp (cosseratSO3Hat (0 : CosseratSO3Vector)) =
        (1 : Matrix (Fin 3) (Fin 3) ℝ) := by
      rw [hK, cosseratSO3MatrixExp_zero]
    have hCos :
        cosseratSO3PrincipalTraceCosineMatrix
          (1 : Matrix (Fin 3) (Fin 3) ℝ) = 1 := by
      change (1 / 2 : ℝ) * Matrix.trace (1 : Matrix (Fin 3) (Fin 3) ℝ) -
        1 / 2 = 1
      simp [Matrix.trace_one]
      norm_num
    have hVee :
        cosseratSO3PrincipalSkewCoordinatesCLM
          (1 : Matrix (Fin 3) (Fin 3) ℝ) = 0 := by
      change cosseratSO3PrincipalVeeCLM
        ((1 / 2 : ℝ) •
          ((1 : Matrix (Fin 3) (Fin 3) ℝ) -
            Matrix.transpose (1 : Matrix (Fin 3) (Fin 3) ℝ))) = 0
      simp
    rw [hExp]
    change cosseratSO3PrincipalLogScale
        (cosseratSO3PrincipalTraceCosineMatrix
          (1 : Matrix (Fin 3) (Fin 3) ℝ)) •
        cosseratSO3PrincipalSkewCoordinatesCLM
          (1 : Matrix (Fin 3) (Fin 3) ℝ) = 0
    rw [hCos, hVee]
    simp [cosseratSO3PrincipalLogScale]
  · have hθ : 0 < cosseratSO3Angle v :=
      lt_of_le_of_ne (cosseratSO3Angle_nonneg v) (Ne.symm hzero)
    have hθne : cosseratSO3Angle v ≠ 0 := ne_of_gt hθ
    have hCos :=
      cosseratSO3PrincipalTraceCosineMatrix_exponential_eq_cos v hθne
    have hCoords :=
      cosseratSO3PrincipalSkewCoordinatesCLM_exponential v hθne
    have hScale := cosseratSO3PrincipalLogScale_cos
      (cosseratSO3Angle v) hθ hθπ
    change cosseratSO3PrincipalLogScale
        (cosseratSO3PrincipalTraceCosineMatrix
          (cosseratSO3MatrixExp (cosseratSO3Hat v))) •
        cosseratSO3PrincipalSkewCoordinatesCLM
          (cosseratSO3MatrixExp (cosseratSO3Hat v)) = v
    rw [hCos, hScale, hCoords]
    ext i
    simp only [Pi.smul_apply, smul_eq_mul]
    field_simp [hθne, ne_of_gt
      (Real.sin_pos_of_pos_of_lt_pi hθ hθπ)]

/-- On the nonzero principal branch, the ambient extension agrees with
the proof-carrying SO(3) principal logarithm. -/
theorem cosseratSO3PrincipalLogMatrixExtension_eq_value
    (rotation : CosseratSO3)
    (hDomain : cosseratSO3PrincipalDomain rotation)
    (hAngle : 0 < cosseratSO3PrincipalAngle rotation) :
    cosseratSO3PrincipalLogMatrixExtension rotation.val =
      cosseratSO3PrincipalLogValue rotation hDomain := by
  have hCosine :
      cosseratSO3PrincipalTraceCosineMatrix rotation.val =
        cosseratSO3PrincipalTraceCosine rotation := by
    change (1 / 2 : ℝ) * Matrix.trace rotation.val - 1 / 2 =
      (Matrix.trace rotation.val - 1) / 2
    ring
  have hAngleSin :
      Real.sin (cosseratSO3PrincipalAngle rotation) =
        Real.sqrt (1 -
          cosseratSO3PrincipalTraceCosineMatrix rotation.val ^ 2) := by
    rw [cosseratSO3PrincipalAngle, hCosine]
    exact Real.sin_arccos _
  have hScale :
      cosseratSO3PrincipalLogScale
          (cosseratSO3PrincipalTraceCosineMatrix rotation.val) =
        cosseratSO3PrincipalAngle rotation /
          Real.sin (cosseratSO3PrincipalAngle rotation) := by
    change Real.arccos
        (cosseratSO3PrincipalTraceCosineMatrix rotation.val) /
        Real.sqrt (1 -
          cosseratSO3PrincipalTraceCosineMatrix rotation.val ^ 2) = _
    rw [← hAngleSin, hCosine, cosseratSO3PrincipalAngle]
  change
    cosseratSO3PrincipalLogScale
        (cosseratSO3PrincipalTraceCosineMatrix rotation.val) •
      cosseratSO3PrincipalVeeCLM
        (cosseratSO3PrincipalSkewPart rotation) = _
  rw [hScale, cosseratSO3PrincipalVeeCLM_eq_veeCLM]
  exact
    (cosseratSO3PrincipalLogValue_eq_formula
      rotation hDomain (ne_of_gt hAngle)).symm

/-- Principal-domain membership of the exponential chart on the
radius-pi ball. -/
theorem cosseratSO3Exponential_mem_principalDomain
    (v : CosseratSO3Vector)
    (hθπ : cosseratSO3Angle v < Real.pi) :
    cosseratSO3PrincipalDomain (cosseratSO3Exponential v) := by
  by_cases hzero : cosseratSO3Angle v = 0
  · have hv : v = 0 :=
      (cosseratSO3Angle_eq_zero_iff v).mp hzero
    subst v
    norm_num [cosseratSO3PrincipalDomain, cosseratSO3Exponential_zero]
  · have hθ : 0 < cosseratSO3Angle v :=
      lt_of_le_of_ne (cosseratSO3Angle_nonneg v) (Ne.symm hzero)
    have hcosLower :
        -1 < Real.cos (cosseratSO3Angle v) := by
      have h := Real.cos_lt_cos_of_nonneg_of_le_pi
        (le_of_lt hθ) le_rfl hθπ
      simpa using h
    have htrace :
        Matrix.trace (cosseratSO3MatrixExp (cosseratSO3Hat v)) =
          1 + 2 * Real.cos (cosseratSO3Angle v) := by
      rw [cosseratSO3MatrixExp_hat_eq_rodrigues v (ne_of_gt hθ)]
      simp only [Matrix.trace_add, Matrix.trace_one, Matrix.trace_smul,
        cosseratSO3Hat_trace, cosseratSO3Hat_mul_self_trace]
      simp only [smul_eq_mul]
      norm_num [Fintype.card_fin]
      field_simp [ne_of_gt hθ]
      ring
    change -1 < Matrix.trace
      (cosseratSO3MatrixExp (cosseratSO3Hat v))
    rw [htrace]
    linarith

/-- On nonzero principal rotations, the proof-carrying logarithm of the
exponential chart recovers the original rotation vector. -/
theorem cosseratSO3PrincipalLogValue_exponential_eq
    (v : CosseratSO3Vector)
    (hθ : 0 < cosseratSO3Angle v)
    (hθπ : cosseratSO3Angle v < Real.pi) :
    cosseratSO3PrincipalLogValue
        (cosseratSO3Exponential v)
        (cosseratSO3Exponential_mem_principalDomain v hθπ) = v := by
  have hDomain := cosseratSO3Exponential_mem_principalDomain v hθπ
  have hCosineTyped :
      cosseratSO3PrincipalTraceCosine (cosseratSO3Exponential v) =
        Real.cos (cosseratSO3Angle v) := by
    have h := cosseratSO3PrincipalTraceCosineMatrix_exponential_eq_cos
      v (ne_of_gt hθ)
    change (Matrix.trace (cosseratSO3MatrixExp (cosseratSO3Hat v)) - 1) / 2 =
      Real.cos (cosseratSO3Angle v)
    calc
      (Matrix.trace (cosseratSO3MatrixExp (cosseratSO3Hat v)) - 1) / 2 =
          (1 / 2 : ℝ) *
            Matrix.trace (cosseratSO3MatrixExp (cosseratSO3Hat v)) - 1 / 2 := by
              ring
      _ = Real.cos (cosseratSO3Angle v) := h
  have hAngle :
      cosseratSO3PrincipalAngle (cosseratSO3Exponential v) =
        cosseratSO3Angle v := by
    unfold cosseratSO3PrincipalAngle
    rw [hCosineTyped]
    exact Real.arccos_cos (le_of_lt hθ) (le_of_lt hθπ)
  have hAnglePos :
      0 < cosseratSO3PrincipalAngle (cosseratSO3Exponential v) := by
    rw [hAngle]
    exact hθ
  have hValue :
      cosseratSO3PrincipalLogValue
          (cosseratSO3Exponential v) hDomain =
        cosseratSO3PrincipalLogMatrixExtension
          (cosseratSO3Exponential v).val :=
    (cosseratSO3PrincipalLogMatrixExtension_eq_value
      (cosseratSO3Exponential v) hDomain hAnglePos).symm
  calc
    cosseratSO3PrincipalLogValue
        (cosseratSO3Exponential v) hDomain =
      cosseratSO3PrincipalLogMatrixExtension
        (cosseratSO3Exponential v).val := hValue
    _ = v := cosseratSO3PrincipalLogMatrixExtension_exponential_eq v hθπ


/-- The proof-carrying principal logarithm inverts the exponential
throughout the open radius-pi rotation-vector ball, including the
zero-angle case. -/
theorem cosseratSO3PrincipalLogValue_exponential_eq_of_lt_pi
    (v : CosseratSO3Vector)
    (hθπ : cosseratSO3Angle v < Real.pi) :
    cosseratSO3PrincipalLogValue
        (cosseratSO3Exponential v)
        (cosseratSO3Exponential_mem_principalDomain v hθπ) = v := by
  by_cases hzero : cosseratSO3Angle v = 0
  · have hv : v = 0 :=
      (cosseratSO3Angle_eq_zero_iff v).mp hzero
    subst v
    have hDomain :=
      cosseratSO3Exponential_mem_principalDomain
        (0 : CosseratSO3Vector) hθπ
    have hTrace :
        Matrix.trace (cosseratSO3Exponential
          (0 : CosseratSO3Vector)).val = 3 := by
      simp [cosseratSO3Exponential_zero, Matrix.trace_one]
    have hAngle :
        cosseratSO3PrincipalAngle
          (cosseratSO3Exponential (0 : CosseratSO3Vector)) = 0 :=
      (cosseratSO3PrincipalAngle_eq_zero_iff _).2 hTrace
    exact cosseratSO3PrincipalLogValue_eq_zero_of_angle_eq_zero
      (cosseratSO3Exponential (0 : CosseratSO3Vector))
      hDomain hAngle
  · have hθ : 0 < cosseratSO3Angle v :=
      lt_of_le_of_ne (cosseratSO3Angle_nonneg v) (Ne.symm hzero)
    exact cosseratSO3PrincipalLogValue_exponential_eq v hθ hθπ

/-- Reconstruct a principal-domain rotation from its normalized
skew part. This is the algebraic identity needed for the converse
logarithm/exponential law. -/
theorem cosseratSO3PrincipalSkewPart_reconstruction
    (rotation : CosseratSO3)
    (hDomain : cosseratSO3PrincipalDomain rotation) :
    rotation.val =
      (1 : Matrix (Fin 3) (Fin 3) ℝ) +
        cosseratSO3PrincipalSkewPart rotation +
        (1 / (1 + cosseratSO3PrincipalTraceCosine rotation)) •
          (cosseratSO3PrincipalSkewPart rotation *
            cosseratSO3PrincipalSkewPart rotation) := by
  let M := rotation.val
  let MT := Matrix.transpose M
  let c := cosseratSO3PrincipalTraceCosine rotation
  let S := cosseratSO3PrincipalSkewPart rotation
  have hc : -1 < c :=
    (cosseratSO3PrincipalTraceCosine_mem_Ioc rotation hDomain).1
  have hden : 1 + c ≠ 0 := by linarith
  have hSquare :
      S * S =
        ((1 + c) / 2) •
          (M + MT - (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)) := by
    simpa [S, c, M, MT] using
      cosseratSO3PrincipalSkewPart_mul_self rotation
  have hScaled :
      (1 / (1 + c) : ℝ) • (S * S) =
        (1 / 2 : ℝ) •
          (M + MT - (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)) := by
    rw [hSquare, smul_smul]
    congr 1
    field_simp [hden]
    <;> ring
  have hLinear :
      (1 : Matrix (Fin 3) (Fin 3) ℝ) +
          (1 / 2 : ℝ) • (M - MT) +
          (1 / 2 : ℝ) •
            (M + MT - (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)) = M := by
    ext i j
    simp [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply]
    ring
  calc
    M =
        (1 : Matrix (Fin 3) (Fin 3) ℝ) +
          (1 / 2 : ℝ) • (M - MT) +
          (1 / 2 : ℝ) •
            (M + MT - (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)) :=
      hLinear.symm
    _ = (1 : Matrix (Fin 3) (Fin 3) ℝ) + S +
          (1 / 2 : ℝ) •
            (M + MT - (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)) := by
      rw [show S = (1 / 2 : ℝ) • (M - MT) by rfl]
    _ = (1 : Matrix (Fin 3) (Fin 3) ℝ) + S +
          (1 / (1 + c) : ℝ) • (S * S) := by
      rw [← hScaled]

/-- On the entire open principal-logarithm domain, exponentiating the
concrete logarithm recovers the original proper rotation. The zero-angle
case uses the trace-three characterization of the identity; the
nonzero-angle case follows from Rodrigues and the skew-part reconstruction
identity above. -/
theorem cosseratSO3PrincipalLogValue_exponential_eq_rotation
    (rotation : CosseratSO3)
    (hDomain : cosseratSO3PrincipalDomain rotation) :
    cosseratSO3MatrixExp
        (cosseratSO3Hat (cosseratSO3PrincipalLogValue rotation hDomain)) =
      rotation.val := by
  let θ := cosseratSO3PrincipalAngle rotation
  let S := cosseratSO3PrincipalSkewPart rotation
  by_cases hzero : θ = 0
  · have hTrace : Matrix.trace rotation.val = 3 := by
      exact (cosseratSO3PrincipalAngle_eq_zero_iff rotation).mp
        (by simpa [θ] using hzero)
    have hRotation : rotation.val =
        (1 : Matrix (Fin 3) (Fin 3) ℝ) :=
      cosseratSO3_eq_one_of_trace_eq_three rotation hTrace
    have hLog :
        cosseratSO3PrincipalLogValue rotation hDomain = 0 :=
      cosseratSO3PrincipalLogValue_eq_zero_of_angle_eq_zero
        rotation hDomain (by simpa [θ] using hzero)
    have hHatZero :
        cosseratSO3Hat (0 : CosseratSO3Vector) = 0 := by
      ext i j
      fin_cases i <;> fin_cases j <;> simp [cosseratSO3Hat]
    have hLogHatZero :
        cosseratSO3Hat (cosseratSO3PrincipalLogValue rotation hDomain) = 0 := by
      rw [hLog]
      exact hHatZero
    rw [hLogHatZero, cosseratSO3MatrixExp_zero, hRotation]
  · have hθpos : 0 < θ := by
      exact lt_of_le_of_ne
        (by simpa [θ] using cosseratSO3PrincipalAngle_nonneg rotation)
        (Ne.symm hzero)
    have hθpi : θ < Real.pi := by
      simpa [θ] using cosseratSO3PrincipalAngle_lt_pi rotation hDomain
    have hSinPos : 0 < Real.sin θ :=
      Real.sin_pos_of_pos_of_lt_pi hθpos hθpi
    have hSinNe : Real.sin θ ≠ 0 := ne_of_gt hSinPos
    have hAngle :
        cosseratSO3Angle
            (cosseratSO3PrincipalLogValue rotation hDomain) = θ := by
      simpa [θ] using cosseratSO3PrincipalLogValue_angle_eq rotation hDomain
    have hLogHat :
        cosseratSO3Hat (cosseratSO3PrincipalLogValue rotation hDomain) =
          (θ / Real.sin θ) • S := by
      simpa [θ, S] using
        cosseratSO3PrincipalLogValue_hat_eq_formula
          rotation hDomain (by simpa [θ] using hzero)
    have hLogHatSquare :
        cosseratSO3Hat (cosseratSO3PrincipalLogValue rotation hDomain) *
          cosseratSO3Hat (cosseratSO3PrincipalLogValue rotation hDomain) =
          (θ / Real.sin θ) ^ 2 • (S * S) := by
      calc
        _ = ((θ / Real.sin θ) * (θ / Real.sin θ)) • (S * S) := by
          rw [hLogHat, smul_mul_assoc, mul_smul_comm, smul_smul]
        _ = (θ / Real.sin θ) ^ 2 • (S * S) := by
          rw [pow_two]
    have hRodrigues := cosseratSO3MatrixExp_hat_eq_rodrigues
      (cosseratSO3PrincipalLogValue rotation hDomain)
      (by rw [hAngle]; exact hzero)
    have hRodriguesAtLog :
        cosseratSO3MatrixExp
            (cosseratSO3Hat (cosseratSO3PrincipalLogValue rotation hDomain)) =
          (1 : Matrix (Fin 3) (Fin 3) ℝ) +
            (Real.sin θ / θ) •
              cosseratSO3Hat (cosseratSO3PrincipalLogValue rotation hDomain) +
            ((1 - Real.cos θ) / θ ^ 2) •
              (cosseratSO3Hat (cosseratSO3PrincipalLogValue rotation hDomain) *
                cosseratSO3Hat (cosseratSO3PrincipalLogValue rotation hDomain)) := by
      simpa [hAngle] using hRodrigues
    have hFirst :
        Real.sin θ / θ * (θ / Real.sin θ) = 1 := by
      field_simp [hzero, hSinNe]
    have hDen : 1 + Real.cos θ ≠ 0 := by
      have hcos := cosseratSO3PrincipalAngle_cos rotation hDomain
      rw [hcos]
      exact ne_of_gt (by
        linarith [(cosseratSO3PrincipalTraceCosine_mem_Ioc
          rotation hDomain).1])
    have hSecond :
        (1 - Real.cos θ) / θ ^ 2 * (θ / Real.sin θ) ^ 2 =
          1 / (1 + Real.cos θ) := by
      field_simp [hzero, hSinNe, hDen]
      nlinarith [Real.sin_sq_add_cos_sq θ]
    have hReconstruction :
        rotation.val =
          (1 : Matrix (Fin 3) (Fin 3) ℝ) + S +
            (1 / (1 + Real.cos θ)) • (S * S) := by
      have hcos := cosseratSO3PrincipalAngle_cos rotation hDomain
      simpa [S, ← hcos] using
        cosseratSO3PrincipalSkewPart_reconstruction rotation hDomain
    calc
      cosseratSO3MatrixExp
          (cosseratSO3Hat (cosseratSO3PrincipalLogValue rotation hDomain)) =
        (1 : Matrix (Fin 3) (Fin 3) ℝ) +
          (Real.sin θ / θ) •
            cosseratSO3Hat (cosseratSO3PrincipalLogValue rotation hDomain) +
          ((1 - Real.cos θ) / θ ^ 2) •
            (cosseratSO3Hat (cosseratSO3PrincipalLogValue rotation hDomain) *
              cosseratSO3Hat (cosseratSO3PrincipalLogValue rotation hDomain)) :=
        hRodriguesAtLog
      _ = (1 : Matrix (Fin 3) (Fin 3) ℝ) +
            (Real.sin θ / θ) • ((θ / Real.sin θ) • S) +
            ((1 - Real.cos θ) / θ ^ 2) •
              ((θ / Real.sin θ) ^ 2 • (S * S)) := by
        rw [hLogHatSquare, hLogHat]
      _ = (1 : Matrix (Fin 3) (Fin 3) ℝ) + S +
            (1 / (1 + Real.cos θ)) • (S * S) := by
        rw [smul_smul, smul_smul, hFirst, hSecond]
        simp
      _ = rotation.val := hReconstruction.symm

/-- The principal logarithm composed with the exponential chart. Outside
the open principal radius-pi ball the value is totalized to zero; this
extension does not alter the local map at the identity. -/
noncomputable def cosseratSO3PrincipalLogValueExpChart
    (v : CosseratSO3Vector) : CosseratSO3Vector := by
  classical
  exact if hθ : cosseratSO3Angle v < Real.pi then
    cosseratSO3PrincipalLogValue
      (cosseratSO3Exponential v)
      (cosseratSO3Exponential_mem_principalDomain v hθ)
  else 0

/-- On the open principal chart, logarithm after exponential is the
identity, including at the identity rotation. -/
theorem cosseratSO3PrincipalLogValueExpChart_eq_self
    (v : CosseratSO3Vector)
    (hθπ : cosseratSO3Angle v < Real.pi) :
    cosseratSO3PrincipalLogValueExpChart v = v := by
  simp only [cosseratSO3PrincipalLogValueExpChart, dif_pos hθπ]
  exact cosseratSO3PrincipalLogValue_exponential_eq_of_lt_pi v hθπ

/-- The concrete principal angle is continuous in the Euclidean
rotation-vector coordinates. -/
theorem cosseratSO3Angle_continuous :
    Continuous cosseratSO3Angle := by
  unfold cosseratSO3Angle cosseratSO3SquaredAngle
  fun_prop

/-- On the full open radius-pi chart, the principal logarithm after
the exponential has the identity Fréchet derivative. -/
theorem cosseratSO3PrincipalLogValueExpChart_hasFDerivAt
    (v : CosseratSO3Vector)
    (hθπ : cosseratSO3Angle v < Real.pi) :
    HasFDerivAt cosseratSO3PrincipalLogValueExpChart
      (ContinuousLinearMap.id ℝ CosseratSO3Vector) v := by
  have hOpen :
      IsOpen {w : CosseratSO3Vector |
        cosseratSO3Angle w < Real.pi} :=
    isOpen_lt cosseratSO3Angle_continuous continuous_const
  have hEq :
      cosseratSO3PrincipalLogValueExpChart =ᶠ[𝓝 v] id := by
    filter_upwards [hOpen.mem_nhds hθπ] with w hw
    exact cosseratSO3PrincipalLogValueExpChart_eq_self w hw
  exact (hasFDerivAt_id v).congr_of_eventuallyEq hEq

/-- The identity differential at zero is the removable endpoint of the
open principal-chart derivative theorem. The proof avoids differentiating
the totalized ambient extension at its 0/0 expression. -/
theorem cosseratSO3PrincipalLogValueExpChart_hasFDerivAt_zero :
    HasFDerivAt cosseratSO3PrincipalLogValueExpChart
      (ContinuousLinearMap.id ℝ CosseratSO3Vector)
      (0 : CosseratSO3Vector) :=
  cosseratSO3PrincipalLogValueExpChart_hasFDerivAt
    (0 : CosseratSO3Vector)
    (by simpa [cosseratSO3Angle, cosseratSO3SquaredAngle] using Real.pi_pos)

/-- Euclidean coordinate dot product for rotation vectors. -/
def cosseratSO3Dot (v w : CosseratSO3Vector) : ℝ :=
  v 0 * w 0 + v 1 * w 1 + v 2 * w 2

/-- Trace of a product of two hat matrices. -/
theorem cosseratSO3Hat_mul_trace
    (v w : CosseratSO3Vector) :
    Matrix.trace (cosseratSO3Hat v * cosseratSO3Hat w) =
      -2 * cosseratSO3Dot v w := by
  simp [Matrix.trace, Matrix.mul_apply, cosseratSO3Hat,
    cosseratSO3Dot, Fin.sum_univ_succ] <;> ring

/-- The product of a skew hat matrix and a symmetric squared hat matrix
has zero trace. -/
theorem cosseratSO3Hat_mul_hat_square_trace_zero
    (v w : CosseratSO3Vector) :
    Matrix.trace
      (cosseratSO3Hat w * (cosseratSO3Hat v * cosseratSO3Hat v)) = 0 := by
  let U := cosseratSO3Hat w
  let K := cosseratSO3Hat v
  have hU : Uᵀ = -U := by
    simpa [U] using cosseratSO3Hat_skew w
  have hK : Kᵀ = -K := by
    simpa [K] using cosseratSO3Hat_skew v
  have hK2 : (K * K)ᵀ = K * K := by
    rw [Matrix.transpose_mul, hK]
    simp
  have hzero :
      Matrix.trace (U * (K * K)) =
        -Matrix.trace (U * (K * K)) := by
    calc
      Matrix.trace (U * (K * K)) =
          Matrix.trace ((U * (K * K))ᵀ) := by
            rw [Matrix.trace_transpose]
      _ = Matrix.trace ((K * K)ᵀ * Uᵀ) := by
            rw [Matrix.transpose_mul]
      _ = Matrix.trace ((K * K) * (-U)) := by rw [hK2, hU]
      _ = -Matrix.trace ((K * K) * U) := by simp
      _ = -Matrix.trace (U * (K * K)) := by
            rw [Matrix.trace_mul_comm]
  linarith

/-- Anticommutator identity for a hat matrix and the square of another
hat matrix. This is the matrix form of the vector triple-product identity. -/
theorem cosseratSO3Hat_anticommutator_mul_self
    (v w : CosseratSO3Vector) :
    cosseratSO3Hat w * (cosseratSO3Hat v * cosseratSO3Hat v) +
        (cosseratSO3Hat v * cosseratSO3Hat v) * cosseratSO3Hat w =
      -cosseratSO3Hat (cosseratSO3Cross v (cosseratSO3Cross v w)) -
        (2 * cosseratSO3SquaredAngle v) • cosseratSO3Hat w := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Matrix.mul_apply, cosseratSO3Hat, cosseratSO3Cross,
      cosseratSO3SquaredAngle, Fin.sum_univ_succ] <;> ring

/-- The normalized skew part of a world-left tangent direction
hat(eta) * Exp(hat(phi)), expressed in rotation-vector coordinates. -/
theorem cosseratSO3PrincipalSkewCoordinatesCLM_worldLeft
    (v eta : CosseratSO3Vector)
    (a b : ℝ)
    (hExp :
      cosseratSO3MatrixExp (cosseratSO3Hat v) =
        1 + a • cosseratSO3Hat v +
          b • (cosseratSO3Hat v * cosseratSO3Hat v)) :
    cosseratSO3PrincipalSkewCoordinatesCLM
        (cosseratSO3Hat eta *
          cosseratSO3MatrixExp (cosseratSO3Hat v)) =
      (1 - b * cosseratSO3SquaredAngle v) • eta +
        (-(a / 2)) • cosseratSO3Cross v eta +
        (-(b / 2)) •
          cosseratSO3Cross v (cosseratSO3Cross v eta) := by
  let U := cosseratSO3Hat eta
  let K := cosseratSO3Hat v
  let K2 := K * K
  let E := cosseratSO3MatrixExp K
  have hE : E = 1 + a • K + b • K2 := by
    change cosseratSO3MatrixExp K = 1 + a • K + b • (K * K)
    simpa [K] using hExp
  have hKskew : Kᵀ = -K := by
    simpa [K] using cosseratSO3Hat_skew v
  have hUskew : Uᵀ = -U := by
    simpa [U] using cosseratSO3Hat_skew eta
  have hK2symm : K2ᵀ = K2 := by
    rw [Matrix.transpose_mul, hKskew]
    simp [K2]
  have hET : Eᵀ = 1 + (-a) • K + b • K2 := by
    calc
      Eᵀ = (1 + a • K + b • K2)ᵀ := congrArg Matrix.transpose hE
      _ = 1 + (-a) • K + b • K2 := by
        simp [Matrix.transpose_add, Matrix.transpose_smul,
          hKskew, hK2symm, smul_neg]
  have hDiff :
      U * E + Eᵀ * U =
        2 • U + a • (U * K - K * U) +
          b • (U * K2 + K2 * U) := by
    rw [hET, hE]
    simp only [Matrix.mul_add, Matrix.add_mul, Matrix.one_mul,
      Matrix.mul_one, mul_smul_comm, smul_mul_assoc]
    module
  have hCross :
      cosseratSO3Cross eta v = -cosseratSO3Cross v eta := by
    ext i
    fin_cases i <;> simp [cosseratSO3Cross] <;> ring
  have hHatNeg (x : CosseratSO3Vector) :
      cosseratSO3Hat (-x) = -cosseratSO3Hat x := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [cosseratSO3Hat]
  have hComm :
      U * K - K * U =
        -cosseratSO3Hat (cosseratSO3Cross v eta) := by
    have h := cosseratSO3Hat_cross_eq_commutator eta v
    calc
      U * K - K * U =
          cosseratSO3Hat (cosseratSO3Cross eta v) := by
            simpa [U, K] using h.symm
      _ = -cosseratSO3Hat (cosseratSO3Cross v eta) := by
            rw [hCross, hHatNeg]
  have hAnti :
      U * K2 + K2 * U =
        -cosseratSO3Hat
            (cosseratSO3Cross v (cosseratSO3Cross v eta)) -
          (2 * cosseratSO3SquaredAngle v) • U := by
    simpa [U, K2, K] using
      cosseratSO3Hat_anticommutator_mul_self v eta
  have hHalf :
      (1 / 2 : ℝ) • (U * E + Eᵀ * U) =
        (1 - b * cosseratSO3SquaredAngle v) • U +
          (-(a / 2)) •
            cosseratSO3Hat (cosseratSO3Cross v eta) +
          (-(b / 2)) •
            cosseratSO3Hat
              (cosseratSO3Cross v (cosseratSO3Cross v eta)) := by
    rw [hDiff, hComm, hAnti]
    module
  have hTranspose :
      (U * E)ᵀ = -(Eᵀ * U) := by
    rw [Matrix.transpose_mul, hUskew]
    simp
  change cosseratSO3PrincipalVeeCLM
      ((1 / 2 : ℝ) • (U * E - (U * E)ᵀ)) = _
  rw [hTranspose]
  simp only [sub_neg_eq_add]
  rw [hHalf]
  simp [U, map_add, map_smul, cosseratSO3PrincipalVeeCLM_hat]

/-- The ambient half-trace derivative in a world-left tangent direction
is minus the first Rodrigues coefficient times the coordinate dot product. -/
theorem cosseratSO3PrincipalTraceCosineMatrixCLM_worldLeft
    (v eta : CosseratSO3Vector)
    (a b : ℝ)
    (hExp :
      cosseratSO3MatrixExp (cosseratSO3Hat v) =
        1 + a • cosseratSO3Hat v +
          b • (cosseratSO3Hat v * cosseratSO3Hat v)) :
    cosseratSO3PrincipalTraceCosineMatrixCLM
        (cosseratSO3Hat eta *
          cosseratSO3MatrixExp (cosseratSO3Hat v)) =
      -a * cosseratSO3Dot v eta := by
  let U := cosseratSO3Hat eta
  let K := cosseratSO3Hat v
  have hRod : cosseratSO3MatrixExp K =
      1 + a • K + b • (K * K) := by
    simpa [K] using hExp
  have hMulSmul (c : ℝ) (A : Matrix (Fin 3) (Fin 3) ℝ) :
      U * (c • A) = c • (U * A) := by
    ext i j
    simp [Matrix.mul_apply, Matrix.smul_apply, Fin.sum_univ_succ]
    ring_nf
  have hTraceU : Matrix.trace U = 0 := by
    simpa [U] using cosseratSO3Hat_trace eta
  have hDotComm :
      cosseratSO3Dot eta v = cosseratSO3Dot v eta := by
    simp [cosseratSO3Dot, mul_comm]
  have hTraceUK :
      Matrix.trace (U * K) = -2 * cosseratSO3Dot v eta := by
    simpa [U, K, hDotComm] using cosseratSO3Hat_mul_trace eta v
  have hTraceUK2 :
      Matrix.trace (U * (K * K)) = 0 := by
    simpa [U, K] using cosseratSO3Hat_mul_hat_square_trace_zero v eta
  have hTrace :
      Matrix.trace (U * cosseratSO3MatrixExp K) =
        -2 * a * cosseratSO3Dot v eta := by
    rw [hRod, Matrix.mul_add, Matrix.mul_add, Matrix.mul_one]
    rw [hMulSmul a K, hMulSmul b (K * K)]
    simp only [Matrix.trace_add, Matrix.trace_smul,
      hTraceU, hTraceUK, hTraceUK2]
    ring
  change (1 / 2 : ℝ) *
      Matrix.trace (cosseratSO3Hat eta *
        cosseratSO3MatrixExp (cosseratSO3Hat v)) = _
  rw [hTrace]
  ring


/-- On the nonzero principal branch, the Fréchet differential of the
concrete principal logarithm, evaluated on a world-left tangent direction,
is exactly the inverse world-left SO(3) left Jacobian. The theorem also
supplies the Fréchet differentiability witness at the same rotation. -/
theorem cosseratSO3PrincipalLogMatrixExtension_fderiv_worldLeft_exp
    (v eta : CosseratSO3Vector)
    (hθ : 0 < cosseratSO3Angle v)
    (hθπ : cosseratSO3Angle v < Real.pi) :
    HasFDerivAt cosseratSO3PrincipalLogMatrixExtension
      (cosseratSO3PrincipalLogMatrixExtensionFDeriv
        (cosseratSO3MatrixExp (cosseratSO3Hat v)))
      (cosseratSO3MatrixExp (cosseratSO3Hat v)) ∧
    cosseratSO3PrincipalLogMatrixExtensionFDeriv
        (cosseratSO3MatrixExp (cosseratSO3Hat v))
        (cosseratSO3Hat eta *
          cosseratSO3MatrixExp (cosseratSO3Hat v)) =
      cosseratSO3LeftJacobianInverseCandidate v eta := by
  let θ := cosseratSO3Angle v
  let E := cosseratSO3MatrixExp (cosseratSO3Hat v)
  let H := cosseratSO3Hat eta * E
  let a := Real.sin θ / θ
  let b := (1 - Real.cos θ) / θ ^ 2
  let s := θ ^ 2
  let α := θ / Real.sin θ
  let α' := (θ * Real.cos θ - Real.sin θ) /
      Real.sin θ ^ 3
  let w₁ := cosseratSO3Cross v eta
  let w₂ := cosseratSO3Cross v w₁
  have hθne : θ ≠ 0 := by
    simpa [θ] using ne_of_gt hθ
  have hSinPos : 0 < Real.sin θ :=
    Real.sin_pos_of_pos_of_lt_pi hθ hθπ
  have hSinNe : Real.sin θ ≠ 0 := ne_of_gt hSinPos
  have hAngleSq : cosseratSO3SquaredAngle v = s := by
    simpa [s, θ] using (cosseratSO3Angle_sq v).symm
  have hRod :
      E = 1 + a • cosseratSO3Hat v +
        b • (cosseratSO3Hat v * cosseratSO3Hat v) := by
    simpa [E, a, b, θ] using
      cosseratSO3MatrixExp_hat_eq_rodrigues v hθne
  have hCos :
      cosseratSO3PrincipalTraceCosineMatrix E = Real.cos θ := by
    simpa [E, θ] using
      cosseratSO3PrincipalTraceCosineMatrix_exponential_eq_cos
        v hθne
  have hCosLower : -1 < Real.cos θ := by
    have h := Real.cos_lt_cos_of_nonneg_of_le_pi
      (le_of_lt hθ) le_rfl hθπ
    simpa using h
  have hCosUpper : Real.cos θ < 1 := by
    have h := Real.cos_lt_cos_of_nonneg_of_le_pi
      (show (0 : ℝ) ≤ 0 by norm_num)
      (le_of_lt hθπ) hθ
    simpa using h
  have hCosIoo :
      cosseratSO3PrincipalTraceCosineMatrix E ∈ Set.Ioo (-1) 1 := by
    rw [hCos]
    exact ⟨hCosLower, hCosUpper⟩
  have hAmbient :
      HasFDerivAt cosseratSO3PrincipalLogMatrixExtension
        (cosseratSO3PrincipalLogMatrixExtensionFDeriv E) E :=
    cosseratSO3PrincipalLogMatrixExtension_hasFDerivAt E hCosIoo
  have hScale :
      cosseratSO3PrincipalLogScale (Real.cos θ) = α := by
    simpa [α] using cosseratSO3PrincipalLogScale_cos θ hθ hθπ
  have hSqrt :
      Real.sqrt (1 - Real.cos θ ^ 2) = Real.sin θ := by
    have hRad : 1 - Real.cos θ ^ 2 = Real.sin θ ^ 2 := by
      nlinarith [Real.sin_sq_add_cos_sq θ]
    rw [hRad, Real.sqrt_sq_eq_abs, abs_of_pos hSinPos]
  have hScaleDerivative :
      cosseratSO3PrincipalLogScaleDerivative (Real.cos θ) = α' := by
    change
      (Real.cos θ * Real.arccos (Real.cos θ) -
        Real.sqrt (1 - Real.cos θ ^ 2)) /
          Real.sqrt (1 - Real.cos θ ^ 2) ^ 3 = _
    rw [Real.arccos_cos (le_of_lt hθ) (le_of_lt hθπ), hSqrt]
    ring
  have hTraceDirection :
      cosseratSO3PrincipalTraceCosineMatrixCLM H =
        -a * cosseratSO3Dot v eta := by
    simpa [H, E, a, b, θ] using
      cosseratSO3PrincipalTraceCosineMatrixCLM_worldLeft
        v eta a b hRod
  have hSkewDirection :
      cosseratSO3PrincipalSkewCoordinatesCLM H =
        (1 - b * s) • eta +
          (-(a / 2)) • w₁ + (-(b / 2)) • w₂ := by
    have h := cosseratSO3PrincipalSkewCoordinatesCLM_worldLeft
      v eta a b hRod
    simpa [H, E, s, θ, w₁, w₂, hAngleSq] using h
  have hSkewExponential :
      cosseratSO3PrincipalSkewCoordinatesCLM E = a • v := by
    simpa [E, a, θ] using
      cosseratSO3PrincipalSkewCoordinatesCLM_exponential v hθne
  have hDotCross :
      cosseratSO3Dot v eta • v = w₂ + s • eta := by
    ext i
    have hi := congrFun (cosseratSO3Cross_triple_product v eta) i
    change cosseratSO3Dot v eta * v i =
      cosseratSO3Cross v (cosseratSO3Cross v eta) i +
        s * eta i
    rw [hi, ← hAngleSq]
    dsimp [cosseratSO3Dot, cosseratSO3SquaredAngle]
    ring
  have hCoeffEta :
      α * (1 - b * s) - α' * a ^ 2 * s = 1 := by
    dsimp [α, α', a, b, s]
    field_simp [hθne, hSinNe]
    ring
  have hCoeffCross :
      -(α * a / 2) = -((1 / 2 : ℝ)) := by
    dsimp [α, a]
    field_simp [hθne, hSinNe]
  have hCoeffDoubleCross :
      -(α * b / 2) - α' * a ^ 2 =
        1 / θ ^ 2 -
          (1 + Real.cos θ) / (2 * θ * Real.sin θ) := by
    dsimp [α, α', a, b]
    field_simp [hθne, hSinNe]
    ring
  have hDerivativeEvaluation :
      cosseratSO3PrincipalLogMatrixExtensionFDeriv E H =
        α •
          ((1 - b * s) • eta +
            (-(a / 2)) • w₁ + (-(b / 2)) • w₂) +
          ((-a * cosseratSO3Dot v eta) * α') • (a • v) := by
    change
      cosseratSO3PrincipalLogScale
          (cosseratSO3PrincipalTraceCosineMatrix E) •
        cosseratSO3PrincipalSkewCoordinatesCLM H +
      (cosseratSO3PrincipalTraceCosineMatrixCLM H *
          cosseratSO3PrincipalLogScaleDerivative
            (cosseratSO3PrincipalTraceCosineMatrix E)) •
        cosseratSO3PrincipalSkewCoordinatesCLM E = _
    rw [hCos, hScale, hScaleDerivative,
      hTraceDirection, hSkewDirection, hSkewExponential]
  have hSecondTerm :
      ((-a * cosseratSO3Dot v eta) * α') • (a • v) =
        (-α' * a ^ 2) • (cosseratSO3Dot v eta • v) := by
    ext i
    simp [Pi.smul_apply, smul_smul]
    ring
  have hCoefficientCombination :
      α •
          ((1 - b * s) • eta +
            (-(a / 2)) • w₁ + (-(b / 2)) • w₂) +
        ((-a * cosseratSO3Dot v eta) * α') • (a • v) =
      eta + (-(1 / 2 : ℝ)) • w₁ +
        (1 / θ ^ 2 -
          (1 + Real.cos θ) / (2 * θ * Real.sin θ)) • w₂ := by
    rw [hSecondTerm, hDotCross]
    calc
      α •
          ((1 - b * s) • eta +
            (-(a / 2)) • w₁ + (-(b / 2)) • w₂) +
        (-α' * a ^ 2) • (w₂ + s • eta) =
      (α * (1 - b * s) - α' * a ^ 2 * s) • eta +
        (-(α * a / 2)) • w₁ +
        (-(α * b / 2) - α' * a ^ 2) • w₂ := by
          ext i
          simp [Pi.smul_apply, smul_add, add_smul, smul_smul]
          ring
      _ = eta + (-(1 / 2 : ℝ)) • w₁ +
          (1 / θ ^ 2 -
            (1 + Real.cos θ) / (2 * θ * Real.sin θ)) • w₂ := by
          rw [hCoeffEta, hCoeffCross, hCoeffDoubleCross]
          simp only [one_smul]
  constructor
  · exact hAmbient
  · calc
      cosseratSO3PrincipalLogMatrixExtensionFDeriv E H =
          α •
            ((1 - b * s) • eta +
              (-(a / 2)) • w₁ + (-(b / 2)) • w₂) +
            ((-a * cosseratSO3Dot v eta) * α') • (a • v) :=
        hDerivativeEvaluation
      _ = eta + (-(1 / 2 : ℝ)) • w₁ +
          (1 / θ ^ 2 -
            (1 + Real.cos θ) / (2 * θ * Real.sin θ)) • w₂ :=
        hCoefficientCombination
      _ = cosseratSO3LeftJacobianInverseCandidate v eta := by
        simp [cosseratSO3LeftJacobianInverseCandidate,
          cosseratSO3LeftJacobianInverseCoefficient, w₁, w₂, θ,
          hθne]

/-- At zero rotation, the principal logarithm differential in
exponential-chart coordinates is the identity, which is exactly the
zero-angle inverse-left-Jacobian candidate. -/
theorem cosseratSO3PrincipalLogValueExpChart_fderiv_eq_inverseLeftJacobian_zero
    (eta : CosseratSO3Vector) :
    HasFDerivAt cosseratSO3PrincipalLogValueExpChart
      (ContinuousLinearMap.id ℝ CosseratSO3Vector)
      (0 : CosseratSO3Vector) ∧
    (ContinuousLinearMap.id ℝ CosseratSO3Vector) eta =
      cosseratSO3LeftJacobianInverseCandidate
        (0 : CosseratSO3Vector) eta := by
  constructor
  · exact cosseratSO3PrincipalLogValueExpChart_hasFDerivAt_zero
  · have hCandidate :
        cosseratSO3LeftJacobianInverseCandidate
          (0 : CosseratSO3Vector) eta = eta := by
      have h := (cosseratSO3LeftJacobianInverseCandidate_zero eta).1
      simpa [cosseratSO3LeftJacobian_zero] using h
    simp [hCandidate]

/-- In exponential coordinates on the full open principal ball, the
principal logarithm has identity derivative. This is consistent with the
world-left Jacobian at every angle, including zero: applying the inverse
left-Jacobian candidate to the forward left-Jacobian returns the input
direction. The nonzero-angle ambient tangent calculation is recorded
separately in
`cosseratSO3PrincipalLogMatrixExtension_fderiv_worldLeft_exp`; this
chart theorem also covers the identity point without asserting
differentiability of an arbitrary ambient extension there. -/
theorem cosseratSO3PrincipalLogValueExpChart_fderiv_comp_leftJacobian
    (v eta : CosseratSO3Vector)
    (hθπ : cosseratSO3Angle v < Real.pi) :
    HasFDerivAt cosseratSO3PrincipalLogValueExpChart
      (ContinuousLinearMap.id ℝ CosseratSO3Vector) v ∧
    (fderiv ℝ cosseratSO3PrincipalLogValueExpChart v) eta =
      cosseratSO3LeftJacobianInverseCandidate v
        (cosseratSO3LeftJacobian v eta) := by
  have hChart :=
    cosseratSO3PrincipalLogValueExpChart_hasFDerivAt v hθπ
  have hInverse :=
    (cosseratSO3LeftJacobianInverseCandidate_principal_twoSidedInverse
      v eta hθπ).2
  constructor
  · exact hChart
  · rw [hChart.fderiv]
    simpa using hInverse.symm

end PrincipalLogDifferential

end MorphoPhysics.Rods
