import Mathlib

namespace MorphoPhysics.Solvers

/-- The Galerkin coarse matrix is positive definite when the fine operator
is positive definite and the prolongation has full column rank. -/
theorem galerkin_coarse_matrix_posDef
    {n m : Type*}
    [Fintype n] [DecidableEq n]
    [Fintype m] [DecidableEq m]
    (fineOperator : Matrix n n ℝ)
    (prolongation : Matrix n m ℝ)
    (hFine : fineOperator.PosDef)
    (hInjective : Function.Injective prolongation.mulVec) :
    ((Matrix.conjTranspose prolongation) * fineOperator * prolongation).PosDef := by
  exact hFine.conjTranspose_mul_mul_same hInjective

/-- A Galerkin coarse correction is positive semidefinite. -/
theorem galerkin_coarse_correction_posSemidef
    {n m : Type*}
    [Fintype n] [DecidableEq n]
    [Fintype m] [DecidableEq m]
    (coarseOperator : Matrix m m ℝ)
    (prolongation : Matrix n m ℝ)
    (hCoarse : coarseOperator.PosDef) :
    (prolongation * coarseOperator⁻¹ * (Matrix.conjTranspose prolongation)).PosSemidef := by
  exact hCoarse.inv.posSemidef.mul_mul_conjTranspose_same prolongation

/-- The additive two-level preconditioner formed from an SPD local action
and an exact Galerkin coarse correction is SPD. This is the exact-arithmetic
admissibility condition for PCG. -/
theorem twoLevel_additive_preconditioner_posDef
    {n m : Type*}
    [Fintype n] [DecidableEq n]
    [Fintype m] [DecidableEq m]
    (fineOperator localInverse : Matrix n n ℝ)
    (prolongation : Matrix n m ℝ)
    (hFine : fineOperator.PosDef)
    (hLocal : localInverse.PosDef)
    (hInjective : Function.Injective prolongation.mulVec) :
    (localInverse
      + prolongation
        * ((Matrix.conjTranspose prolongation) * fineOperator * prolongation)⁻¹
        * (Matrix.conjTranspose prolongation)).PosDef := by
  have hCoarse :
      ((Matrix.conjTranspose prolongation) * fineOperator * prolongation).PosDef :=
    galerkin_coarse_matrix_posDef fineOperator prolongation hFine hInjective
  exact hLocal.add_posSemidef
    (galerkin_coarse_correction_posSemidef
      ((Matrix.conjTranspose prolongation) * fineOperator * prolongation)
      prolongation hCoarse)


/-- Prolonging any positive-semidefinite coarse inverse action produces a
positive-semidefinite fine-space correction. -/
theorem prolonged_coarse_action_posSemidef
    {n m : Type*}
    [Fintype n] [DecidableEq n]
    [Fintype m] [DecidableEq m]
    (coarseInverse : Matrix m m ℝ)
    (prolongation : Matrix n m ℝ)
    (hCoarse : coarseInverse.PosSemidef) :
    (prolongation * coarseInverse * (Matrix.conjTranspose prolongation)).PosSemidef := by
  exact hCoarse.mul_mul_conjTranspose_same prolongation

/-- Adding any finite family of positive-semidefinite coarse corrections to
an SPD local inverse action preserves positive definiteness. This is the
admissibility lemma for additive multilevel PCG preconditioners. -/
theorem additive_multilevel_preconditioner_posDef
    {n ι : Type*}
    [Fintype n] [DecidableEq n]
    [Fintype ι]
    (localInverse : Matrix n n ℝ)
    (coarseCorrections : ι → Matrix n n ℝ)
    (hLocal : localInverse.PosDef)
    (hCoarse : ∀ level, (coarseCorrections level).PosSemidef) :
    (localInverse + ∑ level, coarseCorrections level).PosDef := by
  have hSum :
      (∑ level, coarseCorrections level).PosSemidef :=
    Matrix.posSemidef_sum Finset.univ (fun level _ => hCoarse level)
  exact hLocal.add_posSemidef hSum


/-- Nonnegative scalar weights preserve the positive-semidefinite property
of every coarse correction, so a weighted additive hierarchy remains SPD
when combined with an SPD fine-level action. -/
theorem weighted_additive_multilevel_preconditioner_posDef
    {n ι : Type*}
    [Fintype n] [DecidableEq n]
    [Fintype ι]
    (localInverse : Matrix n n ℝ)
    (coarseCorrections : ι → Matrix n n ℝ)
    (weights : ι → ℝ)
    (hLocal : localInverse.PosDef)
    (hCoarse : ∀ level, (coarseCorrections level).PosSemidef)
    (hWeights : ∀ level, 0 ≤ weights level) :
    (localInverse + ∑ level, weights level • coarseCorrections level).PosDef := by
  have hSum :
      (∑ level, weights level • coarseCorrections level).PosSemidef :=
    Matrix.posSemidef_sum Finset.univ
      (fun level _ => (hCoarse level).smul (hWeights level))
  exact hLocal.add_posSemidef hSum

end MorphoPhysics.Solvers
