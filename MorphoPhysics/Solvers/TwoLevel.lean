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
    (prolongationᴴ * fineOperator * prolongation).PosDef := by
  exact hFine.conjTranspose_mul_mul_same hInjective

/-- A Galerkin coarse correction is positive semidefinite. -/
theorem galerkin_coarse_correction_posSemidef
    {n m : Type*}
    [Fintype n] [DecidableEq n]
    [Fintype m] [DecidableEq m]
    (coarseOperator : Matrix m m ℝ)
    (prolongation : Matrix n m ℝ)
    (hCoarse : coarseOperator.PosDef) :
    (prolongation * coarseOperator⁻¹ * prolongationᴴ).PosSemidef := by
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
        * (prolongationᴴ * fineOperator * prolongation)⁻¹
        * prolongationᴴ).PosDef := by
  have hCoarse :
      (prolongationᴴ * fineOperator * prolongation).PosDef :=
    galerkin_coarse_matrix_posDef fineOperator prolongation hFine hInjective
  exact hLocal.add_posSemidef
    (galerkin_coarse_correction_posSemidef
      (prolongationᴴ * fineOperator * prolongation)
      prolongation hCoarse)

end MorphoPhysics.Solvers
