import MorphoPhysics.Solvers.RodPhase

noncomputable section

namespace MorphoPhysics.Solvers

open scoped MatrixOrder

/-- A finite block-diagonal assembly of positive-semidefinite strand
operators is positive semidefinite. -/
theorem blockDiagonal_posSemidef_of_forall_posSemidef
    {strand dof : Type*}
    [Fintype strand] [DecidableEq strand]
    [Fintype dof] [DecidableEq dof]
    (blocks : strand → Matrix dof dof ℝ)
    (hBlocks : ∀ s, (blocks s).PosSemidef) :
    (Matrix.blockDiagonal blocks).PosSemidef := by
  let roots : strand → Matrix dof dof ℝ := fun s => CFC.sqrt (blocks s)
  have hFactor :
      (Matrix.blockDiagonal roots).conjTranspose *
        Matrix.blockDiagonal roots = Matrix.blockDiagonal blocks := by
    rw [Matrix.blockDiagonal_conjTranspose, ← Matrix.blockDiagonal_mul]
    congr 1
    funext s
    have hSelfAdjoint : (roots s).conjTranspose = roots s := by
      exact (CFC.sqrt_nonneg (blocks s)).isSelfAdjoint.star_eq
    rw [hSelfAdjoint]
    exact CFC.sqrt_mul_sqrt_self (blocks s) (hBlocks s).nonneg
  rw [← hFactor]
  exact Matrix.posSemidef_conjTranspose_mul_self _

/-- The block-diagonal aggregate of independent positive-definite strand
phase Hessians is positive definite. This justifies solving the independent
strand systems in parallel without changing the exact-arithmetic SPD
property of the combined system. -/
theorem blockDiagonal_posDef_of_forall_posDef
    {strand dof : Type*}
    [Fintype strand] [DecidableEq strand]
    [Fintype dof] [DecidableEq dof]
    (blocks : strand → Matrix dof dof ℝ)
    (hBlocks : ∀ s, (blocks s).PosDef) :
    (Matrix.blockDiagonal blocks).PosDef := by
  have hSemidefinite :
      (Matrix.blockDiagonal blocks).PosSemidef :=
    blockDiagonal_posSemidef_of_forall_posSemidef
      blocks (fun s => (hBlocks s).posSemidef)
  have hDetPositive : 0 < (Matrix.blockDiagonal blocks).det := by
    rw [Matrix.det_blockDiagonal]
    exact Finset.prod_pos (fun s _ => (hBlocks s).det_pos)
  have hDetUnit : IsUnit (Matrix.blockDiagonal blocks).det :=
    isUnit_iff_ne_zero.mpr hDetPositive.ne'
  exact hSemidefinite.posDef_iff_isUnit.mpr
    ((Matrix.isUnit_iff_isUnit_det _).mpr hDetUnit)

/-- Applying the rest-state rod phase SPD condition independently to every
strand gives an SPD block-diagonal batch operator. -/
theorem rod_phase_batch_rest_hessian_posDef
    {strand dof : Type*}
    [Fintype strand] [DecidableEq strand]
    [Fintype dof] [DecidableEq dof]
    (phaseHessians : strand → Matrix dof dof ℝ)
    (hPhaseHessians : ∀ s, (phaseHessians s).PosDef) :
    (Matrix.blockDiagonal phaseHessians).PosDef :=
  blockDiagonal_posDef_of_forall_posDef phaseHessians hPhaseHessians

end MorphoPhysics.Solvers
