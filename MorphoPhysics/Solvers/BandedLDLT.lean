import Mathlib

namespace MorphoPhysics.Solvers

/-- If D is positive definite, then the congruence Fᴴ D F is positive
definite whenever the linear map induced by F is injective. A block-banded
LDLᵀ factorization has this form with F equal to the transpose of its unit
lower-triangular factor. -/
theorem ldl_congruence_posDef
    {n : Type*}
    [Fintype n] [DecidableEq n]
    (diagonalFactor factor : Matrix n n ℝ)
    (hDiagonal : diagonalFactor.PosDef)
    (hFactorInjective : Function.Injective factor.mulVec) :
    ((Matrix.conjTranspose factor) * diagonalFactor * factor).PosDef := by
  exact hDiagonal.conjTranspose_mul_mul_same hFactorInjective

/-- Under the exact-arithmetic LDLᵀ assumptions, a factorization with
positive-definite diagonal pivots reconstructs a positive-definite matrix.
The injectivity premise captures nonsingularity of the unit lower factor;
floating-point pivot checks are a separate implementation concern. -/
theorem ldl_reconstruction_posDef
    {n : Type*}
    [Fintype n] [DecidableEq n]
    (unitLowerTranspose diagonalFactor : Matrix n n ℝ)
    (hDiagonal : diagonalFactor.PosDef)
    (hLowerInjective : Function.Injective unitLowerTranspose.mulVec) :
    ((Matrix.conjTranspose unitLowerTranspose)
      * diagonalFactor * unitLowerTranspose).PosDef := by
  exact ldl_congruence_posDef
    diagonalFactor unitLowerTranspose hDiagonal hLowerInjective

end MorphoPhysics.Solvers
