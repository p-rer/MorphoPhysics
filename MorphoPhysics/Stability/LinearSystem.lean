import Mathlib

namespace MorphoPhysics.Stability

/-- The coefficient matrix of an implicit-Euler step is positive definite
when the mass matrix is positive definite and the damping and stiffness
matrices are positive semidefinite. -/
theorem implicitEuler_matrix_posDef
    {ι : Type*} [Fintype ι] [DecidableEq ι]
    (mass damping stiffness : Matrix ι ι ℝ)
    (dt : ℝ)
    (hMass : mass.PosDef)
    (hDamping : damping.PosSemidef)
    (hStiffness : stiffness.PosSemidef)
    (hDt : 0 < dt) :
    (mass + dt • damping + dt ^ 2 • stiffness).PosDef := by
  have hDampingScaled : (dt • damping).PosSemidef :=
    hDamping.smul hDt.le
  have hStiffnessScaled : (dt ^ 2 • stiffness).PosSemidef :=
    hStiffness.smul (sq_nonneg dt)
  exact (hMass.add_posSemidef hDampingScaled).add_posSemidef hStiffnessScaled

/-- The linear system matrix for the implicit-Euler step is invertible under
the same assumptions. -/
theorem implicitEuler_matrix_isUnit
    {ι : Type*} [Fintype ι] [DecidableEq ι]
    (mass damping stiffness : Matrix ι ι ℝ)
    (dt : ℝ)
    (hMass : mass.PosDef)
    (hDamping : damping.PosSemidef)
    (hStiffness : stiffness.PosSemidef)
    (hDt : 0 < dt) :
    IsUnit (mass + dt • damping + dt ^ 2 • stiffness) := by
  exact (implicitEuler_matrix_posDef mass damping stiffness dt
    hMass hDamping hStiffness hDt).isUnit

end MorphoPhysics.Stability
