import MorphoPhysics.Solvers.BandedLDLT

namespace MorphoPhysics.Solvers

/-- At a rest configuration, a bending Hessian assembled as Jᵀ B J is
positive semidefinite when the material bending metric B is positive
semidefinite. -/
theorem rod_rest_bending_hessian_posSemidef
    {n q : Type*}
    [Fintype n] [DecidableEq n]
    [Fintype q] [DecidableEq q]
    (bendingMetric : Matrix q q ℝ)
    (bendingJacobian : Matrix q n ℝ)
    (hBendingMetric : bendingMetric.PosSemidef) :
    ((Matrix.conjTranspose bendingJacobian)
      * bendingMetric * bendingJacobian).PosSemidef := by
  exact hBendingMetric.conjTranspose_mul_mul_same bendingJacobian

/-- For anchored absolute material-phase coordinates, the torsional
difference operator is injective. A positive torsional metric therefore
produces an SPD torsional Hessian. Adding the PSD rest-state bending Hessian
preserves positive definiteness. This is the exact-arithmetic SPD condition
for the tridiagonal rest-state phase Newton system. -/
theorem rod_rest_material_phase_hessian_posDef
    {n q : Type*}
    [Fintype n] [DecidableEq n]
    [Fintype q] [DecidableEq q]
    (torsionalMetric differenceOperator : Matrix n n ℝ)
    (bendingMetric : Matrix q q ℝ)
    (bendingJacobian : Matrix q n ℝ)
    (hTorsionalMetric : torsionalMetric.PosDef)
    (hDifferenceInjective : Function.Injective differenceOperator.mulVec)
    (hBendingMetric : bendingMetric.PosSemidef) :
    ((Matrix.conjTranspose differenceOperator)
        * torsionalMetric * differenceOperator
      + (Matrix.conjTranspose bendingJacobian)
        * bendingMetric * bendingJacobian).PosDef := by
  have hTorsional :
      ((Matrix.conjTranspose differenceOperator)
        * torsionalMetric * differenceOperator).PosDef :=
    ldl_congruence_posDef
      torsionalMetric differenceOperator
      hTorsionalMetric hDifferenceInjective
  have hBending :
      ((Matrix.conjTranspose bendingJacobian)
        * bendingMetric * bendingJacobian).PosSemidef :=
    rod_rest_bending_hessian_posSemidef
      bendingMetric bendingJacobian hBendingMetric
  exact hTorsional.add_posSemidef hBending

end MorphoPhysics.Solvers
