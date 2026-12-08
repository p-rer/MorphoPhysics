import Mathlib

namespace MorphoPhysics.Solvers

/-- With a valid positive spectral interval, the affine map used by a
Chebyshev semi-iteration sends every eigenvalue into [-1, 1]. -/
theorem chebyshev_scaled_spectrum_bound
    {lower upper eigenvalue : ℝ}
    (hLower : 0 < lower)
    (hOrder : lower < upper)
    (hEigenLower : lower ≤ eigenvalue)
    (hEigenUpper : eigenvalue ≤ upper) :
    |((lower + upper) / 2 - eigenvalue) / ((upper - lower) / 2)| ≤ 1 := by
  have hRadius : 0 < (upper - lower) / 2 := by linarith
  rw [abs_le]
  constructor
  · apply (le_div_iff₀ hRadius).2
    linarith
  · apply (div_le_iff₀ hRadius).2
    linarith

/-- A positive weighted sum of two SPD operators remains SPD. This is the
exact-arithmetic condition used when combining independent SPD
preconditioner actions before applying a Krylov or polynomial solver. -/
theorem positiveWeightedCombination_posDef
    {ι : Type*} [Fintype ι] [DecidableEq ι]
    (first second : Matrix ι ι ℝ)
    (weightFirst weightSecond : ℝ)
    (hFirst : first.PosDef)
    (hSecond : second.PosDef)
    (hWeightFirst : 0 < weightFirst)
    (hWeightSecond : 0 < weightSecond) :
    (weightFirst • first + weightSecond • second).PosDef := by
  have hFirstScaled : (weightFirst • first).PosDef :=
    hFirst.smul hWeightFirst
  have hSecondScaled : (weightSecond • second).PosSemidef :=
    hSecond.posSemidef.smul hWeightSecond.le
  exact hFirstScaled.add_posSemidef hSecondScaled

end MorphoPhysics.Solvers
