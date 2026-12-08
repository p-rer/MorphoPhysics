import Mathlib

namespace MorphoPhysics.Stability

noncomputable section

/-- Mechanical energy of a one-dimensional damped linear oscillator. -/
def oscillatorEnergy (mass stiffness position velocity : ℝ) : ℝ :=
  (mass * velocity ^ 2 + stiffness * position ^ 2) / 2

/-- The closed-form velocity update for one implicit-Euler step. -/
def implicitEulerVelocity (mass damping stiffness dt position velocity : ℝ) : ℝ :=
  (mass * velocity - dt * stiffness * position) /
    (mass + dt * damping + dt ^ 2 * stiffness)

/-- The denominator is strictly positive for positive mass and timestep,
with non-negative damping and stiffness. -/
theorem implicitEuler_denominator_pos
    {mass damping stiffness dt : ℝ}
    (hMass : 0 < mass)
    (hDamping : 0 ≤ damping)
    (hStiffness : 0 ≤ stiffness)
    (hDt : 0 < dt) :
    0 < mass + dt * damping + dt ^ 2 * stiffness := by
  positivity

/-- The closed-form update satisfies the implicit-Euler momentum equation. -/
theorem implicitEulerVelocity_satisfies
    {mass damping stiffness dt position velocity : ℝ}
    (hMass : 0 < mass)
    (hDamping : 0 ≤ damping)
    (hStiffness : 0 ≤ stiffness)
    (hDt : 0 < dt) :
    mass * (implicitEulerVelocity mass damping stiffness dt position velocity - velocity)
      + dt * damping * implicitEulerVelocity mass damping stiffness dt position velocity
      + dt * stiffness *
        (position + dt * implicitEulerVelocity mass damping stiffness dt position velocity) = 0 := by
  have hDenominator :
      mass + dt * damping + dt ^ 2 * stiffness ≠ 0 :=
    ne_of_gt (implicitEuler_denominator_pos hMass hDamping hStiffness hDt)
  unfold implicitEulerVelocity
  field_simp [hDenominator]
  ring

/-- An exact implicit-Euler step for a damped linear oscillator cannot
increase its mechanical energy when mass and timestep are positive and
damping and stiffness are non-negative. -/
theorem implicitEuler_energy_nonincreasing
    {mass damping stiffness dt position velocity nextPosition nextVelocity : ℝ}
    (hMass : 0 < mass)
    (hDamping : 0 ≤ damping)
    (hStiffness : 0 ≤ stiffness)
    (hDt : 0 < dt)
    (hPosition : nextPosition = position + dt * nextVelocity)
    (hMomentum :
      mass * (nextVelocity - velocity)
        + dt * damping * nextVelocity
        + dt * stiffness * nextPosition = 0) :
    oscillatorEnergy mass stiffness nextPosition nextVelocity
      ≤ oscillatorEnergy mass stiffness position velocity := by
  have hPositionDelta : nextPosition - position = dt * nextVelocity := by
    linarith
  have hWork :
      (mass * (nextVelocity - velocity)
        + dt * damping * nextVelocity
        + dt * stiffness * nextPosition) * nextVelocity = 0 := by
    simpa using congrArg (fun value : ℝ => value * nextVelocity) hMomentum
  have hPotentialWork :
      stiffness * nextPosition * (nextPosition - position)
        = stiffness * nextPosition * (dt * nextVelocity) := by
    exact congrArg (fun displacement : ℝ => stiffness * nextPosition * displacement) hPositionDelta
  have hEnergyIdentity :
      oscillatorEnergy mass stiffness nextPosition nextVelocity
        - oscillatorEnergy mass stiffness position velocity
        = -(dt * damping * nextVelocity ^ 2)
          - (mass * (nextVelocity - velocity) ^ 2) / 2
          - (stiffness * (nextPosition - position) ^ 2) / 2 := by
    simp [oscillatorEnergy]
    nlinarith [hWork, hPositionDelta, hPotentialWork]
  have hDamping :
      0 ≤ dt * damping * nextVelocity ^ 2 :=
    mul_nonneg (mul_nonneg hDt.le hDamping) (sq_nonneg nextVelocity)
  have hInertia :
      0 ≤ mass * (nextVelocity - velocity) ^ 2 :=
    mul_nonneg hMass.le (sq_nonneg (nextVelocity - velocity))
  have hElastic :
      0 ≤ stiffness * (nextPosition - position) ^ 2 :=
    mul_nonneg hStiffness (sq_nonneg (nextPosition - position))
  have hEnergyDrop :
      oscillatorEnergy mass stiffness nextPosition nextVelocity
        - oscillatorEnergy mass stiffness position velocity ≤ 0 := by
    rw [hEnergyIdentity]
    nlinarith [hDamping, hInertia, hElastic]
  linarith

/-- The explicit state produced by the closed-form implicit-Euler update
satisfies the one-step energy inequality. -/
theorem implicitEuler_step_energy_nonincreasing
    {mass damping stiffness dt position velocity : ℝ}
    (hMass : 0 < mass)
    (hDamping : 0 ≤ damping)
    (hStiffness : 0 ≤ stiffness)
    (hDt : 0 < dt) :
    oscillatorEnergy mass stiffness
        (position + dt * implicitEulerVelocity mass damping stiffness dt position velocity)
        (implicitEulerVelocity mass damping stiffness dt position velocity)
      ≤ oscillatorEnergy mass stiffness position velocity := by
  apply implicitEuler_energy_nonincreasing hMass hDamping hStiffness hDt rfl
  exact implicitEulerVelocity_satisfies hMass hDamping hStiffness hDt

end

end MorphoPhysics.Stability
