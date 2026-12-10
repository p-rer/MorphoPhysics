import MorphoPhysics.Rods.CosseratStrainMaps
import Mathlib.LinearAlgebra.UnitaryGroup

namespace MorphoPhysics.Rods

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
  value : (rotation : CosseratSO3) → principalDomain rotation →
    CosseratSO3Vector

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

end

end MorphoPhysics.Rods
