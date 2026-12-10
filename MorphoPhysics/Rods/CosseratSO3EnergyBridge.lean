import MorphoPhysics.Rods.CosseratSO3Geometry

namespace MorphoPhysics.Rods

open scoped Matrix

noncomputable section

/-- Forget the proof-carrying SO(3) subtype while retaining its matrix
representation for the existing explicit Cosserat strain-map interface. -/
def cosseratSO3NodeConfigurationToMatrix
    (configuration : CosseratSO3NodeConfiguration) :
    CosseratNodeConfiguration where
  position := configuration.position
  orientation := configuration.orientation.val

/-- A family of six-coordinate matrix-valued charts obtained by mapping
each node's SO(3)-valued left-retraction chart into the matrix configuration
type consumed by the explicit discrete Cosserat strain maps. -/
def cosseratSO3NodeChartFamily
    {n : ℕ}
    (retractions : Fin n → CosseratSO3Retraction)
    (bases : Fin n → CosseratSO3NodeConfiguration) :
    CosseratNodeChartFamily n CosseratNodeConfiguration :=
  fun node coordinates =>
    cosseratSO3NodeConfigurationToMatrix
      (cosseratSO3NodeChart (retractions node) (bases node) coordinates)

/-- The matrix-valued bridge chart agrees with the base matrix
configuration at zero local coordinates. -/
theorem cosseratSO3NodeChartFamily_zero
    {n : ℕ}
    (retractions : Fin n → CosseratSO3Retraction)
    (bases : Fin n → CosseratSO3NodeConfiguration)
    (node : Fin n) :
    cosseratSO3NodeChartFamily retractions bases node 0 =
      cosseratSO3NodeConfigurationToMatrix (bases node) := by
  simp [cosseratSO3NodeChartFamily,
    cosseratSO3NodeConfigurationToMatrix,
    cosseratSO3NodeChart_zero]

/-- Explicit discrete Cosserat edge Hessians retain endpoint support when
their endpoint configurations are produced by node-specific SO(3)-valued
left-retraction charts. The edge strain maps and constitutive formula are
the existing matrix-level definitions; the chart output is constrained to
proper rotations before the representation is forgotten. -/
theorem cosseratSO3ChartedDiscreteEdgeHessian_edgeSupported
    {n : ℕ}
    (retractions : Fin n → CosseratSO3Retraction)
    (bases : Fin n → CosseratSO3NodeConfiguration)
    (edges : CosseratDiscreteEdgeFamily n)
    (x : CosseratRodBlockState n) (edge : Fin (n - 1)) :
    BlockEdgeSupported edge
      (nodeChartedCosseratDiscreteEdgeHessian
        (cosseratSO3NodeChartFamily retractions bases) edges x edge) := by
  exact nodeChartedCosseratDiscreteEdgeHessian_edgeSupported
    (cosseratSO3NodeChartFamily retractions bases) edges x edge

/-- The assembled explicit discrete Cosserat Hessian is block-tridiagonal
under the SO(3)-valued node charts. This theorem transfers the already
proved path assembly result through the chart-to-matrix bridge. -/
theorem cosseratSO3ChartedDiscretePathHessian_pathBanded
    {n : ℕ}
    (retractions : Fin n → CosseratSO3Retraction)
    (bases : Fin n → CosseratSO3NodeConfiguration)
    (edges : CosseratDiscreteEdgeFamily n)
    (x : CosseratRodBlockState n) :
    BlockPathBanded
      (nodeChartedCosseratDiscretePathHessianSum
        (cosseratSO3NodeChartFamily retractions bases) edges x) := by
  exact nodeChartedCosseratDiscretePathHessian_pathBanded
    (cosseratSO3NodeChartFamily retractions bases) edges x

/-- Node-indexed chart family using the concrete matrix-exponential
retraction at every node. This is the standard SO(3) chart family for the
explicit discrete Cosserat energy bridge. -/
def cosseratSO3ExponentialNodeChartFamily
    {n : ℕ}
    (bases : Fin n → CosseratSO3NodeConfiguration) :
    CosseratNodeChartFamily n CosseratNodeConfiguration :=
  cosseratSO3NodeChartFamily
    (fun _ => cosseratSO3ExponentialRetraction) bases

/-- The concrete exponential chart has the expected base configuration at
zero local coordinates. -/
theorem cosseratSO3ExponentialNodeChartFamily_zero
    {n : ℕ}
    (bases : Fin n → CosseratSO3NodeConfiguration)
    (node : Fin n) :
    cosseratSO3ExponentialNodeChartFamily bases node 0 =
      cosseratSO3NodeConfigurationToMatrix (bases node) :=
  cosseratSO3NodeChartFamily_zero
    (fun _ => cosseratSO3ExponentialRetraction) bases node

/-- Explicit discrete Cosserat edge Hessians have endpoint support under
the concrete matrix-exponential SO(3) charts. -/
theorem cosseratSO3ExponentialChartedDiscreteEdgeHessian_edgeSupported
    {n : ℕ}
    (bases : Fin n → CosseratSO3NodeConfiguration)
    (edges : CosseratDiscreteEdgeFamily n)
    (x : CosseratRodBlockState n) (edge : Fin (n - 1)) :
    BlockEdgeSupported edge
      (nodeChartedCosseratDiscreteEdgeHessian
        (cosseratSO3ExponentialNodeChartFamily bases) edges x edge) :=
  cosseratSO3ChartedDiscreteEdgeHessian_edgeSupported
    (fun _ => cosseratSO3ExponentialRetraction) bases edges x edge

/-- The assembled explicit discrete Cosserat Hessian is block-tridiagonal
under the concrete matrix-exponential SO(3) charts. -/
theorem cosseratSO3ExponentialChartedDiscretePathHessian_pathBanded
    {n : ℕ}
    (bases : Fin n → CosseratSO3NodeConfiguration)
    (edges : CosseratDiscreteEdgeFamily n)
    (x : CosseratRodBlockState n) :
    BlockPathBanded
      (nodeChartedCosseratDiscretePathHessianSum
        (cosseratSO3ExponentialNodeChartFamily bases) edges x) :=
  cosseratSO3ChartedDiscretePathHessian_pathBanded
    (fun _ => cosseratSO3ExponentialRetraction) bases edges x

/-- SO(3)-typed edge kinematics. The rest-relative frame and principal-log
domain are proof-carrying SO(3) objects; the matrix adapter below exists only
to reuse the established explicit strain-map and energy definitions. -/
structure CosseratSO3DiscreteEdgeKinematics where
  restLength : ℝ
  restShear : CosseratStrain3
  restRelativeRotation : CosseratSO3
  logarithm : CosseratSO3PrincipalLog
  shearStiffness : CosseratConstitutiveMatrix3
  curvatureStiffness : CosseratConstitutiveMatrix3

/-- Adapt SO(3)-typed edge data to the existing matrix-level edge interface.
The logarithm adapter agrees with the principal value on its declared open
domain and is totalized elsewhere solely for the legacy total function type. -/
def CosseratSO3DiscreteEdgeKinematics.toMatrix
    (edge : CosseratSO3DiscreteEdgeKinematics) :
    CosseratDiscreteEdgeKinematics where
  restLength := edge.restLength
  restShear := edge.restShear
  restRelativeRotation := edge.restRelativeRotation.val
  logSO3 := edge.logarithm.matrixExtension
  shearStiffness := edge.shearStiffness
  curvatureStiffness := edge.curvatureStiffness

/-- On an admissible SO(3) rotation, the matrix-level edge adapter returns
the proof-carrying principal logarithm, not the off-domain extension. -/
theorem CosseratSO3DiscreteEdgeKinematics.toMatrix_logSO3_eq_value
    (edge : CosseratSO3DiscreteEdgeKinematics)
    (rotation : CosseratSO3)
    (hDomain : edge.logarithm.principalDomain rotation) :
    edge.toMatrix.logSO3 rotation.val =
      edge.logarithm.value rotation hDomain :=
  edge.logarithm.matrixExtension_eq_value
    rotation.val rotation.property hDomain

/-- A finite family of SO(3)-typed edge models. -/
abbrev CosseratSO3DiscreteEdgeFamily (n : ℕ) :=
  Fin (n - 1) → CosseratSO3DiscreteEdgeKinematics

/-- Convert a finite SO(3)-typed edge family to the established matrix
energy interface without erasing the typed logarithm domain from the
source model. -/
def cosseratSO3DiscreteEdgeFamilyToMatrix
    {n : ℕ} (edges : CosseratSO3DiscreteEdgeFamily n) :
    CosseratDiscreteEdgeFamily n :=
  fun edge => (edges edge).toMatrix

/-- The concrete exponential chart retains the structural path-banded
Hessian theorem for SO(3)-typed edge data. -/
theorem cosseratSO3TypedExponentialChartedPathHessian_pathBanded
    {n : ℕ}
    (bases : Fin n → CosseratSO3NodeConfiguration)
    (edges : CosseratSO3DiscreteEdgeFamily n)
    (x : CosseratRodBlockState n) :
    BlockPathBanded
      (nodeChartedCosseratDiscretePathHessianSum
        (cosseratSO3ExponentialNodeChartFamily bases)
        (cosseratSO3DiscreteEdgeFamilyToMatrix edges) x) :=
  cosseratSO3ExponentialChartedDiscretePathHessian_pathBanded
    bases (cosseratSO3DiscreteEdgeFamilyToMatrix edges) x

/-- The explicit transpose helper is the ordinary matrix transpose. -/
theorem cosseratTranspose3_eq_matrixTranspose
    (matrix : CosseratConstitutiveMatrix3) :
    cosseratTranspose3 matrix = matrixᵀ := by
  ext i j
  rfl

/-- The explicit multiplication helper is ordinary matrix multiplication. -/
theorem cosseratMatrixMultiply3_eq_matrixMul
    (left right : CosseratConstitutiveMatrix3) :
    cosseratMatrixMultiply3 left right = left * right := by
  ext i j
  simp [cosseratMatrixMultiply3, Matrix.mul_apply]

/-- Inversion in the proof-carrying SO(3) subtype is matrix transpose. -/
theorem cosseratSO3_inv_val_transpose
    (rotation : CosseratSO3) :
    (rotation⁻¹).val = rotation.valᵀ := by
  change star rotation.val = rotation.valᵀ
  simp [Matrix.star_eq_conjTranspose]

/-- The group-level relative rotation and the explicit matrix-level
relative-rotation formula have exactly the same matrix representation. -/
theorem cosseratSO3RelativeEdgeRotation_matrix_eq
    (left right restRelative : CosseratSO3) :
    cosseratMatrixMultiply3
        (cosseratMatrixMultiply3
          (cosseratTranspose3 left.val) right.val)
        (cosseratTranspose3 restRelative.val) =
      (cosseratSO3RelativeEdgeRotation left right restRelative).val := by
  rw [cosseratMatrixMultiply3_eq_matrixMul,
    cosseratMatrixMultiply3_eq_matrixMul,
    cosseratTranspose3_eq_matrixTranspose,
    cosseratTranspose3_eq_matrixTranspose]
  change left.valᵀ * right.val * restRelative.valᵀ =
    ((left⁻¹).val * right.val) * (restRelative⁻¹).val
  rw [cosseratSO3_inv_val_transpose left,
    cosseratSO3_inv_val_transpose restRelative]
  rfl

/-- The legacy matrix-level relative-rotation expression for SO(3)-typed
nodes and rest data is exactly the value of the typed group expression. -/
theorem CosseratSO3DiscreteEdgeKinematics.relativeMatrix_eq_group
    (edge : CosseratSO3DiscreteEdgeKinematics)
    (left right : CosseratSO3NodeConfiguration) :
    cosseratRelativeEdgeRotation edge.toMatrix
        (cosseratSO3NodeConfigurationToMatrix left)
        (cosseratSO3NodeConfigurationToMatrix right) =
      (cosseratSO3RelativeEdgeRotation left.orientation right.orientation
        edge.restRelativeRotation).val := by
  simpa [cosseratRelativeEdgeRotation,
    CosseratSO3DiscreteEdgeKinematics.toMatrix,
    cosseratSO3NodeConfigurationToMatrix] using
      cosseratSO3RelativeEdgeRotation_matrix_eq
        left.orientation right.orientation edge.restRelativeRotation

/-- The explicit matrix-level relative rotation is always in SO(3) when
its node frames and rest-relative frame are proof-carrying SO(3) elements. -/
theorem CosseratSO3DiscreteEdgeKinematics.relativeMatrix_mem_SO3
    (edge : CosseratSO3DiscreteEdgeKinematics)
    (left right : CosseratSO3NodeConfiguration) :
    cosseratRelativeEdgeRotation edge.toMatrix
        (cosseratSO3NodeConfigurationToMatrix left)
        (cosseratSO3NodeConfigurationToMatrix right) ∈
      Matrix.specialOrthogonalGroup (Fin 3) ℝ := by
  rw [edge.relativeMatrix_eq_group left right]
  exact (cosseratSO3RelativeEdgeRotation left.orientation right.orientation
    edge.restRelativeRotation).property

/-- On the principal-log domain, the legacy explicit curvature strain is
exactly the typed SO(3) curvature strain, with no off-domain fallback. -/
theorem CosseratSO3DiscreteEdgeKinematics.curvatureStrain_eq_typed
    (edge : CosseratSO3DiscreteEdgeKinematics)
    (left right : CosseratSO3NodeConfiguration)
    (hDomain : edge.logarithm.principalDomain
      (cosseratSO3RelativeEdgeRotation left.orientation right.orientation
        edge.restRelativeRotation)) :
    cosseratDiscreteCurvatureStrain edge.toMatrix
        (cosseratSO3NodeConfigurationToMatrix left)
        (cosseratSO3NodeConfigurationToMatrix right) =
      cosseratSO3CurvatureStrain edge.logarithm left.orientation
        right.orientation edge.restRelativeRotation hDomain edge.restLength := by
  funext i
  simp only [cosseratDiscreteCurvatureStrain, cosseratSO3CurvatureStrain]
  rw [edge.relativeMatrix_eq_group left right]
  rw [edge.toMatrix_logSO3_eq_value
    (cosseratSO3RelativeEdgeRotation left.orientation right.orientation
      edge.restRelativeRotation) hDomain]
  simp [CosseratSO3DiscreteEdgeKinematics.toMatrix]

end

end MorphoPhysics.Rods
