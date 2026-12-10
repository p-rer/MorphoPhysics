import MorphoPhysics.Rods.CosseratConstitutiveEnergy

namespace MorphoPhysics.Rods

noncomputable section

/-- A physical Cosserat node configuration: world position and a 3x3
orientation matrix. Proper-rotation membership is a separate geometric
invariant and is not assumed by the support theorem. -/
structure CosseratNodeConfiguration where
  position : CosseratStrain3
  orientation : CosseratConstitutiveMatrix3

/-- Matrix transpose written explicitly for the three-dimensional
Cosserat kinematics. -/
def cosseratTranspose3
    (matrix : CosseratConstitutiveMatrix3) :
    CosseratConstitutiveMatrix3 :=
  fun i j => matrix j i

/-- Three-dimensional matrix multiplication. -/
def cosseratMatrixMultiply3
    (left right : CosseratConstitutiveMatrix3) :
    CosseratConstitutiveMatrix3 :=
  fun i j => ∑ k : Fin 3, left i k * right k j

/-- Three-dimensional matrix-vector multiplication. -/
def cosseratMatrixVectorMultiply3
    (matrix : CosseratConstitutiveMatrix3)
    (vector : CosseratStrain3) : CosseratStrain3 :=
  fun i => ∑ j : Fin 3, matrix i j * vector j

/-- Edge data for the explicit discrete Cosserat shear/stretch and
curvature/twist strain maps. The logarithm is supplied as a function;
its SO(3) domain, principal branch, and differential are separate
geometric obligations. -/
structure CosseratDiscreteEdgeKinematics where
  restLength : ℝ
  restShear : CosseratStrain3
  restRelativeRotation : CosseratConstitutiveMatrix3
  logSO3 : CosseratConstitutiveMatrix3 → CosseratStrain3
  shearStiffness : CosseratConstitutiveMatrix3
  curvatureStiffness : CosseratConstitutiveMatrix3

/-- Body-frame edge displacement Rᵢᵀ (xᵢ₊₁ - xᵢ). -/
def cosseratBodyEdgeVector
    (left right : CosseratNodeConfiguration) : CosseratStrain3 :=
  cosseratMatrixVectorMultiply3
    (cosseratTranspose3 left.orientation)
    (fun i => right.position i - left.position i)

/-- The explicit rest-subtracted shear/stretch strain
Rᵢᵀ (xᵢ₊₁ - xᵢ) / Lᵢ - gammaᵢ⁰. -/
def cosseratDiscreteShearStrain
    (edge : CosseratDiscreteEdgeKinematics)
    (left right : CosseratNodeConfiguration) : CosseratStrain3 :=
  let bodyEdge := cosseratBodyEdgeVector left right
  fun i => bodyEdge i / edge.restLength - edge.restShear i

/-- Relative edge rotation Rᵢᵀ Rᵢ₊₁ (Rᵢ⁰ᵀ Rᵢ₊₁⁰)ᵀ. -/
def cosseratRelativeEdgeRotation
    (edge : CosseratDiscreteEdgeKinematics)
    (left right : CosseratNodeConfiguration) :
    CosseratConstitutiveMatrix3 :=
  cosseratMatrixMultiply3
    (cosseratMatrixMultiply3
      (cosseratTranspose3 left.orientation)
      right.orientation)
    (cosseratTranspose3 edge.restRelativeRotation)

/-- The explicit curvature/twist strain
Log(Rᵢᵀ Rᵢ₊₁ (Rᵢ⁰ᵀ Rᵢ₊₁⁰)ᵀ) / Lᵢ. -/
def cosseratDiscreteCurvatureStrain
    (edge : CosseratDiscreteEdgeKinematics)
    (left right : CosseratNodeConfiguration) : CosseratStrain3 :=
  let relative := cosseratRelativeEdgeRotation edge left right
  let rotationVector := edge.logSO3 relative
  fun i => rotationVector i / edge.restLength

/-- The explicit discrete Cosserat edge energy
Lᵢ/2 (gammaᵀ Kₛ gamma + kappaᵀ Kᵦ kappa). -/
def cosseratDiscreteEdgeEnergy
    (edge : CosseratDiscreteEdgeKinematics)
    (left right : CosseratNodeConfiguration) : ℝ :=
  (edge.restLength / 2) *
    (cosseratQuadraticForm3 edge.shearStiffness
        (cosseratDiscreteShearStrain edge left right) +
      cosseratQuadraticForm3 edge.curvatureStiffness
        (cosseratDiscreteCurvatureStrain edge left right))

/-- Per-edge explicit kinematics and material data for a finite path. -/
abbrev CosseratDiscreteEdgeFamily (n : ℕ) :=
  Fin (n - 1) → CosseratDiscreteEdgeKinematics

/-- The endpoint-pair potential induced by the explicit Cosserat strain
maps. -/
def cosseratDiscretePathPotentials
    {n : ℕ}
    (edges : CosseratDiscreteEdgeFamily n) :
    Fin (n - 1) → CosseratNodeConfiguration →
      CosseratNodeConfiguration → ℝ :=
  fun edge left right => cosseratDiscreteEdgeEnergy
    (edges edge) left right

/-- The node-charted Hessian contribution of one edge using the explicit
discrete Cosserat strain maps. -/
def nodeChartedCosseratDiscreteEdgeHessian
    {n : ℕ}
    (charts : CosseratNodeChartFamily n CosseratNodeConfiguration)
    (edges : CosseratDiscreteEdgeFamily n)
    (x : CosseratRodBlockState n) (edge : Fin (n - 1)) :
    Matrix (Fin n × Fin 6) (Fin n × Fin 6) ℝ :=
  nodeChartedCosseratPathEdgeHessian
    charts (cosseratDiscretePathPotentials edges) x edge

/-- The explicit matrix-level Cosserat strain formulas remain endpoint-local
after composition with distinct node-indexed six-coordinate charts. -/
theorem nodeChartedCosseratDiscreteEdgeHessian_edgeSupported
    {n : ℕ}
    (charts : CosseratNodeChartFamily n CosseratNodeConfiguration)
    (edges : CosseratDiscreteEdgeFamily n)
    (x : CosseratRodBlockState n) (edge : Fin (n - 1)) :
    BlockEdgeSupported edge
      (nodeChartedCosseratDiscreteEdgeHessian charts edges x edge) := by
  exact nodeChartedCosseratPathEdgeHessian_edgeSupported
    charts (cosseratDiscretePathPotentials edges) x edge

/-- The explicit edge potentials after applying the node-specific local
charts at the two path endpoints. -/
def nodeChartedCosseratDiscretePathPotentials
    {n : ℕ}
    (charts : CosseratNodeChartFamily n CosseratNodeConfiguration)
    (edges : CosseratDiscreteEdgeFamily n) :
    Fin (n - 1) → (Fin 6 → ℝ) → (Fin 6 → ℝ) → ℝ :=
  fun edge left right => cosseratDiscreteEdgeEnergy (edges edge)
    (charts (pathEdgeSource edge) left)
    (charts (pathEdgeTarget edge) right)

/-- The assembled Hessian of the explicit node-charted discrete Cosserat
edge energies. -/
def nodeChartedCosseratDiscretePathHessianSum
    {n : ℕ}
    (charts : CosseratNodeChartFamily n CosseratNodeConfiguration)
    (edges : CosseratDiscreteEdgeFamily n)
    (x : CosseratRodBlockState n) :
    Matrix (Fin n × Fin 6) (Fin n × Fin 6) ℝ :=
  blockPathEdgeHessianSum
    (nodeChartedCosseratDiscretePathPotentials charts edges) x

/-- The assembled Hessian of the explicit discrete Cosserat edge energies
has the block-tridiagonal path stencil under node-indexed charts. -/
theorem nodeChartedCosseratDiscretePathHessian_pathBanded
    {n : ℕ}
    (charts : CosseratNodeChartFamily n CosseratNodeConfiguration)
    (edges : CosseratDiscreteEdgeFamily n)
    (x : CosseratRodBlockState n) :
    BlockPathBanded
      (nodeChartedCosseratDiscretePathHessianSum charts edges x) := by
  exact blockPathEdgeHessianSum_pathBanded
    (nodeChartedCosseratDiscretePathPotentials charts edges) x


/-- The total node-charted discrete Cosserat constitutive energy, assembled
as the finite sum of its endpoint-local edge energies. -/
def nodeChartedCosseratDiscretePathEnergySum
    {n : ℕ}
    (charts : CosseratNodeChartFamily n CosseratNodeConfiguration)
    (edges : CosseratDiscreteEdgeFamily n) :
    CosseratRodBlockState n → ℝ :=
  blockPathEdgeEnergySum
    (nodeChartedCosseratDiscretePathPotentials charts edges)

/-- Under explicit termwise differentiability assumptions, the mixed
derivative of the total node-charted Cosserat constitutive energy equals the
corresponding entry of the assembled edge Hessian. -/
theorem nodeChartedCosseratDiscretePathEnergySum_hessian_eq_assembled
    {n : ℕ}
    (charts : CosseratNodeChartFamily n CosseratNodeConfiguration)
    (edges : CosseratDiscreteEdgeFamily n)
    (x : CosseratRodBlockState n)
    (i j : Fin n) (componentI componentJ : Fin 6)
    (hInner : ∀ (s : ℝ) (edge : Fin (n - 1)),
      DifferentiableAt ℝ
        (fun t => blockPathEdgeEnergyTerm
          (nodeChartedCosseratDiscretePathPotentials charts edges) edge
          (blockCoordinateUpdate
            (blockCoordinateUpdate x j componentJ s)
            i componentI t))
        (blockCoordinateUpdate x j componentJ s i componentI))
    (hOuter : ∀ edge : Fin (n - 1),
      DifferentiableAt ℝ
        (fun s => firstBlockCoordinateDerivative
          (blockPathEdgeEnergyTerm
            (nodeChartedCosseratDiscretePathPotentials charts edges) edge)
          (blockCoordinateUpdate x j componentJ s) i componentI)
        (x j componentJ)) :
    mixedBlockCoordinateDerivative
      (nodeChartedCosseratDiscretePathEnergySum charts edges) x
      i componentI j componentJ =
    nodeChartedCosseratDiscretePathHessianSum charts edges x
      (i, componentI) (j, componentJ) := by
  exact blockPathEdgeEnergySum_hessian_eq_blockPathEdgeHessianSum
    (nodeChartedCosseratDiscretePathPotentials charts edges)
    x i componentI j componentJ hInner hOuter

end

end MorphoPhysics.Rods
