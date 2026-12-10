import MorphoPhysics.Rods.BlockLocalCharts

namespace MorphoPhysics.Rods

noncomputable section

/-- Three-component strain vector used by the discrete Cosserat edge model. -/
abbrev CosseratStrain3 := Fin 3 → ℝ

/-- A symmetric or nonsymmetric 3x3 constitutive matrix. Symmetry and
positive definiteness are deliberately separate material assumptions. -/
abbrev CosseratConstitutiveMatrix3 := Matrix (Fin 3) (Fin 3) ℝ

/-- Quadratic constitutive form vᵀ K v for a three-component strain. -/
def cosseratQuadraticForm3
    (stiffness : CosseratConstitutiveMatrix3)
    (strain : CosseratStrain3) : ℝ :=
  ∑ i : Fin 3, strain i * ∑ j : Fin 3, stiffness i j * strain j

/-- One discrete Cosserat edge constitutive model. The strain maps may
encode the rest-subtracted shear/stretch and curvature/twist strains,
including the SO(3) logarithm, but depend only on the two endpoint node
configurations by type. -/
structure CosseratEdgeConstitutiveEnergy (Node : Type*) where
  restLength : ℝ
  shearStrain : Node → Node → CosseratStrain3
  curvatureStrain : Node → Node → CosseratStrain3
  shearStiffness : CosseratConstitutiveMatrix3
  curvatureStiffness : CosseratConstitutiveMatrix3

/-- The quadratic discrete Cosserat edge energy
L/2 (gammaᵀ Ks gamma + kappaᵀ Kb kappa). -/
def CosseratEdgeConstitutiveEnergy.energy
    {Node : Type*} (model : CosseratEdgeConstitutiveEnergy Node)
    (left right : Node) : ℝ :=
  (model.restLength / 2) *
    (cosseratQuadraticForm3 model.shearStiffness
        (model.shearStrain left right) +
      cosseratQuadraticForm3 model.curvatureStiffness
        (model.curvatureStrain left right))

/-- Per-edge constitutive data for a finite Cosserat path. Rest lengths,
rest strains, rest relative rotations, and material tensors are stored in
the edge models; the strain functions close over those fixed data. -/
abbrev CosseratEdgeConstitutiveFamily
    (n : ℕ) (Node : Type*) :=
  Fin (n - 1) → CosseratEdgeConstitutiveEnergy Node

/-- The endpoint potential family induced by the discrete Cosserat
constitutive models. -/
def cosseratConstitutivePathPotentials
    {n : ℕ} {Node : Type*}
    (models : CosseratEdgeConstitutiveFamily n Node) :
    Fin (n - 1) → Node → Node → ℝ :=
  fun edge left right => (models edge).energy left right

/-- A node-charted Cosserat constitutive edge Hessian. Each endpoint uses
its own six-coordinate chart, while the constitutive energy depends only on
the two physical endpoint configurations. -/
def nodeChartedCosseratConstitutiveEdgeHessian
    {n : ℕ} {Node : Type*}
    (charts : CosseratNodeChartFamily n Node)
    (models : CosseratEdgeConstitutiveFamily n Node)
    (x : CosseratRodBlockState n) (edge : Fin (n - 1)) :
    Matrix (Fin n × Fin 6) (Fin n × Fin 6) ℝ :=
  nodeChartedCosseratPathEdgeHessian
    charts (cosseratConstitutivePathPotentials models) x edge

/-- The quadratic discrete Cosserat constitutive energy preserves the
nearest-neighbor Hessian support under arbitrary endpoint-specific
node-local charts. No SO(3) differential identity is assumed here. -/
theorem nodeChartedCosseratConstitutiveEdgeHessian_edgeSupported
    {n : ℕ} {Node : Type*}
    (charts : CosseratNodeChartFamily n Node)
    (models : CosseratEdgeConstitutiveFamily n Node)
    (x : CosseratRodBlockState n) (edge : Fin (n - 1)) :
    BlockEdgeSupported edge
      (nodeChartedCosseratConstitutiveEdgeHessian charts models x edge) := by
  exact nodeChartedCosseratPathEdgeHessian_edgeSupported
    charts (cosseratConstitutivePathPotentials models) x edge

/-- The sum of node-charted discrete Cosserat constitutive edge Hessians. -/
def nodeChartedCosseratConstitutiveHessianSum
    {n : ℕ} {Node : Type*}
    (charts : CosseratNodeChartFamily n Node)
    (models : CosseratEdgeConstitutiveFamily n Node)
    (x : CosseratRodBlockState n) :
    Matrix (Fin n × Fin 6) (Fin n × Fin 6) ℝ :=
  blockPathEdgeHessianSum
    (fun edge left right =>
      (models edge).energy (charts (pathEdgeSource edge) left)
        (charts (pathEdgeTarget edge) right)) x

/-- The assembled local Cosserat constitutive Hessian retains the
block-tridiagonal path stencil. -/
theorem nodeChartedCosseratConstitutiveHessianSum_pathBanded
    {n : ℕ} {Node : Type*}
    (charts : CosseratNodeChartFamily n Node)
    (models : CosseratEdgeConstitutiveFamily n Node)
    (x : CosseratRodBlockState n) :
    BlockPathBanded
      (nodeChartedCosseratConstitutiveHessianSum charts models x) := by
  exact blockPathEdgeHessianSum_pathBanded
    (fun edge left right =>
      (models edge).energy (charts (pathEdgeSource edge) left)
        (charts (pathEdgeTarget edge) right)) x

end

end MorphoPhysics.Rods
