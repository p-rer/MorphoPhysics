import MorphoPhysics.Rods.CosseratSO3Geometry

namespace MorphoPhysics.Rods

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

end

end MorphoPhysics.Rods
