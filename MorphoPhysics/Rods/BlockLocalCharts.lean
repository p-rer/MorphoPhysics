import MorphoPhysics.Rods.BlockLocalEnergyDerivatives

namespace MorphoPhysics.Rods

noncomputable section

/-- A node-local chart maps the scalar coordinates of one node to its
physical configuration. The codomain may be a product containing position
and an orientation representation such as an SO(3) frame. -/
abbrev NodeLocalChart (d : ℕ) (Node : Type*) :=
  (Fin d → ℝ) → Node

/-- A Cosserat node chart consumes three translational and three rotational
local coordinates and returns one physical node configuration. -/
abbrev CosseratNodeChart (Node : Type*) :=
  NodeLocalChart 6 Node

/-- A pair energy evaluated after applying the same node-local chart to
each endpoint. -/
def chartedBlockPairPotential {n d : ℕ} {Node : Type*}
    (chart : NodeLocalChart d Node)
    (potential : Node → Node → ℝ)
    (a b : Fin n) (x : BlockState n d) : ℝ :=
  blockPairPotential (fun u v => potential (chart u) (chart v)) a b x

/-- The Hessian of a charted pair energy in the original per-node scalar
coordinates. -/
def chartedBlockPairPotentialHessian {n d : ℕ} {Node : Type*}
    (chart : NodeLocalChart d Node)
    (potential : Node → Node → ℝ)
    (x : BlockState n d) (a b : Fin n) :
    Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ :=
  blockPairPotentialHessian
    (fun u v => potential (chart u) (chart v)) x a b

/-- A node-local chart cannot introduce Hessian couplings to nodes outside
the two endpoint nodes on which the physical pair energy depends. No
differentiability or invertibility property of the chart is needed for these
remote zero entries: the corresponding coordinate perturbation leaves the
physical pair energy exactly unchanged. -/
theorem chartedBlockPairPotentialHessian_pairSupported
    {n d : ℕ} {Node : Type*}
    (chart : NodeLocalChart d Node)
    (potential : Node → Node → ℝ)
    (x : BlockState n d) (a b : Fin n) :
    BlockPairSupported a b
      (chartedBlockPairPotentialHessian chart potential x a b) := by
  exact blockPairPotentialHessian_pairSupported
    (fun u v => potential (chart u) (chart v)) x a b

/-- The same locality result specialized to a six-coordinate Cosserat node
chart. This theorem concerns support only; it does not formalize the SO(3)
exponential, logarithm, left Jacobian, or their floating-point evaluations. -/
theorem chartedCosseratPairHessian_pairSupported
    {n : ℕ} {Node : Type*}
    (chart : CosseratNodeChart Node)
    (potential : Node → Node → ℝ)
    (x : CosseratRodBlockState n) (a b : Fin n) :
    BlockPairSupported a b
      (chartedBlockPairPotentialHessian chart potential x a b) :=
  chartedBlockPairPotentialHessian_pairSupported chart potential x a b

/-- A path-edge energy expressed through an arbitrary node-local Cosserat
chart retains support on its two endpoint node blocks. -/
def chartedCosseratPathEdgeHessian {n : ℕ} {Node : Type*}
    (chart : CosseratNodeChart Node)
    (potentials : Fin (n - 1) → Node → Node → ℝ)
    (x : CosseratRodBlockState n) (edge : Fin (n - 1)) :
    Matrix (Fin n × Fin 6) (Fin n × Fin 6) ℝ :=
  blockPathEdgePotentialHessian
    (fun e u v => potentials e (chart u) (chart v)) x edge

/-- The node-local chart preserves the nearest-neighbor support of every
Cosserat path-edge Hessian. -/
theorem chartedCosseratPathEdgeHessian_edgeSupported
    {n : ℕ} {Node : Type*}
    (chart : CosseratNodeChart Node)
    (potentials : Fin (n - 1) → Node → Node → ℝ)
    (x : CosseratRodBlockState n) (edge : Fin (n - 1)) :
    BlockEdgeSupported edge
      (chartedCosseratPathEdgeHessian chart potentials x edge) := by
  exact blockPathEdgePotentialHessian_edgeSupported
    (fun e u v => potentials e (chart u) (chart v)) x edge

/-- A charted pair-contact Hessian is supported by its declared contact
edge, independently of the orientation in which that edge is stored. -/
theorem chartedCosseratPairHessian_contactGraph
    {n : ℕ} {Node : Type*}
    (contacts : Finset (Fin n × Fin n))
    (chart : CosseratNodeChart Node)
    (potential : Node → Node → ℝ)
    (x : CosseratRodBlockState n) (a b : Fin n)
    (hContact : (a, b) ∈ contacts ∨ (b, a) ∈ contacts) :
    BlockContactGraphSupported contacts
      (chartedBlockPairPotentialHessian chart potential x a b) := by
  exact blockPairSupported_contactGraph contacts a b
    (chartedBlockPairPotentialHessian chart potential x a b)
    hContact
    (chartedCosseratPairHessian_pairSupported chart potential x a b)


/-- A family of node-local charts permits each node to use its own reference
configuration or local frame. Each chart may close over node-specific data
such as the current base orientation in a retraction update. -/
abbrev NodeLocalChartFamily (n d : ℕ) (Node : Type*) :=
  Fin n → NodeLocalChart d Node

/-- A node-indexed family of six-coordinate charts for a Cosserat rod. -/
abbrev CosseratNodeChartFamily (n : ℕ) (Node : Type*) :=
  NodeLocalChartFamily n 6 Node

/-- A pair potential evaluated with the chart associated with each endpoint.
Unlike a single shared chart, the two endpoint charts may have different
reference frames. -/
def nodeChartedBlockPairPotential {n d : ℕ} {Node : Type*}
    (charts : NodeLocalChartFamily n d Node)
    (potential : Node → Node → ℝ)
    (a b : Fin n) (x : BlockState n d) : ℝ :=
  blockPairPotential
    (fun u v => potential (charts a u) (charts b v)) a b x

/-- The block Hessian of a pair energy composed with endpoint-specific
node-local charts. -/
def nodeChartedBlockPairPotentialHessian {n d : ℕ} {Node : Type*}
    (charts : NodeLocalChartFamily n d Node)
    (potential : Node → Node → ℝ)
    (x : BlockState n d) (a b : Fin n) :
    Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ :=
  blockPairPotentialHessian
    (fun u v => potential (charts a u) (charts b v)) x a b

/-- Endpoint-specific charts preserve the two-node support of a pair-local
energy, regardless of the reference frame selected at either endpoint. -/
theorem nodeChartedBlockPairPotentialHessian_pairSupported
    {n d : ℕ} {Node : Type*}
    (charts : NodeLocalChartFamily n d Node)
    (potential : Node → Node → ℝ)
    (x : BlockState n d) (a b : Fin n) :
    BlockPairSupported a b
      (nodeChartedBlockPairPotentialHessian charts potential x a b) := by
  exact blockPairPotentialHessian_pairSupported
    (fun u v => potential (charts a u) (charts b v)) x a b

/-- A Cosserat pair energy with endpoint-specific six-coordinate charts
retains pair support. This is a support theorem, not a proof of the
SO(3) retraction differential. -/
theorem nodeChartedCosseratPairHessian_pairSupported
    {n : ℕ} {Node : Type*}
    (charts : CosseratNodeChartFamily n Node)
    (potential : Node → Node → ℝ)
    (x : CosseratRodBlockState n) (a b : Fin n) :
    BlockPairSupported a b
      (nodeChartedBlockPairPotentialHessian charts potential x a b) :=
  nodeChartedBlockPairPotentialHessian_pairSupported
    charts potential x a b

/-- A Cosserat path-edge Hessian using a distinct chart at each endpoint. -/
def nodeChartedCosseratPathEdgeHessian {n : ℕ} {Node : Type*}
    (charts : CosseratNodeChartFamily n Node)
    (potentials : Fin (n - 1) → Node → Node → ℝ)
    (x : CosseratRodBlockState n) (edge : Fin (n - 1)) :
    Matrix (Fin n × Fin 6) (Fin n × Fin 6) ℝ :=
  blockPathEdgePotentialHessian
    (fun e u v => potentials e
      (charts (pathEdgeSource e) u)
      (charts (pathEdgeTarget e) v)) x edge

/-- Node-indexed Cosserat charts preserve nearest-neighbor path support. -/
theorem nodeChartedCosseratPathEdgeHessian_edgeSupported
    {n : ℕ} {Node : Type*}
    (charts : CosseratNodeChartFamily n Node)
    (potentials : Fin (n - 1) → Node → Node → ℝ)
    (x : CosseratRodBlockState n) (edge : Fin (n - 1)) :
    BlockEdgeSupported edge
      (nodeChartedCosseratPathEdgeHessian charts potentials x edge) := by
  exact blockPathEdgePotentialHessian_edgeSupported
    (fun e u v => potentials e
      (charts (pathEdgeSource e) u)
      (charts (pathEdgeTarget e) v)) x edge

/-- A node-indexed charted pair-contact Hessian is contained in its declared
contact graph, independently of endpoint-specific chart choices. -/
theorem nodeChartedCosseratPairHessian_contactGraph
    {n : ℕ} {Node : Type*}
    (contacts : Finset (Fin n × Fin n))
    (charts : CosseratNodeChartFamily n Node)
    (potential : Node → Node → ℝ)
    (x : CosseratRodBlockState n) (a b : Fin n)
    (hContact : (a, b) ∈ contacts ∨ (b, a) ∈ contacts) :
    BlockContactGraphSupported contacts
      (nodeChartedBlockPairPotentialHessian charts potential x a b) := by
  exact blockPairSupported_contactGraph contacts a b
    (nodeChartedBlockPairPotentialHessian charts potential x a b)
    hContact
    (nodeChartedCosseratPairHessian_pairSupported
      charts potential x a b)

end

end MorphoPhysics.Rods
