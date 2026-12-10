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

end

end MorphoPhysics.Rods
