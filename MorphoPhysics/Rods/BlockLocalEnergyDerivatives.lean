import MorphoPhysics.Rods.LocalEnergyDerivatives

namespace MorphoPhysics.Rods

noncomputable section

/-- A state with d scalar degrees of freedom at each of n rod nodes. -/
abbrev BlockState (n d : ℕ) := Fin n → Fin d → ℝ

/-- Update one component of one node, leaving every other component intact. -/
def blockCoordinateUpdate {n d : ℕ} (x : BlockState n d)
    (i : Fin n) (component : Fin d) (value : ℝ) : BlockState n d :=
  Function.update x i (Function.update (x i) component value)

/-- A block-coordinate update leaves every distinct node unchanged. -/
lemma blockCoordinateUpdate_apply_of_node_ne
    {n d : ℕ} (x : BlockState n d) (i k : Fin n)
    (component : Fin d) (value : ℝ) (hik : i ≠ k) :
    blockCoordinateUpdate x i component value k = x k := by
  classical
  simp [blockCoordinateUpdate, Function.update, Ne.symm hik]

/-- Two block-coordinate updates have the same value at k if the first
update is at a node distinct from k and the second update is applied to
both states in the same way. -/
lemma blockCoordinateUpdate_update_apply
    {n d : ℕ} (x : BlockState n d)
    (i j k : Fin n) (componentI componentJ : Fin d) (s t : ℝ)
    (hjk : j ≠ k) :
    blockCoordinateUpdate (blockCoordinateUpdate x j componentJ s)
      i componentI t k =
    blockCoordinateUpdate x i componentI t k := by
  classical
  by_cases hki : k = i
  · subst k
    simp [blockCoordinateUpdate, Function.update, Ne.symm hjk]
  · have hkj : k ≠ j := by
      intro h
      exact hjk h.symm
    simp [blockCoordinateUpdate, Function.update, hki, hkj]

/-- A pair potential depends on a state only through the two endpoint
node blocks. -/
def blockPairPotential {n d : ℕ}
    (potential : (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (a b : Fin n) (x : BlockState n d) : ℝ :=
  potential (x a) (x b)

/-- First partial derivative with respect to one component of one node. -/
def firstBlockCoordinateDerivative {n d : ℕ}
    (energy : BlockState n d → ℝ) (x : BlockState n d)
    (i : Fin n) (component : Fin d) : ℝ :=
  deriv (fun t => energy (blockCoordinateUpdate x i component t))
    (x i component)

/-- Iterated mixed derivative with respect to two node-component pairs. -/
def mixedBlockCoordinateDerivative {n d : ℕ}
    (energy : BlockState n d → ℝ) (x : BlockState n d)
    (i : Fin n) (componentI : Fin d)
    (j : Fin n) (componentJ : Fin d) : ℝ :=
  deriv
    (fun s => firstBlockCoordinateDerivative energy
      (blockCoordinateUpdate x j componentJ s) i componentI)
    (x j componentJ)

/-- A component update outside the two endpoint nodes leaves a pair
potential constant, so its first derivative vanishes. -/
theorem blockPairPotential_firstDerivative_eq_zero_of_remote
    {n d : ℕ}
    (potential : (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (a b : Fin n) (x : BlockState n d)
    (i : Fin n) (component : Fin d)
    (hia : i ≠ a) (hib : i ≠ b) :
    firstBlockCoordinateDerivative (blockPairPotential potential a b)
      x i component = 0 := by
  unfold firstBlockCoordinateDerivative
  have hfun :
      (fun t => blockPairPotential potential a b
        (blockCoordinateUpdate x i component t)) =
      fun _ : ℝ => blockPairPotential potential a b x := by
    funext t
    simp [blockPairPotential, blockCoordinateUpdate, Function.update,
      Ne.symm hia, Ne.symm hib]
  rw [hfun]
  simp

/-- Updating a remote node does not change a first partial derivative
with respect to a component of either endpoint. -/
theorem blockPairPotential_firstDerivative_update_remote
    {n d : ℕ}
    (potential : (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (a b : Fin n) (x : BlockState n d)
    (i j : Fin n) (componentI componentJ : Fin d) (s : ℝ)
    (hi : i = a ∨ i = b) (hja : j ≠ a) (hjb : j ≠ b) :
    firstBlockCoordinateDerivative (blockPairPotential potential a b)
      (blockCoordinateUpdate x j componentJ s) i componentI =
    firstBlockCoordinateDerivative (blockPairPotential potential a b)
      x i componentI := by
  have hnode : blockCoordinateUpdate x j componentJ s i = x i := by
    rcases hi with hi | hi
    · rw [hi]
      exact blockCoordinateUpdate_apply_of_node_ne x j a componentJ s hja
    · rw [hi]
      exact blockCoordinateUpdate_apply_of_node_ne x j b componentJ s hjb
  have hpoint :
      blockCoordinateUpdate x j componentJ s i componentI =
        x i componentI :=
    congrArg (fun nodeState => nodeState componentI) hnode
  have hfun :
      (fun t => blockPairPotential potential a b
        (blockCoordinateUpdate
          (blockCoordinateUpdate x j componentJ s) i componentI t)) =
      (fun t => blockPairPotential potential a b
        (blockCoordinateUpdate x i componentI t)) := by
    funext t
    simp only [blockPairPotential]
    rw [blockCoordinateUpdate_update_apply
      x i j a componentI componentJ s t hja]
    rw [blockCoordinateUpdate_update_apply
      x i j b componentI componentJ s t hjb]
  unfold firstBlockCoordinateDerivative
  rw [hpoint, hfun]

/-- A pair-local block energy has zero mixed component derivative whenever
one differentiated node lies outside the endpoint pair. -/
theorem blockPairPotential_mixedDerivative_eq_zero_of_remote
    {n d : ℕ}
    (potential : (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (a b : Fin n) (x : BlockState n d)
    (i : Fin n) (componentI : Fin d)
    (j : Fin n) (componentJ : Fin d)
    (hRemote :
      (i ≠ a ∧ i ≠ b) ∨ (j ≠ a ∧ j ≠ b)) :
    mixedBlockCoordinateDerivative (blockPairPotential potential a b)
      x i componentI j componentJ = 0 := by
  unfold mixedBlockCoordinateDerivative
  rcases hRemote with hI | hJ
  · have hconst :
        (fun s => firstBlockCoordinateDerivative
          (blockPairPotential potential a b)
          (blockCoordinateUpdate x j componentJ s) i componentI) =
        fun _ : ℝ => 0 := by
      funext s
      exact blockPairPotential_firstDerivative_eq_zero_of_remote
        potential a b (blockCoordinateUpdate x j componentJ s)
        i componentI hI.1 hI.2
    rw [hconst]
    simp
  · by_cases hi : i = a ∨ i = b
    · have hconst :
          (fun s => firstBlockCoordinateDerivative
            (blockPairPotential potential a b)
            (blockCoordinateUpdate x j componentJ s) i componentI) =
          fun _ : ℝ => firstBlockCoordinateDerivative
            (blockPairPotential potential a b) x i componentI := by
        funext s
        exact blockPairPotential_firstDerivative_update_remote
          potential a b x i j componentI componentJ s hi hJ.1 hJ.2
      rw [hconst]
      simp
    · have hI : i ≠ a ∧ i ≠ b := by
        constructor
        · intro h
          exact hi (Or.inl h)
        · intro h
          exact hi (Or.inr h)
      have hconst :
          (fun s => firstBlockCoordinateDerivative
            (blockPairPotential potential a b)
            (blockCoordinateUpdate x j componentJ s) i componentI) =
          fun _ : ℝ => 0 := by
        funext s
        exact blockPairPotential_firstDerivative_eq_zero_of_remote
          potential a b (blockCoordinateUpdate x j componentJ s)
          i componentI hI.1 hI.2
      rw [hconst]
      simp

/-- The node-component Hessian of a pair-local block energy. -/
def blockPairPotentialHessian {n d : ℕ}
    (potential : (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (x : BlockState n d) (a b : Fin n) :
    Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ :=
  fun p q => mixedBlockCoordinateDerivative (blockPairPotential potential a b)
    x p.1 p.2 q.1 q.2

/-- Block-matrix support induced by dependence on two node blocks. -/
def BlockPairSupported {n d : ℕ} (a b : Fin n)
    (A : Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ) : Prop :=
  ∀ p q,
    ((p.1 ≠ a ∧ p.1 ≠ b) ∨ (q.1 ≠ a ∧ q.1 ≠ b)) →
    A p q = 0

/-- Pair-locality of the energy implies node-block support of its Hessian. -/
theorem blockPairPotentialHessian_pairSupported
    {n d : ℕ}
    (potential : (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (x : BlockState n d) (a b : Fin n) :
    BlockPairSupported a b (blockPairPotentialHessian potential x a b) := by
  intro p q hRemote
  exact blockPairPotential_mixedDerivative_eq_zero_of_remote
    potential a b x p.1 p.2 q.1 q.2 hRemote

/-- Path-edge support for a block Hessian: all component pairs vanish when
their node indices are outside the edge endpoints. -/
def BlockEdgeSupported {n d : ℕ} (edge : Fin (n - 1))
    (A : Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ) : Prop :=
  ∀ p q,
    ((p.1.val ≠ edge.val ∧ p.1.val ≠ edge.val + 1) ∨
      (q.1.val ≠ edge.val ∧ q.1.val ≠ edge.val + 1)) →
    A p q = 0

/-- Block-banded path Hessians have no entries between node blocks that are
more than one path edge apart. -/
def BlockPathBanded {n d : ℕ}
    (A : Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ) : Prop :=
  ∀ p q,
    (p.1.val + 1 < q.1.val ∨ q.1.val + 1 < p.1.val) →
    A p q = 0

/-- An individual two-node block contribution has the block-path stencil. -/
theorem blockEdgeSupported_pathBanded
    {n d : ℕ} {edge : Fin (n - 1)}
    {A : Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ}
    (hEdge : BlockEdgeSupported edge A) :
    BlockPathBanded A := by
  intro p q hpq
  apply hEdge p q
  by_cases hp0 : p.1.val = edge.val
  · by_cases hp1 : p.1.val = edge.val + 1
    · omega
    · right
      constructor <;> omega
  · by_cases hp1 : p.1.val = edge.val + 1
    · right
      constructor <;> omega
    · left
      exact ⟨hp0, hp1⟩

/-- The local block Hessian contribution of one path edge. -/
def blockPathEdgePotentialHessian {n d : ℕ}
    (potentials :
      Fin (n - 1) → (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (x : BlockState n d) (edge : Fin (n - 1)) :
    Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ :=
  blockPairPotentialHessian (potentials edge) x
    (pathEdgeSource edge) (pathEdgeTarget edge)

/-- A path-edge block Hessian is supported only on its endpoint node blocks. -/
theorem blockPathEdgePotentialHessian_edgeSupported
    {n d : ℕ}
    (potentials :
      Fin (n - 1) → (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (x : BlockState n d) (edge : Fin (n - 1)) :
    BlockEdgeSupported edge (blockPathEdgePotentialHessian potentials x edge) := by
  intro p q hRemote
  have hPair := blockPairPotentialHessian_pairSupported
    (potentials edge) x (pathEdgeSource edge) (pathEdgeTarget edge)
  apply hPair
  rcases hRemote with hP | hQ
  · left
    constructor
    · intro hEq
      apply hP.1
      simpa [pathEdgeSource] using congrArg Fin.val hEq
    · intro hEq
      apply hP.2
      simpa [pathEdgeTarget] using congrArg Fin.val hEq
  · right
    constructor
    · intro hEq
      apply hQ.1
      simpa [pathEdgeSource] using congrArg Fin.val hEq
    · intro hEq
      apply hQ.2
      simpa [pathEdgeTarget] using congrArg Fin.val hEq

/-- Pointwise assembly of local block Hessian contributions. -/
def blockEdgeMatrixSum {n d : ℕ}
    (edgeHessians :
      Fin (n - 1) → Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ) :
    Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ :=
  fun p q => ∑ edge, edgeHessians edge p q

/-- A finite sum of path-edge block Hessians is block-path-banded. -/
theorem sum_blockEdgeSupported_pathBanded
    {n d : ℕ}
    (edgeHessians :
      Fin (n - 1) → Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ)
    (hEdges : ∀ edge, BlockEdgeSupported edge (edgeHessians edge)) :
    BlockPathBanded (blockEdgeMatrixSum edgeHessians) := by
  intro p q hpq
  simp only [blockEdgeMatrixSum]
  apply Finset.sum_eq_zero
  intro edge _
  exact blockEdgeSupported_pathBanded (hEdges edge) p q hpq

/-- Assembly of all local path-edge block Hessian contributions. -/
def blockPathEdgeHessianSum {n d : ℕ}
    (potentials :
      Fin (n - 1) → (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (x : BlockState n d) :
    Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ :=
  blockEdgeMatrixSum (blockPathEdgePotentialHessian potentials x)

/-- The assembled local path-edge block Hessian has the block-path stencil. -/
theorem blockPathEdgeHessianSum_pathBanded
    {n d : ℕ}
    (potentials :
      Fin (n - 1) → (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (x : BlockState n d) :
    BlockPathBanded (blockPathEdgeHessianSum potentials x) := by
  unfold blockPathEdgeHessianSum
  apply sum_blockEdgeSupported_pathBanded
  intro edge
  exact blockPathEdgePotentialHessian_edgeSupported potentials x edge

end

end MorphoPhysics.Rods
