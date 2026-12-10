import MorphoPhysics.Rods.BlockLocalEnergyDerivatives

namespace MorphoPhysics.Rods

noncomputable section

/-- A local energy whose physical state is restricted to a finite set of
node blocks. The potential receives only the nodes in the declared support,
so dependence on nodes outside that set is excluded by construction. -/
def blockLocalPotential {n d : ℕ}
    (support : Finset (Fin n))
    (potential : (support → (Fin d → ℝ)) → ℝ)
    (x : BlockState n d) : ℝ :=
  potential (fun i => x i.1)

/-- Updating a node outside a local potential's support leaves its projected
physical state unchanged. -/
theorem blockLocalPotential_projection_update_eq
    {n d : ℕ}
    (support : Finset (Fin n))
    (potential : (support → (Fin d → ℝ)) → ℝ)
    (x : BlockState n d)
    (i : Fin n) (component : Fin d) (value : ℝ)
    (hRemote : i ∉ support) :
    (fun k : support => blockCoordinateUpdate x i component value k.1) =
      fun k : support => x k.1 := by
  funext k
  exact blockCoordinateUpdate_apply_of_node_ne
    x i k.1 component value
    (by
      intro h
      apply hRemote
      simpa [h] using k.2)

/-- A block-local potential is invariant under updates outside its declared
node support. -/
theorem blockLocalPotential_update_eq_of_remote
    {n d : ℕ}
    (support : Finset (Fin n))
    (potential : (support → (Fin d → ℝ)) → ℝ)
    (x : BlockState n d)
    (i : Fin n) (component : Fin d) (value : ℝ)
    (hRemote : i ∉ support) :
    blockLocalPotential support potential
      (blockCoordinateUpdate x i component value) =
    blockLocalPotential support potential x := by
  unfold blockLocalPotential
  congr 1
  exact blockLocalPotential_projection_update_eq
    support potential x i component value hRemote

/-- The first derivative of a block-local potential vanishes for a node
outside its declared support. -/
theorem blockLocalPotential_firstDerivative_eq_zero_of_remote
    {n d : ℕ}
    (support : Finset (Fin n))
    (potential : (support → (Fin d → ℝ)) → ℝ)
    (x : BlockState n d)
    (i : Fin n) (component : Fin d)
    (hRemote : i ∉ support) :
    firstBlockCoordinateDerivative
      (blockLocalPotential support potential) x i component = 0 := by
  unfold firstBlockCoordinateDerivative
  have hfun :
      (fun t => blockLocalPotential support potential
        (blockCoordinateUpdate x i component t)) =
      fun _ : ℝ => blockLocalPotential support potential x := by
    funext t
    exact blockLocalPotential_update_eq_of_remote
      support potential x i component t hRemote
  rw [hfun]
  simp

/-- Updating a remote node does not change the first derivative with respect
to any node in the declared local support. -/
theorem blockLocalPotential_firstDerivative_update_remote
    {n d : ℕ}
    (support : Finset (Fin n))
    (potential : (support → (Fin d → ℝ)) → ℝ)
    (x : BlockState n d)
    (i j : Fin n) (componentI componentJ : Fin d) (value : ℝ)
    (hi : i ∈ support) (hRemote : j ∉ support) :
    firstBlockCoordinateDerivative
      (blockLocalPotential support potential)
      (blockCoordinateUpdate x j componentJ value) i componentI =
    firstBlockCoordinateDerivative
      (blockLocalPotential support potential) x i componentI := by
  have hnode :
      blockCoordinateUpdate x j componentJ value i = x i :=
    blockCoordinateUpdate_apply_of_node_ne x j i componentJ value
      (by
        intro h
        apply hRemote
        simpa [h] using hi)
  have hpoint :
      blockCoordinateUpdate x j componentJ value i componentI =
        x i componentI :=
    congrArg (fun nodeState => nodeState componentI) hnode
  have hfun :
      (fun t => blockLocalPotential support potential
        (blockCoordinateUpdate
          (blockCoordinateUpdate x j componentJ value)
          i componentI t)) =
      (fun t => blockLocalPotential support potential
        (blockCoordinateUpdate x i componentI t)) := by
    funext t
    unfold blockLocalPotential
    congr 1
    funext k
    exact blockCoordinateUpdate_update_apply
      x i j k.1 componentI componentJ value t
      (by
        intro h
        apply hRemote
        simpa [h] using k.2)
  unfold firstBlockCoordinateDerivative
  rw [hpoint, hfun]

/-- A finite-support local energy has zero mixed node-component derivative
whenever either differentiated node lies outside its support. -/
theorem blockLocalPotential_mixedDerivative_eq_zero_of_remote
    {n d : ℕ}
    (support : Finset (Fin n))
    (potential : (support → (Fin d → ℝ)) → ℝ)
    (x : BlockState n d)
    (i : Fin n) (componentI : Fin d)
    (j : Fin n) (componentJ : Fin d)
    (hRemote :
      i ∉ support ∨ j ∉ support) :
    mixedBlockCoordinateDerivative
      (blockLocalPotential support potential) x
      i componentI j componentJ = 0 := by
  unfold mixedBlockCoordinateDerivative
  rcases hRemote with hI | hJ
  · have hconst :
      (fun s => firstBlockCoordinateDerivative
        (blockLocalPotential support potential)
        (blockCoordinateUpdate x j componentJ s) i componentI) =
      fun _ : ℝ => 0 := by
        funext s
        exact blockLocalPotential_firstDerivative_eq_zero_of_remote
          support potential (blockCoordinateUpdate x j componentJ s)
          i componentI hI
    rw [hconst]
    simp
  · by_cases hI : i ∈ support
    · have hconst :
        (fun s => firstBlockCoordinateDerivative
          (blockLocalPotential support potential)
          (blockCoordinateUpdate x j componentJ s) i componentI) =
        fun _ : ℝ => firstBlockCoordinateDerivative
          (blockLocalPotential support potential) x i componentI := by
          funext s
          exact blockLocalPotential_firstDerivative_update_remote
            support potential x i j componentI componentJ s hI hJ
      rw [hconst]
      simp
    · have hconst :
        (fun s => firstBlockCoordinateDerivative
          (blockLocalPotential support potential)
          (blockCoordinateUpdate x j componentJ s) i componentI) =
        fun _ : ℝ => 0 := by
          funext s
          exact blockLocalPotential_firstDerivative_eq_zero_of_remote
            support potential (blockCoordinateUpdate x j componentJ s)
            i componentI hI
      rw [hconst]
      simp

/-- Hessian support induced by a finite set of node blocks. -/
def BlockLocalSupported {n d : ℕ} (support : Finset (Fin n))
    (A : Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ) : Prop :=
  ∀ p q, (p.1 ∉ support ∨ q.1 ∉ support) → A p q = 0

/-- The Hessian of a finite-support local energy is supported entirely on
the declared node blocks. -/
theorem blockLocalPotentialHessian_supported
    {n d : ℕ}
    (support : Finset (Fin n))
    (potential : (support → (Fin d → ℝ)) → ℝ)
    (x : BlockState n d) :
    BlockLocalSupported support
      (fun p q => mixedBlockCoordinateDerivative
        (blockLocalPotential support potential) x
        p.1 p.2 q.1 q.2) := by
  intro p q hRemote
  exact blockLocalPotential_mixedDerivative_eq_zero_of_remote
    support potential x p.1 p.2 q.1 q.2 hRemote

/-- A contact hypergraph permits off-diagonal Hessian blocks only when both
nodes occur together in at least one declared contact support. -/
def BlockContactHypergraphSupported {n d : ℕ}
    (contacts : Finset (Finset (Fin n)))
    (A : Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ) : Prop :=
  ∀ p q, p.1 ≠ q.1 →
    (∀ support, support ∈ contacts →
      ¬ (p.1 ∈ support ∧ q.1 ∈ support)) →
    A p q = 0

/-- A local contact energy whose support is a declared contact hyperedge
has a block Hessian contained in that hyperedge's clique. Diagonal blocks
are unrestricted, as required for local self-contributions. -/
theorem blockLocalPotential_contactHypergraphSupported
    {n d : ℕ}
    (contacts : Finset (Finset (Fin n)))
    (support : Finset (Fin n))
    (potential : (support → (Fin d → ℝ)) → ℝ)
    (x : BlockState n d)
    (hContact : support ∈ contacts) :
    BlockContactHypergraphSupported contacts
      (fun p q => mixedBlockCoordinateDerivative
        (blockLocalPotential support potential) x
        p.1 p.2 q.1 q.2) := by
  intro p q hpq hNoCommonSupport
  by_cases hp : p.1 ∈ support
  · by_cases hq : q.1 ∈ support
    · exact (hNoCommonSupport support hContact ⟨hp, hq⟩).elim
    · exact blockLocalPotential_mixedDerivative_eq_zero_of_remote
        support potential x p.1 p.2 q.1 q.2 (Or.inr hq)
  · exact blockLocalPotential_mixedDerivative_eq_zero_of_remote
      support potential x p.1 p.2 q.1 q.2 (Or.inl hp)

end

end MorphoPhysics.Rods
