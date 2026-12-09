import MorphoPhysics.Rods.LocalEnergyDerivatives

namespace MorphoPhysics.Rods

noncomputable section

/-- A state with d scalar degrees of freedom at each of n rod nodes. -/
abbrev BlockState (n d : ℕ) := Fin n → Fin d → ℝ

/-- A Cosserat rod node represented in a local six-coordinate chart:
three translational and three rotational coordinates. This is a local-coordinate
representation; it does not formalize the global SO(3) manifold or retraction. -/
abbrev CosseratRodBlockState (n : ℕ) := BlockState n 6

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



/-- A finite sum of local block-state energy contributions. -/
def finiteBlockEnergySum {n d : ℕ} {ι : Type*}
    (terms : Finset ι)
    (localEnergies : ι → BlockState n d → ℝ) :
    BlockState n d → ℝ :=
  fun x => ∑ e ∈ terms, localEnergies e x

/-- The mixed node-component derivative of a finite block-energy sum is the
sum of the corresponding derivatives of its terms. The inner-coordinate
differentiability assumption is required along the full outer-coordinate
line, while the outer assumption is termwise differentiability at the base
point. These are sufficient, not minimal, hypotheses. -/
theorem mixedBlockCoordinateDerivative_finiteBlockEnergySum
    {n d : ℕ} {ι : Type*} (terms : Finset ι)
    (localEnergies : ι → BlockState n d → ℝ)
    (x : BlockState n d)
    (i : Fin n) (componentI : Fin d)
    (j : Fin n) (componentJ : Fin d)
    (hInner : ∀ (s : ℝ) (e : ι), e ∈ terms →
      DifferentiableAt ℝ
        (fun t => localEnergies e
          (blockCoordinateUpdate
            (blockCoordinateUpdate x j componentJ s)
            i componentI t))
        (blockCoordinateUpdate x j componentJ s i componentI))
    (hOuter : ∀ (e : ι), e ∈ terms →
      DifferentiableAt ℝ
        (fun s => firstBlockCoordinateDerivative (localEnergies e)
          (blockCoordinateUpdate x j componentJ s) i componentI)
        (x j componentJ)) :
    mixedBlockCoordinateDerivative
      (finiteBlockEnergySum terms localEnergies) x
      i componentI j componentJ =
      ∑ e ∈ terms,
        mixedBlockCoordinateDerivative (localEnergies e) x
          i componentI j componentJ := by
  unfold mixedBlockCoordinateDerivative
  have hFirst (s : ℝ) :
      firstBlockCoordinateDerivative
        (finiteBlockEnergySum terms localEnergies)
        (blockCoordinateUpdate x j componentJ s) i componentI =
      ∑ e ∈ terms,
        firstBlockCoordinateDerivative (localEnergies e)
          (blockCoordinateUpdate x j componentJ s) i componentI := by
    unfold firstBlockCoordinateDerivative finiteBlockEnergySum
    exact deriv_fun_sum (fun e he => hInner s e he)
  calc
    deriv
        (fun s => firstBlockCoordinateDerivative
          (finiteBlockEnergySum terms localEnergies)
          (blockCoordinateUpdate x j componentJ s) i componentI)
        (x j componentJ)
        =
      deriv
        (fun s => ∑ e ∈ terms,
          firstBlockCoordinateDerivative (localEnergies e)
            (blockCoordinateUpdate x j componentJ s) i componentI)
        (x j componentJ) := by
          exact congrArg (fun f : ℝ → ℝ => deriv f (x j componentJ))
            (funext hFirst)
    _ = ∑ e ∈ terms,
        deriv
          (fun s => firstBlockCoordinateDerivative (localEnergies e)
            (blockCoordinateUpdate x j componentJ s) i componentI)
          (x j componentJ) := by
          exact deriv_fun_sum (fun e he => hOuter e he)

/-- Scalar energy contribution of one path edge in the block-coordinate
state space. -/
def blockPathEdgeEnergyTerm {n d : ℕ}
    (potentials :
      Fin (n - 1) → (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (edge : Fin (n - 1)) (x : BlockState n d) : ℝ :=
  blockPairPotential (potentials edge)
    (pathEdgeSource edge) (pathEdgeTarget edge) x

/-- Total block-coordinate path energy, assembled from all adjacent-node
pair potentials. -/
def blockPathEdgeEnergySum {n d : ℕ}
    (potentials :
      Fin (n - 1) → (Fin d → ℝ) → (Fin d → ℝ) → ℝ) :
    BlockState n d → ℝ :=
  finiteBlockEnergySum Finset.univ (blockPathEdgeEnergyTerm potentials)

/-- The Hessian of the total block-coordinate path energy equals the
assembled local block Hessian sum under the stated termwise second
differentiability assumptions. -/
theorem blockPathEdgeEnergySum_hessian_eq_blockPathEdgeHessianSum
    {n d : ℕ}
    (potentials :
      Fin (n - 1) → (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (x : BlockState n d)
    (i : Fin n) (componentI : Fin d)
    (j : Fin n) (componentJ : Fin d)
    (hInner : ∀ (s : ℝ) (edge : Fin (n - 1)),
      DifferentiableAt ℝ
        (fun t => blockPathEdgeEnergyTerm potentials edge
          (blockCoordinateUpdate
            (blockCoordinateUpdate x j componentJ s)
            i componentI t))
        (blockCoordinateUpdate x j componentJ s i componentI))
    (hOuter : ∀ edge : Fin (n - 1),
      DifferentiableAt ℝ
        (fun s => firstBlockCoordinateDerivative
          (blockPathEdgeEnergyTerm potentials edge)
          (blockCoordinateUpdate x j componentJ s) i componentI)
        (x j componentJ)) :
    mixedBlockCoordinateDerivative
      (blockPathEdgeEnergySum potentials) x
      i componentI j componentJ =
      blockPathEdgeHessianSum potentials x
        (i, componentI) (j, componentJ) := by
  have hLocalSum :
      mixedBlockCoordinateDerivative
        (blockPathEdgeEnergySum potentials) x
        i componentI j componentJ =
      ∑ edge : Fin (n - 1),
        mixedBlockCoordinateDerivative
          (blockPairPotential (potentials edge)
            (pathEdgeSource edge) (pathEdgeTarget edge)) x
          i componentI j componentJ := by
    have h := mixedBlockCoordinateDerivative_finiteBlockEnergySum
      (terms := Finset.univ)
      (localEnergies := blockPathEdgeEnergyTerm potentials)
      (x := x) (i := i) (componentI := componentI)
      (j := j) (componentJ := componentJ)
      (by
        intro s edge _
        exact hInner s edge)
      (by
        intro edge _
        exact hOuter edge)
    have hTerm (edge : Fin (n - 1)) :
        blockPathEdgeEnergyTerm potentials edge =
          blockPairPotential (potentials edge)
            (pathEdgeSource edge) (pathEdgeTarget edge) := by
      rfl
    calc
      mixedBlockCoordinateDerivative
          (blockPathEdgeEnergySum potentials) x
          i componentI j componentJ
          =
        ∑ edge : Fin (n - 1),
          mixedBlockCoordinateDerivative
            (blockPathEdgeEnergyTerm potentials edge) x
            i componentI j componentJ := by
              simpa [blockPathEdgeEnergySum, finiteBlockEnergySum] using h
      _ =
        ∑ edge : Fin (n - 1),
          mixedBlockCoordinateDerivative
            (blockPairPotential (potentials edge)
              (pathEdgeSource edge) (pathEdgeTarget edge)) x
            i componentI j componentJ := by
              apply Finset.sum_congr rfl
              intro edge _
              rw [hTerm edge]
  have hMatrixSum :
      blockPathEdgeHessianSum potentials x
        (i, componentI) (j, componentJ) =
      ∑ edge : Fin (n - 1),
        mixedBlockCoordinateDerivative
          (blockPairPotential (potentials edge)
            (pathEdgeSource edge) (pathEdgeTarget edge)) x
          i componentI j componentJ := by
    simp [blockPathEdgeHessianSum, blockEdgeMatrixSum,
      blockPathEdgePotentialHessian, blockPairPotentialHessian]
  exact hLocalSum.trans hMatrixSum.symm

/-- The Hessian of the total block-coordinate path energy has the
block-path-banded stencil under the same termwise differentiability
assumptions. -/
theorem blockPathEdgeEnergySum_hessian_pathBanded
    {n d : ℕ}
    (potentials :
      Fin (n - 1) → (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (x : BlockState n d)
    (hInner : ∀ (s : ℝ) (i : Fin n) (componentI : Fin d)
      (j : Fin n) (componentJ : Fin d) (edge : Fin (n - 1)),
      DifferentiableAt ℝ
        (fun t => blockPathEdgeEnergyTerm potentials edge
          (blockCoordinateUpdate
            (blockCoordinateUpdate x j componentJ s)
            i componentI t))
        (blockCoordinateUpdate x j componentJ s i componentI))
    (hOuter : ∀ (i : Fin n) (componentI : Fin d)
      (j : Fin n) (componentJ : Fin d) (edge : Fin (n - 1)),
      DifferentiableAt ℝ
        (fun s => firstBlockCoordinateDerivative
          (blockPathEdgeEnergyTerm potentials edge)
          (blockCoordinateUpdate x j componentJ s) i componentI)
        (x j componentJ)) :
    BlockPathBanded
      (fun p q => mixedBlockCoordinateDerivative
        (blockPathEdgeEnergySum potentials) x
        p.1 p.2 q.1 q.2) := by
  intro p q hFar
  change mixedBlockCoordinateDerivative
    (blockPathEdgeEnergySum potentials) x p.1 p.2 q.1 q.2 = 0
  have hInner' : ∀ (s : ℝ) (edge : Fin (n - 1)),
      DifferentiableAt ℝ
        (fun t => blockPathEdgeEnergyTerm potentials edge
          (blockCoordinateUpdate
            (blockCoordinateUpdate x q.1 q.2 s)
            p.1 p.2 t))
        (blockCoordinateUpdate x q.1 q.2 s p.1 p.2) := by
    intro s edge
    exact hInner s p.1 p.2 q.1 q.2 edge
  have hOuter' : ∀ edge : Fin (n - 1),
      DifferentiableAt ℝ
        (fun s => firstBlockCoordinateDerivative
          (blockPathEdgeEnergyTerm potentials edge)
          (blockCoordinateUpdate x q.1 q.2 s) p.1 p.2)
        (x q.1 q.2) := by
    intro edge
    exact hOuter p.1 p.2 q.1 q.2 edge
  rw [blockPathEdgeEnergySum_hessian_eq_blockPathEdgeHessianSum
    potentials x p.1 p.2 q.1 q.2 hInner' hOuter']
  exact blockPathEdgeHessianSum_pathBanded potentials x p q hFar

end

end MorphoPhysics.Rods


namespace MorphoPhysics.Rods

/-- Off-diagonal block-Hessian support induced by a finite contact graph.
Diagonal node blocks are always permitted; an off-diagonal block may be
nonzero only when its node pair is present in either orientation. -/
def BlockContactGraphSupported {n d : ℕ}
    (contacts : Finset (Fin n × Fin n))
    (A : Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ) : Prop :=
  ∀ p q, p.1 ≠ q.1 →
    (p.1, q.1) ∉ contacts →
    (q.1, p.1) ∉ contacts →
    A p q = 0

/-- A pair-local block energy contributes off-diagonal Hessian blocks only
between the two nodes declared by its contact edge. The contact edge may be
stored in either orientation. -/
theorem blockPairSupported_contactGraph
    {n d : ℕ}
    (contacts : Finset (Fin n × Fin n))
    (a b : Fin n)
    (A : Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ)
    (hContact : (a, b) ∈ contacts ∨ (b, a) ∈ contacts)
    (hPair : BlockPairSupported a b A) :
    BlockContactGraphSupported contacts A := by
  intro p q hpq hNotPQ hNotQP
  rcases p with ⟨pi, ci⟩
  rcases q with ⟨qj, cj⟩
  change pi ≠ qj at hpq
  have hRemote :
      (pi ≠ a ∧ pi ≠ b) ∨ (qj ≠ a ∧ qj ≠ b) := by
    by_cases hia : pi = a
    · subst pi
      by_cases hjb : qj = b
      · subst qj
        rcases hContact with hAB | hBA
        · exact (hNotPQ (by simpa using hAB)).elim
        · exact (hNotQP (by simpa using hBA)).elim
      · by_cases hja : qj = a
        · subst qj
          exact (hpq rfl).elim
        · exact Or.inr ⟨hja, hjb⟩
    · by_cases hib : pi = b
      · subst pi
        by_cases hja : qj = a
        · subst qj
          rcases hContact with hAB | hBA
          · exact (hNotQP (by simpa using hAB)).elim
          · exact (hNotPQ (by simpa using hBA)).elim
        · by_cases hjb : qj = b
          · subst qj
            exact (hpq rfl).elim
          · exact Or.inr ⟨hja, hjb⟩
      · exact Or.inl ⟨hia, hib⟩
  exact hPair (pi, ci) (qj, cj) hRemote

/-- Contact-graph block sparsity is closed under finite matrix addition. -/
theorem blockContactGraphSupported_add
    {n d : ℕ}
    (contacts : Finset (Fin n × Fin n))
    {A B : Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ}
    (hA : BlockContactGraphSupported contacts A)
    (hB : BlockContactGraphSupported contacts B) :
    BlockContactGraphSupported contacts (A + B) := by
  intro p q hpq hNotPQ hNotQP
  simp [hA p q hpq hNotPQ hNotQP,
    hB p q hpq hNotPQ hNotQP]

/-- Combined support of a local path-rod Hessian and nonlocal contact
Hessians. Entries may occur on adjacent rod-node blocks or on declared
contact pairs; all other off-diagonal node blocks vanish. -/
def BlockPathContactSupported {n d : ℕ}
    (contacts : Finset (Fin n × Fin n))
    (A : Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ) : Prop :=
  ∀ p q,
    (p.1.val + 1 < q.1.val ∨ q.1.val + 1 < p.1.val) →
    (p.1, q.1) ∉ contacts →
    (q.1, p.1) ∉ contacts →
    A p q = 0

/-- Adding a path-banded rod contribution and a contact-graph-supported
contribution produces the union of their two sparsity patterns. -/
theorem blockPathBanded_add_blockContactGraphSupported
    {n d : ℕ}
    (contacts : Finset (Fin n × Fin n))
    {A B : Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ}
    (hRod : BlockPathBanded A)
    (hContact : BlockContactGraphSupported contacts B) :
    BlockPathContactSupported contacts (A + B) := by
  intro p q hFar hNotPQ hNotQP
  have hDistinct : p.1 ≠ q.1 := by
    intro hSame
    have hSameVal := congrArg Fin.val hSame
    rcases hFar with h | h <;> omega
  simp [hRod p q hFar,
    hContact p q hDistinct hNotPQ hNotQP]

/-- A six-coordinate local chart can represent three translational and
three rotational coordinates per node. The sparsity theorems above depend
only on node support and therefore apply to this chart representation;
they do not identify the chart with the global SO(3) manifold. -/
example {n : ℕ}
    (A : Matrix (Fin n × Fin 6) (Fin n × Fin 6) ℝ)
    (hA : BlockPathBanded A) :
    BlockPathBanded A := hA

/-- The one-node path has no off-diagonal node pair outside its path stencil. -/
example :
    BlockPathBanded
      (0 : Matrix (Fin 1 × Fin 6) (Fin 1 × Fin 6) ℝ) := by
  intro p q hFar
  rcases hFar with h | h <;> omega



/-- Pointwise assembly of one block-Hessian contribution for every declared
contact pair. The contact list is the graph used by the assembled Hessian. -/
def blockContactHessianSum {n d : ℕ}
    (contacts : Finset (Fin n × Fin n))
    (contactHessians :
      Fin n × Fin n → Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ) :
    Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ :=
  fun p q => ∑ pair ∈ contacts, contactHessians pair p q

/-- A finite assembly of pair-local contact Hessians is supported by the
union contact graph. This makes explicit that the graph must contain every
node pair on which an interaction Hessian can couple. -/
theorem blockContactHessianSum_supported
    {n d : ℕ}
    (contacts : Finset (Fin n × Fin n))
    (contactHessians :
      Fin n × Fin n → Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ)
    (hPairs : ∀ pair, pair ∈ contacts →
      BlockPairSupported pair.1 pair.2 (contactHessians pair)) :
    BlockContactGraphSupported contacts
      (blockContactHessianSum contacts contactHessians) := by
  intro p q hpq hNotPQ hNotQP
  simp only [blockContactHessianSum]
  apply Finset.sum_eq_zero
  intro pair hpair
  exact blockPairSupported_contactGraph contacts pair.1 pair.2
    (contactHessians pair) (Or.inl hpair) (hPairs pair hpair)
    p q hpq hNotPQ hNotQP

/-- The assembled rod-plus-contact Hessian has only the path edges and
declared contact edges as possible off-diagonal node-block couplings. -/
theorem blockPathContactSupported_of_assembled_pair_contacts
    {n d : ℕ}
    (contacts : Finset (Fin n × Fin n))
    {A : Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ}
    (rodHessian : BlockPathBanded A)
    (contactHessians :
      Fin n × Fin n → Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ)
    (hPairs : ∀ pair, pair ∈ contacts →
      BlockPairSupported pair.1 pair.2 (contactHessians pair)) :
    BlockPathContactSupported contacts
      (A + blockContactHessianSum contacts contactHessians) := by
  exact blockPathBanded_add_blockContactGraphSupported contacts
    rodHessian
    (blockContactHessianSum_supported contacts contactHessians hPairs)



/-- A general interaction Hessian is supported on a finite set of node
blocks when every row or column outside that set vanishes. This supports
interactions involving more than two nodes, such as segment-segment contact. -/
def BlockInteractionHessianSupported {n d : ℕ}
    (support : Finset (Fin n))
    (A : Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ) : Prop :=
  ∀ p q, p.1 ∉ support ∨ q.1 ∉ support → A p q = 0

/-- The graph clique condition required to represent every possible
off-diagonal coupling within one finite interaction support. -/
def BlockSupportClique {n : ℕ}
    (contacts : Finset (Fin n × Fin n))
    (support : Finset (Fin n)) : Prop :=
  ∀ i j, i ≠ j → i ∈ support → j ∈ support →
    (i, j) ∈ contacts ∨ (j, i) ∈ contacts

/-- If an interaction Hessian is supported on a finite set of node blocks,
then its off-diagonal couplings are contained in any contact graph that
contains the clique on that support. For a segment-segment interaction,
support may contain the endpoints of both segments. -/
theorem blockInteractionHessianSupported_contactGraph
    {n d : ℕ}
    (contacts : Finset (Fin n × Fin n))
    (support : Finset (Fin n))
    (A : Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ)
    (hSupport : BlockInteractionHessianSupported support A)
    (hClique : BlockSupportClique contacts support) :
    BlockContactGraphSupported contacts A := by
  intro p q hpq hNotPQ hNotQP
  have hRemote : p.1 ∉ support ∨ q.1 ∉ support := by
    by_cases hp : p.1 ∈ support
    · by_cases hq : q.1 ∈ support
      · rcases hClique p.1 q.1 hpq hp hq with h | h
        · exact (hNotPQ h).elim
        · exact (hNotQP h).elim
      · exact Or.inr hq
    · exact Or.inl hp
  exact hSupport p q hRemote

/-- With two nodes there are no off-stencil node pairs, so every block
matrix satisfies the path-banded predicate. -/
example (A : Matrix (Fin 2 × Fin 6) (Fin 2 × Fin 6) ℝ) :
    BlockPathBanded A := by
  intro p q hFar
  rcases hFar with h | h <;> omega

/-- A concrete block matrix with diagonal and nearest-neighbor node
couplings, used for small finite-path stencil examples. -/
def blockPathStencilMatrix {n d : ℕ} :
    Matrix (Fin n × Fin d) (Fin n × Fin d) ℝ :=
  fun p q =>
    if p.1.val = q.1.val ∨ p.1.val + 1 = q.1.val ∨
        q.1.val + 1 = p.1.val then 1 else 0

/-- The concrete nearest-neighbor block stencil is path-banded. -/
theorem blockPathStencilMatrix_pathBanded {n d : ℕ} :
    BlockPathBanded (blockPathStencilMatrix (n := n) (d := d)) := by
  intro p q hFar
  have hNoSupport :
      ¬ (p.1.val = q.1.val ∨ p.1.val + 1 = q.1.val ∨
          q.1.val + 1 = p.1.val) := by
    intro hSupport
    rcases hSupport with hEq | hEq | hEq <;> omega
  simp [blockPathStencilMatrix, hNoSupport]

/-- Explicit two-edge path stencil (three nodes). -/
example :
    BlockPathBanded (blockPathStencilMatrix (n := 3) (d := 6)) :=
  blockPathStencilMatrix_pathBanded

/-- Explicit multi-edge path stencil (four nodes). -/
example :
    BlockPathBanded (blockPathStencilMatrix (n := 4) (d := 6)) :=
  blockPathStencilMatrix_pathBanded

/-- First-edge source boundary for a three-node path. -/
example : pathEdgeSource (0 : Fin 2) = (0 : Fin 3) := by rfl

/-- Last-edge target boundary for a three-node path. -/
example : pathEdgeTarget (1 : Fin 2) = (2 : Fin 3) := by rfl

/-- First-edge source boundary for a four-node path. -/
example : pathEdgeSource (0 : Fin 3) = (0 : Fin 4) := by rfl

/-- Last-edge target boundary for a four-node path. -/
example : pathEdgeTarget (2 : Fin 3) = (3 : Fin 4) := by rfl

end MorphoPhysics.Rods
