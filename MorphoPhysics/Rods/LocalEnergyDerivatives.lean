import MorphoPhysics.Rods.LocalSparsity

namespace MorphoPhysics.Rods

/-- Replace one scalar node degree of freedom while leaving all other
coordinates unchanged. -/
def coordinateUpdate {n : ℕ} (x : Fin n → ℝ) (i : Fin n) (value : ℝ) :
    Fin n → ℝ :=
  Function.update x i value

/-- Updating coordinate j cannot change the value at a distinct coordinate k. -/
lemma coordinateUpdate_apply_of_ne
    {n : ℕ} (x : Fin n → ℝ) (i k : Fin n) (value : ℝ)
    (hik : i ≠ k) :
    coordinateUpdate x i value k = x k := by
  classical
  simp [coordinateUpdate, Function.update, hik]

/-- Two successive coordinate updates agree at k with the update of i alone
whenever the intermediate update at j does not target k. -/
lemma coordinateUpdate_update_apply
    {n : ℕ} (x : Fin n → ℝ) (i j k : Fin n) (s t : ℝ)
    (hjk : j ≠ k) :
    coordinateUpdate (coordinateUpdate x j s) i t k =
      coordinateUpdate x i t k := by
  classical
  by_cases hki : k = i
  · simp [coordinateUpdate, Function.update, hki]
  · have hkj : k ≠ j := by
      intro h
      exact hjk h.symm
    simp [coordinateUpdate, Function.update, hki, hkj]

/-- A scalar pair potential depends on a state only through two selected
node coordinates. The pair is not required to be adjacent; that distinction
is supplied by the path-edge constructors below. -/
def edgePotential
    {n : ℕ} (potential : ℝ → ℝ → ℝ) (a b : Fin n)
    (x : Fin n → ℝ) : ℝ :=
  potential (x a) (x b)

/-- Coordinate partial derivative, defined by varying one state coordinate. -/
def firstCoordinateDerivative
    {n : ℕ} (energy : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ) (i : Fin n) : ℝ :=
  deriv (fun t => energy (coordinateUpdate x i t)) (x i)

/-- Iterated mixed coordinate partial derivative. The first argument is
differentiated first, followed by the second argument. -/
def mixedCoordinateDerivative
    {n : ℕ} (energy : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ)
    (i j : Fin n) : ℝ :=
  deriv (fun s => firstCoordinateDerivative energy (coordinateUpdate x j s) i)
    (x j)

/-- Varying a coordinate outside a pair leaves its first partial derivative
identically zero. This conclusion follows from constancy and does not require
a smoothness assumption on the potential. -/
theorem edgePotential_firstDerivative_eq_zero_of_remote
    {n : ℕ} (potential : ℝ → ℝ → ℝ) (a b : Fin n)
    (x : Fin n → ℝ) (i : Fin n)
    (hia : i ≠ a) (hib : i ≠ b) :
    firstCoordinateDerivative (edgePotential potential a b) x i = 0 := by
  unfold firstCoordinateDerivative
  have hfun :
      (fun t => edgePotential potential a b (coordinateUpdate x i t)) =
        fun _ : ℝ => edgePotential potential a b x := by
    funext t
    simp [edgePotential, coordinateUpdate, Function.update, Ne.symm hia, Ne.symm hib]
  rw [hfun]
  simp

/-- If j is not an endpoint of an edge and i is one of its endpoints, then
changing j does not change the first derivative with respect to i. This is
the calculus step that converts locality of the energy into locality of the
mixed derivative. -/
theorem edgePotential_firstDerivative_update_remote
    {n : ℕ} (potential : ℝ → ℝ → ℝ) (a b : Fin n)
    (x : Fin n → ℝ) (i j : Fin n) (s : ℝ)
    (hi : i = a ∨ i = b) (hja : j ≠ a) (hjb : j ≠ b) :
    firstCoordinateDerivative (edgePotential potential a b)
      (coordinateUpdate x j s) i =
    firstCoordinateDerivative (edgePotential potential a b) x i := by
  have hpoint : coordinateUpdate x j s i = x i := by
    rcases hi with hi | hi
    · rw [hi]
      exact coordinateUpdate_apply_of_ne x j a s hja
    · rw [hi]
      exact coordinateUpdate_apply_of_ne x j b s hjb
  have hfun :
      (fun t => edgePotential potential a b
        (coordinateUpdate (coordinateUpdate x j s) i t)) =
      (fun t => edgePotential potential a b (coordinateUpdate x i t)) := by
    funext t
    simp only [edgePotential]
    rw [coordinateUpdate_update_apply x i j a s t hja]
    rw [coordinateUpdate_update_apply x i j b s t hjb]
  unfold firstCoordinateDerivative
  rw [hpoint, hfun]

/-- A pair-local energy has zero mixed partial whenever at least one
differentiated coordinate lies outside the pair's support. -/
theorem edgePotential_mixedDerivative_eq_zero_of_remote
    {n : ℕ} (potential : ℝ → ℝ → ℝ) (a b : Fin n)
    (x : Fin n → ℝ) (i j : Fin n)
    (hRemote :
      (i ≠ a ∧ i ≠ b) ∨ (j ≠ a ∧ j ≠ b)) :
    mixedCoordinateDerivative (edgePotential potential a b) x i j = 0 := by
  unfold mixedCoordinateDerivative
  rcases hRemote with hI | hJ
  · have hconst :
        (fun s => firstCoordinateDerivative (edgePotential potential a b)
          (coordinateUpdate x j s) i) =
        fun _ : ℝ => 0 := by
      funext s
      exact edgePotential_firstDerivative_eq_zero_of_remote
        potential a b (coordinateUpdate x j s) i hI.1 hI.2
    rw [hconst]
    simp
  · by_cases hi : i = a ∨ i = b
    · have hconst :
          (fun s => firstCoordinateDerivative (edgePotential potential a b)
            (coordinateUpdate x j s) i) =
          fun _ : ℝ => firstCoordinateDerivative
            (edgePotential potential a b) x i := by
        funext s
        exact edgePotential_firstDerivative_update_remote
          potential a b x i j s hi hJ.1 hJ.2
      rw [hconst]
      simp
    · have hI : i ≠ a ∧ i ≠ b := by
        constructor
        · intro h
          exact hi (Or.inl h)
        · intro h
          exact hi (Or.inr h)
      have hconst :
          (fun s => firstCoordinateDerivative (edgePotential potential a b)
            (coordinateUpdate x j s) i) =
          fun _ : ℝ => 0 := by
        funext s
        exact edgePotential_firstDerivative_eq_zero_of_remote
          potential a b (coordinateUpdate x j s) i hI.1 hI.2
      rw [hconst]
      simp

/-- The iterated coordinate Hessian of one pair-local energy. -/
def edgePotentialHessian
    {n : ℕ} (potential : ℝ → ℝ → ℝ) (x : Fin n → ℝ)
    (a b : Fin n) : Matrix (Fin n) (Fin n) ℝ :=
  fun i j => mixedCoordinateDerivative (edgePotential potential a b) x i j

/-- Matrix support associated with an energy depending on only two node
coordinates. It permits the two diagonal entries and the two cross entries. -/
def PairSupported
    {n : ℕ} (a b : Fin n) (A : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  ∀ i j, (i ≠ a ∧ i ≠ b) ∨ (j ≠ a ∧ j ≠ b) → A i j = 0

/-- The pair-local calculus theorem implies the corresponding matrix support
condition; no symmetry or positive-definiteness claim is made. -/
theorem edgePotentialHessian_pairSupported
    {n : ℕ} (potential : ℝ → ℝ → ℝ) (x : Fin n → ℝ)
    (a b : Fin n) :
    PairSupported a b (edgePotentialHessian potential x a b) := by
  intro i j hRemote
  exact edgePotential_mixedDerivative_eq_zero_of_remote
    potential a b x i j hRemote

/-- The first node of a finite path edge. -/
def pathEdgeSource {n : ℕ} (edge : Fin (n - 1)) : Fin n :=
  ⟨edge.val, by omega⟩

/-- The second node of a finite path edge. -/
def pathEdgeTarget {n : ℕ} (edge : Fin (n - 1)) : Fin n :=
  ⟨edge.val + 1, by omega⟩

/-- The local Hessian contribution of one path edge. -/
def pathEdgePotentialHessian
    {n : ℕ} (potentials : Fin (n - 1) → ℝ → ℝ → ℝ)
    (x : Fin n → ℝ) (edge : Fin (n - 1)) :
    Matrix (Fin n) (Fin n) ℝ :=
  edgePotentialHessian (potentials edge) x
    (pathEdgeSource edge) (pathEdgeTarget edge)

/-- A differentiable pair-local path-edge energy contributes only to its two
endpoint node rows and columns. -/
theorem pathEdgePotentialHessian_edgeSupported
    {n : ℕ} (potentials : Fin (n - 1) → ℝ → ℝ → ℝ)
    (x : Fin n → ℝ) (edge : Fin (n - 1)) :
    EdgeSupported edge (pathEdgePotentialHessian potentials x edge) := by
  intro i j hRemote
  have hPair := edgePotentialHessian_pairSupported
    (potentials edge) x (pathEdgeSource edge) (pathEdgeTarget edge)
  apply hPair
  rcases hRemote with hI | hJ
  · left
    constructor
    · intro hEq
      apply hI.1
      simpa [pathEdgeSource] using congrArg Fin.val hEq
    · intro hEq
      apply hI.2
      simpa [pathEdgeTarget] using congrArg Fin.val hEq
  · right
    constructor
    · intro hEq
      apply hJ.1
      simpa [pathEdgeSource] using congrArg Fin.val hEq
    · intro hEq
      apply hJ.2
      simpa [pathEdgeTarget] using congrArg Fin.val hEq

/-- Assembly of the local path-edge Hessian contributions. -/
def pathEdgeHessianSum
    {n : ℕ} (potentials : Fin (n - 1) → ℝ → ℝ → ℝ)
    (x : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  edgeMatrixSum (pathEdgePotentialHessian potentials x)

/-- The assembled Hessian contributions of local path energies preserve
the path-banded stencil. The theorem concerns the sum of local Hessian
contributions; it does not conflate sparsity with SPD or solver convergence. -/
theorem pathEdgeHessianSum_pathBanded
    {n : ℕ} (potentials : Fin (n - 1) → ℝ → ℝ → ℝ)
    (x : Fin n → ℝ) :
    PathBanded (pathEdgeHessianSum potentials x) := by
  unfold pathEdgeHessianSum
  apply sum_edgeSupported_pathBanded
  intro edge
  exact pathEdgePotentialHessian_edgeSupported potentials x edge

/-- A contact graph permits matrix entries on its diagonal and on its
declared directed or reverse-directed contact pairs. -/
def ContactGraphSupported
    {n : ℕ} (contacts : Finset (Fin n × Fin n))
    (A : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  ∀ i j, i ≠ j → (i, j) ∉ contacts → (j, i) ∉ contacts → A i j = 0

/-- A pair-local contact energy contributes off-diagonal Hessian entries only
between the two nodes in its declared contact pair. Diagonal entries remain
permitted independently of the contact graph. -/
theorem pairSupported_contactGraph
    {n : ℕ} (contacts : Finset (Fin n × Fin n))
    (a b : Fin n) (A : Matrix (Fin n) (Fin n) ℝ)
    (hDistinct : a ≠ b)
    (hContact : (a, b) ∈ contacts ∨ (b, a) ∈ contacts)
    (hPair : PairSupported a b A) :
    ContactGraphSupported contacts A := by
  intro i j hij hNotIJ hNotJI
  by_cases hiA : i = a
  · have hi : i = a ∨ i = b := Or.inl hiA
    by_cases hjA : j = a
    · have hj : j = a ∨ j = b := Or.inl hjA
      subst i
      subst j
      exact (hij rfl).elim
    · by_cases hjB : j = b
      · have hj : j = a ∨ j = b := Or.inr hjB
        subst i
        subst j
        rcases hContact with hAB | hBA
        · exact hNotIJ (by simpa using hAB)
        · exact hNotJI (by simpa using hBA)
      · have hZero := hPair i j (Or.inr ⟨hjA, hjB⟩)
        exact (hNotIJ (by simp [hiA, hjB]))? -- placeholder
  · by_cases hiB : i = b
    · have hi : i = a ∨ i = b := Or.inr hiB
      by_cases hjA : j = a
      · have hj : j = a ∨ j = b := Or.inl hjA
        subst i
        subst j
        rcases hContact with hAB | hBA
        · exact hNotJI (by simpa using hAB)
        · exact hNotIJ (by simpa using hBA)
      · by_cases hjB : j = b
        · have hj : j = a ∨ j = b := Or.inr hjB
          subst i
          subst j
          exact (hij rfl).elim
        · have hZero := hPair i j (Or.inl ⟨hiA, hiB⟩)
          exact (hNotIJ (by simp [hiB, hjA]))? -- placeholder
    · have hZero := hPair i j (Or.inl ⟨hiA, hiB⟩)
      exact (hNotIJ (by simp [hiA, hiB]))? -- placeholder

/-- Contact-graph sparsity is closed under finite sums and therefore supports
assembly of multiple independent contact contributions. -/
theorem contactGraphSupported_add
    {n : ℕ} (contacts : Finset (Fin n × Fin n))
    {A B : Matrix (Fin n) (Fin n) ℝ}
    (hA : ContactGraphSupported contacts A)
    (hB : ContactGraphSupported contacts B) :
    ContactGraphSupported contacts (A + B) := by
  intro i j hij hNotIJ hNotJI
  simp [hA i j hij hNotIJ hNotJI, hB i j hij hNotIJ hNotJI]

end MorphoPhysics.Rods
