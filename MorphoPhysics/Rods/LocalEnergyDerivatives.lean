import MorphoPhysics.Rods.LocalSparsity

namespace MorphoPhysics.Rods

noncomputable section

/-- Replace one scalar node degree of freedom while leaving all other
coordinates unchanged. -/
def coordinateUpdate {n : ℕ} (x : Fin n → ℝ) (i : Fin n) (value : ℝ) :
    Fin n → ℝ :=
  Function.update x i value

/-- Updating coordinate i cannot change the value at a distinct coordinate k. -/
lemma coordinateUpdate_apply_of_ne
    {n : ℕ} (x : Fin n → ℝ) (i k : Fin n) (value : ℝ)
    (hik : i ≠ k) :
    coordinateUpdate x i value k = x k := by
  classical
  have hki : k ≠ i := Ne.symm hik
  simp [coordinateUpdate, Function.update, hki]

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

/-- A coordinate outside the support of a pair potential has zero first
partial derivative. The result follows from constancy and requires no
smoothness hypothesis on the potential. -/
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

/-- If j is not an endpoint of a pair and i is one of its endpoints, changing
j does not change the first derivative with respect to i. This is the
calculus step converting locality of the energy into locality of the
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

/-- Pair-local calculus implies the corresponding matrix support condition.
No symmetry or positive-definiteness claim is made. -/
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

/-- A path-edge energy contributes only to its two endpoint node rows and
columns. -/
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

/-- The assembled local path-edge Hessian contributions preserve the
path-banded stencil. This is a sparsity result, not an SPD or convergence
result; the equality with the Hessian of the summed energy requires the
usual termwise second-differentiability assumptions. -/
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
    (hContact : (a, b) ∈ contacts ∨ (b, a) ∈ contacts)
    (hPair : PairSupported a b A) :
    ContactGraphSupported contacts A := by
  intro i j hij hNotIJ hNotJI
  by_cases hiA : i = a
  · subst i
    by_cases hjA : j = a
    · subst j
      exact (hij rfl).elim
    · by_cases hjB : j = b
      · subst j
        rcases hContact with hAB | hBA
        · exact (hNotIJ (by simpa using hAB)).elim
        · exact (hNotJI (by simpa using hBA)).elim
      · exact hPair a j (Or.inr ⟨hjA, hjB⟩)
  · by_cases hiB : i = b
    · subst i
      by_cases hjA : j = a
      · subst j
        rcases hContact with hAB | hBA
        · exact (hNotJI (by simpa using hAB)).elim
        · exact (hNotIJ (by simpa using hBA)).elim
      · by_cases hjB : j = b
        · subst j
          exact (hij rfl).elim
        · exact hPair b j (Or.inr ⟨hjA, hjB⟩)
    · exact hPair i j (Or.inl ⟨hiA, hiB⟩)

/-- A contact-pair potential has the corresponding contact-graph sparsity. -/
theorem edgePotentialHessian_contactGraph
    {n : ℕ} (contacts : Finset (Fin n × Fin n))
    (potential : ℝ → ℝ → ℝ) (x : Fin n → ℝ) (a b : Fin n)
    (hContact : (a, b) ∈ contacts ∨ (b, a) ∈ contacts) :
    ContactGraphSupported contacts (edgePotentialHessian potential x a b) :=
  pairSupported_contactGraph contacts a b _
    hContact (edgePotentialHessian_pairSupported potential x a b)

/-- Contact-graph sparsity is closed under addition. -/
theorem contactGraphSupported_add
    {n : ℕ} (contacts : Finset (Fin n × Fin n))
    {A B : Matrix (Fin n) (Fin n) ℝ}
    (hA : ContactGraphSupported contacts A)
    (hB : ContactGraphSupported contacts B) :
    ContactGraphSupported contacts (A + B) := by
  intro i j hij hNotIJ hNotJI
  simp [hA i j hij hNotIJ hNotJI, hB i j hij hNotIJ hNotJI]

/-- A finite sum of state-dependent energy contributions. -/
def finiteEnergySum
    {n : ℕ} {ι : Type*} (terms : Finset ι)
    (localEnergies : ι → (Fin n → ℝ) → ℝ) :
    (Fin n → ℝ) → ℝ :=
  fun x => ∑ e ∈ terms, localEnergies e x

/-- The mixed coordinate derivative of a finite energy sum is the sum of
the mixed coordinate derivatives of its terms. The inner-coordinate
differentiability assumption is stated for every state on the outer
coordinate line so that the first-derivative identity holds as a function
near (and not merely at) the point where the outer derivative is taken.
The outer assumption is the corresponding differentiability of each
termwise first derivative at the base point. These are sufficient
termwise second-derivative hypotheses; they are not claimed to be minimal. -/
theorem mixedCoordinateDerivative_finiteEnergySum
    {n : ℕ} {ι : Type*} (terms : Finset ι)
    (localEnergies : ι → (Fin n → ℝ) → ℝ)
    (x : Fin n → ℝ) (i j : Fin n)
    (hInner : ∀ (s : ℝ) (e : ι),
      e ∈ terms →
        DifferentiableAt ℝ
          (fun t => localEnergies e
            (coordinateUpdate (coordinateUpdate x j s) i t))
          (coordinateUpdate x j s i))
    (hOuter : ∀ (e : ι), e ∈ terms →
      DifferentiableAt ℝ
        (fun s => firstCoordinateDerivative (localEnergies e)
          (coordinateUpdate x j s) i)
        (x j)) :
    mixedCoordinateDerivative (finiteEnergySum terms localEnergies) x i j =
      ∑ e ∈ terms,
        mixedCoordinateDerivative (localEnergies e) x i j := by
  unfold mixedCoordinateDerivative
  have hFirst (s : ℝ) :
      firstCoordinateDerivative (finiteEnergySum terms localEnergies)
        (coordinateUpdate x j s) i =
      ∑ e ∈ terms,
        firstCoordinateDerivative (localEnergies e)
          (coordinateUpdate x j s) i := by
    unfold firstCoordinateDerivative finiteEnergySum
    exact deriv_fun_sum (fun e he => hInner s e he)
  calc
    deriv
        (fun s => firstCoordinateDerivative
          (finiteEnergySum terms localEnergies)
          (coordinateUpdate x j s) i) (x j)
        =
      deriv
        (fun s => ∑ e ∈ terms,
          firstCoordinateDerivative (localEnergies e)
            (coordinateUpdate x j s) i) (x j) := by
          exact congrArg (fun f : ℝ → ℝ => deriv f (x j))
            (funext hFirst)
    _ = ∑ e ∈ terms,
        deriv
          (fun s => firstCoordinateDerivative (localEnergies e)
            (coordinateUpdate x j s) i) (x j) := by
          exact deriv_fun_sum (fun e he => hOuter e he)

/-- Scalar pair-potential energy contributed by one edge of a finite path. -/
def pathEdgeEnergyTerm
    {n : ℕ} (potentials : Fin (n - 1) → ℝ → ℝ → ℝ)
    (edge : Fin (n - 1)) (x : Fin n → ℝ) : ℝ :=
  edgePotential (potentials edge)
    (pathEdgeSource edge) (pathEdgeTarget edge) x

/-- Total scalar energy obtained by summing all pair-local path-edge
contributions. -/
def pathEdgeEnergySum
    {n : ℕ} (potentials : Fin (n - 1) → ℝ → ℝ → ℝ) :
    (Fin n → ℝ) → ℝ :=
  finiteEnergySum Finset.univ (pathEdgeEnergyTerm potentials)

/-- Under termwise second-derivative hypotheses, the Hessian obtained by
differentiating the total path energy equals the assembled sum of its local
edge Hessians. This is the missing calculus-to-assembly identity for the
scalar-coordinate path model. -/
theorem pathEdgeEnergySum_hessian_eq_pathEdgeHessianSum
    {n : ℕ} (potentials : Fin (n - 1) → ℝ → ℝ → ℝ)
    (x : Fin n → ℝ) (i j : Fin n)
    (hInner : ∀ (s : ℝ) (edge : Fin (n - 1)),
      DifferentiableAt ℝ
        (fun t => pathEdgeEnergyTerm potentials edge
          (coordinateUpdate (coordinateUpdate x j s) i t))
        (coordinateUpdate x j s i))
    (hOuter : ∀ edge : Fin (n - 1),
      DifferentiableAt ℝ
        (fun s => firstCoordinateDerivative
          (pathEdgeEnergyTerm potentials edge)
          (coordinateUpdate x j s) i)
        (x j)) :
    mixedCoordinateDerivative (pathEdgeEnergySum potentials) x i j =
      pathEdgeHessianSum potentials x i j := by
  have hLocalSum :
      mixedCoordinateDerivative (pathEdgeEnergySum potentials) x i j =
        ∑ edge : Fin (n - 1),
          mixedCoordinateDerivative
            (edgePotential (potentials edge)
              (pathEdgeSource edge) (pathEdgeTarget edge)) x i j := by
    have h := mixedCoordinateDerivative_finiteEnergySum
      (terms := Finset.univ)
      (localEnergies := pathEdgeEnergyTerm potentials)
      (x := x) (i := i) (j := j)
      (by
        intro s edge _
        exact hInner s edge)
      (by
        intro edge _
        exact hOuter edge)
    have hTerm (edge : Fin (n - 1)) :
        pathEdgeEnergyTerm potentials edge =
          edgePotential (potentials edge)
            (pathEdgeSource edge) (pathEdgeTarget edge) := by
      rfl
    calc
      mixedCoordinateDerivative (pathEdgeEnergySum potentials) x i j
          = ∑ edge : Fin (n - 1),
              mixedCoordinateDerivative
                (pathEdgeEnergyTerm potentials edge) x i j := by
                simpa [pathEdgeEnergySum, finiteEnergySum] using h
      _ = ∑ edge : Fin (n - 1),
            mixedCoordinateDerivative
              (edgePotential (potentials edge)
                (pathEdgeSource edge) (pathEdgeTarget edge)) x i j := by
              apply Finset.sum_congr rfl
              intro edge _
              rw [hTerm edge]
  have hMatrixSum :
      pathEdgeHessianSum potentials x i j =
        ∑ edge : Fin (n - 1),
          mixedCoordinateDerivative
            (edgePotential (potentials edge)
              (pathEdgeSource edge) (pathEdgeTarget edge)) x i j := by
    simp [pathEdgeHessianSum, edgeMatrixSum, pathEdgePotentialHessian,
      edgePotentialHessian]
  exact hLocalSum.trans hMatrixSum.symm

/-- The Hessian of the total scalar path energy has the path-banded stencil
whenever the termwise differentiability hypotheses needed to identify it
with the assembled local Hessian sum hold. -/
theorem pathEdgeEnergySum_hessian_pathBanded
    {n : ℕ} (potentials : Fin (n - 1) → ℝ → ℝ → ℝ)
    (x : Fin n → ℝ)
    (hInner : ∀ (s : ℝ) (i j : Fin n) (edge : Fin (n - 1)),
      DifferentiableAt ℝ
        (fun t => pathEdgeEnergyTerm potentials edge
          (coordinateUpdate (coordinateUpdate x j s) i t))
        (coordinateUpdate x j s i))
    (hOuter : ∀ (i j : Fin n) (edge : Fin (n - 1)),
      DifferentiableAt ℝ
        (fun s => firstCoordinateDerivative
          (pathEdgeEnergyTerm potentials edge)
          (coordinateUpdate x j s) i)
        (x j)) :
    PathBanded
      (fun i j => mixedCoordinateDerivative
        (pathEdgeEnergySum potentials) x i j) := by
  intro i j hFar
  change mixedCoordinateDerivative (pathEdgeEnergySum potentials) x i j = 0
  have hInner' : ∀ (s : ℝ) (edge : Fin (n - 1)),
      DifferentiableAt ℝ
        (fun t => pathEdgeEnergyTerm potentials edge
          (coordinateUpdate (coordinateUpdate x j s) i t))
        (coordinateUpdate x j s i) := by
    intro s edge
    exact hInner s i j edge
  have hOuter' : ∀ edge : Fin (n - 1),
      DifferentiableAt ℝ
        (fun s => firstCoordinateDerivative
          (pathEdgeEnergyTerm potentials edge)
          (coordinateUpdate x j s) i)
        (x j) := by
    intro edge
    exact hOuter i j edge
  rw [pathEdgeEnergySum_hessian_eq_pathEdgeHessianSum
    potentials x i j hInner' hOuter']
  exact pathEdgeHessianSum_pathBanded potentials x i j hFar

end

end MorphoPhysics.Rods
