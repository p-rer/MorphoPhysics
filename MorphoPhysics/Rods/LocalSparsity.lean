import Mathlib

namespace MorphoPhysics.Rods

/-- A node-ordered matrix has the path-graph Hessian stencil when all
blocks farther than one node apart vanish. -/
def PathBanded {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  ∀ i j, (i.val + 1 < j.val ∨ j.val + 1 < i.val) → A i j = 0

/-- A global matrix contribution assembled from one edge is supported
only on the two endpoint node blocks of that edge. -/
def EdgeSupported {n : ℕ} (edge : Fin (n - 1))
    (A : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  ∀ i j,
    ((i.val ≠ edge.val ∧ i.val ≠ edge.val + 1) ∨
      (j.val ≠ edge.val ∧ j.val ≠ edge.val + 1)) →
    A i j = 0

/-- Every two-endpoint edge contribution has the path Hessian stencil. -/
theorem edgeSupported_pathBanded
    {n : ℕ} {edge : Fin (n - 1)}
    {A : Matrix (Fin n) (Fin n) ℝ}
    (hEdge : EdgeSupported edge A) :
    PathBanded A := by
  intro i j hij
  apply hEdge i j
  by_cases hi0 : i.val = edge.val
  · by_cases hi1 : i.val = edge.val + 1
    · omega
    · right
      constructor <;> omega
  · by_cases hi1 : i.val = edge.val + 1
    · right
      constructor <;> omega
    · left
      exact ⟨hi0, hi1⟩

/-- The path-banded pattern is closed under addition. -/
theorem pathBanded_add
    {n : ℕ} {A B : Matrix (Fin n) (Fin n) ℝ}
    (hA : PathBanded A) (hB : PathBanded B) :
    PathBanded (A + B) := by
  intro i j hij
  simp [hA i j hij, hB i j hij]

/-- A finite sum of edge-local Hessian contributions remains path-banded.
This theorem concerns support of the assembled matrices; it does not
derive the edge Hessian from differentiability of an energy function. -/
/-- Pointwise matrix assembly of the edge contributions. -/
def edgeMatrixSum {n : ℕ}
    (edgeHessians : Fin (n - 1) → Matrix (Fin n) (Fin n) ℝ) :
    Matrix (Fin n) (Fin n) ℝ :=
  fun i j => ∑ edge, edgeHessians edge i j

/-- The pointwise assembly agrees with the finite matrix sum. -/
theorem edgeMatrixSum_eq_sum
    {n : ℕ}
    (edgeHessians : Fin (n - 1) → Matrix (Fin n) (Fin n) ℝ) :
    edgeMatrixSum edgeHessians = ∑ edge, edgeHessians edge := by
  ext i j
  simp [edgeMatrixSum]

/-- A finite sum of edge-local Hessian contributions remains path-banded.
This theorem concerns support of the assembled matrices; it does not
derive the edge Hessian from differentiability of an energy function. -/
theorem sum_edgeSupported_pathBanded
    {n : ℕ}
    (edgeHessians : Fin (n - 1) → Matrix (Fin n) (Fin n) ℝ)
    (hEdges : ∀ edge, EdgeSupported edge (edgeHessians edge)) :
    PathBanded (edgeMatrixSum edgeHessians) := by
  intro i j hij
  simp only [edgeMatrixSum]
  apply Finset.sum_eq_zero
  intro edge _
  exact edgeSupported_pathBanded (hEdges edge) i j hij

end MorphoPhysics.Rods
