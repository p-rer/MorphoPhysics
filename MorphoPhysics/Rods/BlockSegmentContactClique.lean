import MorphoPhysics.Rods.BlockLocalHypergraph

namespace MorphoPhysics.Rods

noncomputable section

/-- The undirected clique induced by a finite node support, stored once per
unordered pair by retaining only pairs with increasing node indices. -/
def blockContactCliqueEdges {n : ℕ}
    (support : Finset (Fin n)) : Finset (Fin n × Fin n) :=
  (support.product support).filter (fun pair => pair.1.val < pair.2.val)

/-- Every two distinct nodes in a finite support occur in the canonical
undirected clique edge set in one orientation. -/
theorem blockContactCliqueEdges_isClique
    {n : ℕ} (support : Finset (Fin n)) :
    BlockSupportClique (blockContactCliqueEdges support) support := by
  intro i j hij hi hj
  have hval : i.val ≠ j.val := by
    intro h
    apply hij
    exact Fin.ext h
  by_cases hlt : i.val < j.val
  · left
    exact Finset.mem_filter.mpr
      ⟨Finset.mem_product.mpr ⟨hi, hj⟩, hlt⟩
  · right
    have hgt : j.val < i.val := by omega
    exact Finset.mem_filter.mpr
      ⟨Finset.mem_product.mpr ⟨hj, hi⟩, hgt⟩

/-- The conservative node support of a frictionless segment-segment
interaction: the two endpoints of each segment. Repeated endpoint indices
are deduplicated by the finite-set representation. -/
def segmentSegmentContactSupport {n : ℕ}
    (leftStart leftEnd rightStart rightEnd : Fin n) : Finset (Fin n) :=
  {leftStart, leftEnd, rightStart, rightEnd}

/-- The six-or-fewer undirected node couplings induced by a segment-pair
support form a clique on its unique endpoint nodes. -/
theorem segmentSegmentContactSupport_isClique
    {n : ℕ}
    (leftStart leftEnd rightStart rightEnd : Fin n) :
    BlockSupportClique
      (blockContactCliqueEdges
        (segmentSegmentContactSupport leftStart leftEnd rightStart rightEnd))
      (segmentSegmentContactSupport leftStart leftEnd rightStart rightEnd) :=
  blockContactCliqueEdges_isClique
    (segmentSegmentContactSupport leftStart leftEnd rightStart rightEnd)

/-- A local energy supported on the four endpoints of a segment pair has
off-diagonal Hessian couplings only on the corresponding undirected clique.
This is a structural support statement; it does not assert that a particular
closest-feature or friction law is differentiable. -/
theorem segmentSegmentContactPotential_contactGraphSupported
    {n d : ℕ}
    (leftStart leftEnd rightStart rightEnd : Fin n)
    (potential :
      (segmentSegmentContactSupport leftStart leftEnd rightStart rightEnd →
        (Fin d → ℝ)) → ℝ)
    (x : BlockState n d) :
    BlockContactGraphSupported
      (blockContactCliqueEdges
        (segmentSegmentContactSupport leftStart leftEnd rightStart rightEnd))
      (fun p q => mixedBlockCoordinateDerivative
        (blockLocalPotential
          (segmentSegmentContactSupport leftStart leftEnd rightStart rightEnd)
          potential) x p.1 p.2 q.1 q.2) := by
  exact blockInteractionHessianSupported_contactGraph
    (blockContactCliqueEdges
      (segmentSegmentContactSupport leftStart leftEnd rightStart rightEnd))
    (segmentSegmentContactSupport leftStart leftEnd rightStart rightEnd)
    _
    (blockLocalPotentialHessian_supported
      (segmentSegmentContactSupport leftStart leftEnd rightStart rightEnd)
      potential x)
    (segmentSegmentContactSupport_isClique
      leftStart leftEnd rightStart rightEnd)

end

end MorphoPhysics.Rods
