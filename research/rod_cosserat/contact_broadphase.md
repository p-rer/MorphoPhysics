# Segment broad-phase reference

## Scope

This increment adds a conservative uniform spatial-hash broad phase for capsule-like rod segments. It builds on the frictionless segment-contact narrow-phase reference in `experiments/strand_dynamics/cosserat_contact.py`; it does not change the contact energy, Newton assembly, or contact solve.

The broad phase answers only whether two conservative bounds may overlap. It does not establish geometric contact, calculate a contact normal, or resolve non-penetration and friction. The narrow phase remains responsible for closest-feature queries and for rejecting degenerate or non-smooth configurations.

## Bounds

For a segment with endpoint positions \(x_a,x_b\), effective radius \(r\), and optional non-negative skin \(s\), its static AABB is

\[
B=\operatorname{AABB}(x_a,x_b)\oplus[-(r+s),r+s]^3.
\]

When previous endpoint positions are supplied, the bound encloses both endpoint configurations before applying the radius and skin. If each endpoint moves linearly over the step, the convex hull of the previous and current endpoint positions encloses every intermediate segment configuration. This swept bound is conservative for linear endpoint motion; it is not a continuous-collision time-of-impact calculation and does not account for curved trajectories within the step.

The AABBs are treated as closed sets. Bounds that touch on a cell plane are therefore candidates rather than being discarded as separated.

## Candidate generation

`brute_force_aabb_candidates` is the exhaustive reference implementation. `spatial_hash_aabb_candidates` maps each AABB to every integer grid cell intersected by its closed bounds, generates unordered pairs from shared cells, removes duplicate pairs, and applies an exact AABB-overlap filter. `sweep_and_prune_aabb_candidates` provides a deterministic one-axis sweep baseline: it sorts bounds by minimum x, expires active intervals whose maximum x is strictly before the current minimum, and filters remaining pairs on all three axes.

A primitive whose spatial-hash cell coverage exceeds `max_cells_per_primitive` is not expanded into a potentially unbounded number of grid entries. Instead, it is compared directly against all other bounds. This fallback retains completeness but may approach quadratic work when many primitives are oversized. The integer cell key is a full three-component tuple; no lossy hash-coordinate packing is used.

Topological exclusions are explicit through `excluded_pairs`. No adjacency rule is imposed implicitly because the appropriate self-collision exclusion depends on the object topology and contact model.

Optional collision group and mask bitfields provide a separate bilateral category filter. A pair (i, j) is permitted only when both `groups[i] & masks[j]` and `groups[j] & masks[i]` are nonzero. Both arrays must contain one non-negative integer per AABB and must be supplied together. This metadata controls pair eligibility only; it is not a physical material parameter or a substitute for topology-specific exclusions.

## Verification and experiment

`tests/test_contact_broadphase.py` checks endpoint/radius bounds, swept bounds, cell-plane touching, deterministic randomized equivalence with the exhaustive oracle, geometric capsule-contact recall on fixed-feature segment pairs, sweep-and-prune equivalence, explicit topology exclusions, bilateral collision group/mask filtering, invalid inputs, and the oversized-primitive fallback.

The benchmark runner builds four reproducible swept-segment distributions:

- `uniform`: segment centers, orientations, lengths, and radii sampled over a bounded uniform domain.
- `clustered`: segment centers concentrated around four spatial clusters.
- `x_projection_dense`: segment AABBs concentrated in x while distributed along y/z, stressing the fixed x-axis sweep active set.
- `nonuniform`: log-uniform segment half-lengths and radii, exercising broad size variation and the spatial-hash oversized-primitive fallback.

Each case uses the same swept AABBs for exhaustive enumeration, sweep-and-prune, and every spatial-hash cell size. Candidate-set equality is required before timings are returned. Candidate fraction, median time, and speed ratio are recorded per distribution; these are algorithmic measurements for the seeded synthetic fixtures, not hardware-independent guarantees.

Run the deterministic comparison with:

```bash
python -m experiments.strand_dynamics.run_contact_broadphase \
  --counts 64 256 512 \
  --distributions uniform clustered x_projection_dense nonuniform \
  --seed 1729 --cell-sizes 0.25 0.5 1.0 2.0 --repeats 5 \
  --output build/contact-broadphase.json
```

The benchmark compares sweep-and-prune with the exhaustive oracle and sweeps several spatial-hash cell sizes for each distribution. It reports the candidate count, fraction of all possible pairs, and median broad-phase runtime for each method. The candidate set must match the exhaustive oracle exactly before timing results are emitted, and changing the spatial-hash cell size must not change the candidate set. These measurements characterize only the broad phase and the specified synthetic distributions; they do not measure actual contact recall for arbitrary geometry or end-to-end simulation performance.

## Limitations and next work

- The current primitive is a segment with an isotropic radius, not a director-dependent Cosserat cross-section.
- The swept bound is conservative under linear endpoint interpolation but is not a CCD solver and does not return time of impact.
- Group/mask bitfields filter pairs by collision category, but object-level policies and topology-specific adjacency generation remain caller responsibilities.
- There is no persistent contact state, contact manifold, friction, or non-penetration constraint layer.
- Spatial-hash cell size is a numerical acceleration parameter. Its effect on candidate count and runtime must be measured across length/radius distributions rather than treated as a material parameter.
- Sweep-and-prune can degrade to quadratic work when x-axis projections are dense; axis selection or a BVH remains a follow-up.
- Dense clusters and oversized bounds can still produce quadratic candidate work in the spatial hash.
