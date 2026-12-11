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

## Full distribution sweep results (2026-12-11)

The full configured sweep completed successfully in GitHub Actions on the Python 3.12 leg (manual `workflow_dispatch`, run [48740617317](https://github.com/p-rer/MorphoPhysics/actions/runs/48740617317)). The runner used GitHub-hosted `ubuntu-latest`; exact hardware identity is not pinned by this repository. The run used seed 1729, 64/256/512 segments, all four distributions, cell sizes 0.25/0.5/1.0/2.0, one warm-up, and five measured repetitions. The `contact-broadphase-sweep` artifact was uploaded successfully (artifact ID `16498674627`). The benchmark's exhaustive closed swept-AABB oracle equality check passed before timing output was written.

The table reports candidate fraction, median elapsed time in milliseconds, and the fastest tested spatial-hash cell size for each case. The speed ratio is exhaustive brute-force time divided by that fastest spatial-hash time.

| Distribution | Segments | Candidate fraction | Brute force (ms) | X-axis SAP (ms) | Best hash cell | Hash (ms) | Brute/hash |
|---|---:|---:|---:|---:|---:|---:|---:|
| uniform | 64 | 0.347% | 6.248 | 1.246 | 0.50 | 0.916 | 6.82x |
| uniform | 256 | 0.254% | 98.464 | 18.616 | 0.50 | 5.642 | 17.45x |
| uniform | 512 | 0.264% | 399.350 | 72.123 | 0.50 | 16.752 | 23.84x |
| clustered | 64 | 12.649% | 7.904 | 3.172 | 2.00 | 4.460 | 1.77x |
| clustered | 256 | 11.544% | 122.024 | 43.279 | 1.00 | 55.767 | 2.19x |
| clustered | 512 | 10.837% | 479.061 | 163.094 | 1.00 | 213.586 | 2.24x |
| x_projection_dense | 64 | 0.744% | 6.468 | 7.328 | 0.50 | 1.150 | 5.63x |
| x_projection_dense | 256 | 0.659% | 104.745 | 115.473 | 0.50 | 9.658 | 10.85x |
| x_projection_dense | 512 | 0.710% | 424.197 | 456.568 | 0.50 | 33.600 | 12.62x |
| nonuniform | 64 | 2.778% | 6.433 | 2.392 | 2.00 | 2.541 | 2.53x |
| nonuniform | 256 | 2.773% | 104.740 | 38.546 | 2.00 | 32.459 | 3.23x |
| nonuniform | 512 | 2.559% | 424.864 | 151.680 | 2.00 | 118.574 | 3.58x |

### Interpretation and limits

- Spatial Hash is the fastest tested method in every case when its cell size is selected from the four tested values, but this is an offline per-case choice, not evidence that one fixed cell size is optimal across workloads.
- For uniform and x-projection-dense scenes, cell size 0.5 is fastest in this sweep. For clustered scenes the best tested size is 1.0 or 2.0; for nonuniform scenes it is 2.0.
- Fixed x-axis SAP is slower than exhaustive enumeration in all three x-projection-dense cases (brute/SAP ratios approximately 0.88–0.93), directly confirming the expected projection-density failure mode. It remains faster than brute force in the uniform, clustered, and nonuniform fixtures.
- Candidate fractions are determined by the conservative swept-AABB oracle, not by exact geometric contacts. A low candidate fraction is not a measurement of contact recall or penetration.
- The measurements characterize this Python implementation and these seeded synthetic scenes on one GitHub-hosted runner. They do not establish C++ performance, hardware-independent speedups, or end-to-end simulation cost.

The subsequent scheduled Python run (run [48742239708](https://github.com/p-rer/MorphoPhysics/actions/runs/48742239708)) also completed successfully and uploaded a second `contact-broadphase-sweep` artifact (ID `16500791633`). Its Python 3.12 benchmark, output verification, and artifact upload steps all succeeded. The 3.10 matrix leg correctly skipped the benchmark step because the workflow scopes the performance sweep to Python 3.12 only.

