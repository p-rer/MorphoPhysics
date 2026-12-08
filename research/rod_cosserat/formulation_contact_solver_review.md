# Rod formulation, contact, and solver literature review (2026-12-08)

## Purpose

This note broadens the rod roadmap beyond the current local nodal Cosserat prototype. The candidate formulations serve different physical regimes and solver architectures; none should be selected solely because it yields a narrow Hessian.

## Formulation families

| Family | Kinematics and constraint | Potential advantage | Main risk or cost | MorphoPhysics role |
|---|---|---|---|---|
| Discrete Elastic Rods (DER) | Centerline vertices, transported material frames, separate twist variables | Efficient graphics-oriented strands; established rest-curvature and twist treatment | Transported-frame position derivatives can be nonlocal in cumulative coordinates | Retain as the baseline for hair/fur and regression |
| Shearable Cosserat / Simo-Reissner | Position and cross-section orientation; axial, shear, bend, and twist strains | Geometrically exact and suitable for finite shear/deformation | Shear locking and constitutive calibration; local sparsity alone does not imply SPD | Candidate for thick strands, tails, and soft slender structures |
| Kirchhoff rod | No transverse shear; tangent constrained to the centerline | Physically appropriate for very slender rods when the shear-free assumption holds | Higher-order spatial interpolation and constraint handling; possible stiffness/conditioning issues | Compare for thin hair-like filaments after a controlled shear-free limit study |
| SE(3) nodal poses with piecewise-linear strain | Nodal poses plus per-element strain-slope variables | Combines configuration-space geometry with local strain reconstruction; published locking-free claims | Additional element variables, condensation/setup cost, and dynamic extension need independent evaluation | High-priority literature candidate, not yet an implementation decision |
| Staggered Cosserat grid | Translation and rotation variables placed at different spatial locations | Can improve local geometric representation and avoid some interpolation choices | Dynamic formulations may produce zero-inertia endpoint rotations and DAE structure | Keep as a distinct alternative for dynamic comparison |

## Relevant literature and interpretation

### Geometrically explicit SE(3) rod with piecewise-linear strain

Xun and Tamadazte (2026), xun2026geometrically, use nodal poses on SE(3) and reconstruct element strain fields with piecewise-linear parameters. The element state includes six strain-slope variables per element. The method reports reduced locking and accurate static equilibrium with relatively few elements, including rod networks. Its main value here is the hybrid configuration/strain representation and the element-local residual/tangent assembly. The extra variables must be counted explicitly, and the published static results must not be interpreted as a dynamic stability or real-time performance guarantee.

### Shear-free Kirchhoff alternative

Armero (2024), armero2024kirchhoff, develops a geometrically exact three-dimensional Kirchhoff element with a G1 Hermite interpolation of the centerline and direct interpolation of transverse directors. The work emphasizes objectivity and the avoidance of spurious self-straining. This is a useful alternative when transverse shear is physically negligible. It is not interchangeable with a shearable Cosserat model: enforcing the Kirchhoff constraint changes the admissible kinematics and the derivative order.

### Rod contact and cross-section geometry

Choi, Klinkel, and Sauer (2022), choi2022frictionless, formulate frictionless beam-to-beam contact for Cosserat rods with unconstrained directors. Their approach uses a surface-to-surface contact formulation, closest-point projection, an active-set strategy, and penalty enforcement. It demonstrates why centerline-only segment distance is not always sufficient when cross-section deformation and contact pressure matter. It is a higher-fidelity reference, not an immediate drop-in replacement for the lightweight segment-segment contact needed by many hair strands.

For the project, contact should remain a separate subsystem with its own broad phase, narrow phase, persistent contact state, non-penetration constraints, and friction law. Contact edges create cross-strand coupling, so the independent-strand block-diagonal solve is valid only before such coupling is introduced or within a split/outer iteration whose approximation error is measured.

### Batched GPU band solvers

Nayak, Aggarwal, and Anzt (2025), nayak2025batchedband, study GPU-resident batches of tridiagonal and general band systems. Their implementation uses workgroups for independent systems and specialized divide-and-conquer tridiagonal kernels; it reports performance against vendor and CPU libraries on batches up to one million systems. This supports the project’s strand-level parallelism direction. It does not prove that our particular SPD tridiagonal LDLT kernel will map efficiently to a GPU: data layout, matrix size, batch size, pivot assumptions, precision, and launch overhead must be benchmarked on the target device.

## Solver architecture implications

1. Independent-strand regime: retain one direct tridiagonal solve per strand and parallelize across strands. This is the natural CPU/OpenMP path and a candidate GPU batch path while inter-strand contact is absent.
2. Single long strand: evaluate PCR or hybrid CR/PCR only if per-strand parallelism is insufficient. These algorithms trade more arithmetic and synchronization stages for lower parallel depth; they are not automatically faster than sequential LDLT for short systems.
3. Coupled local rod: derive the actual generalized-coordinate block stencil first. A local element energy gives a local graph, but constraints, global variables, contact, and variable elimination can alter the effective bandwidth or definiteness.
4. Indefinite systems: do not route arbitrary Newton Hessians through the current no-pivot SPD LDLT kernel. Use a validated indefinite factorization, trust-region method, or KKT-capable solver when the tangent is not SPD.
5. Many right-hand sides: distinguish repeated solves with a fixed matrix from per-frame refactorization. Report factorization, setup, transfer, and solve costs separately.

## Decision gates

- Compare DER, shearable Cosserat, Kirchhoff, and SE(3) piecewise-linear-strain models on matched physical rod length, cross-section, density, and constitutive moduli.
- Measure static shape error, energy error, objectivity, linearized modes, shear response, and spatial convergence.
- For dynamics, measure time-step convergence, phase error, energy drift/dissipation, nonlinear iteration counts, and failure/rollback rates.
- For contact, compare centerline segment contact with finite-radius or surface contact on near-parallel, crossing, and grazing configurations; include CCD for fast motion.
- For CPU/GPU solvers, compare end-to-end time at matched true residual and physical error, including assembly and data movement. Keep batch size and strand-length distributions explicit.

## Scope boundary

This review records candidates and design consequences. It does not change the current DER baseline, does not certify the local nodal Cosserat model as locking-free, and does not establish GPU speedups for MorphoPhysics.
