# MorphoPhysics Project Plan

## Mission

MorphoPhysics investigates a real-time physics foundation for articulated bodies and deformable structures used in 3D characters. The target scope includes hair, fur, cloth, tails, soft tissue, rigid structures, and their mutual contact.

The project prioritizes real-time execution without treating visual plausibility as a substitute for physical behavior. Numerical fidelity, stability, contact robustness, and computational cost must be evaluated together.

## Design principles

1. **Geometry and material are separate.** A geometry representation describes its degrees of freedom and topology. A material describes how it responds to deformation.
2. **Rest state is explicit.** Rest lengths, rest curvature, material frames, shell reference metrics, and volume reference state must be represented as data.
3. **Physical parameters are not solver knobs.** Density, thickness, elastic moduli, and damping must be distinguished from timestep-dependent compliance, iteration counts, and stabilization parameters.
4. **Contact is a core subsystem.** Collision detection, non-penetration, friction, and self-contact must work with deformable geometry rather than being deferred to rendering integration.
5. **Solvers are replaceable.** XPBD is a useful real-time baseline, not a universal answer. Implicit integration, projective/energy-based methods, or specialized solvers may be introduced where measurements justify them.
6. **Resolution is part of the model.** A discretization must be tested under mesh/particle refinement. Small-scale wrinkles cannot be physically resolved if the geometry has insufficient degrees of freedom.
7. **Python is the reference laboratory; C++ is the runtime implementation.** Validate equations and numerical behavior in Python before moving performance-critical kernels to C++.

## Physical domains

### Filaments and rods

Examples: hair, fur strands, whiskers, tails, flexible appendages.

Required modes:
- Axial extension and compression
- Bending in material directions
- Torsion and material-frame evolution
- Rest curvature and rest twist
- Optional damping and aerodynamic loading

A naturally wavy strand should be represented by its rest geometry and material state, not by an arbitrary force that continually pushes it into a curl.

### Thin structures and shells

Examples: clothing, membranes, ears, thin skin layers.

Required modes:
- In-plane extension
- In-plane shear
- Out-of-plane bending
- Optional anisotropy and plasticity
- Compression-driven buckling and wrinkles

For fabric, warp and weft directions may have different tensile stiffness, while shear response and bending resistance require separate parameters. A candidate continuum description is a shell with a membrane constitutive law and an independent bending energy. For an isotropic thin plate, bending rigidity scales with Young's modulus and the cube of thickness; therefore thickness cannot be replaced by an arbitrary visual stiffness control. The initial experiments should compare isotropic and orthotropic material behavior without assuming that one model covers every textile.

Wrinkles are geometric deformation modes. Their wavelength and amplitude depend on material properties, thickness, boundary conditions, loading, and spatial resolution. Visual wrinkle maps may later complement the simulation but must not be confused with resolved physical folds.

### Volumetric deformables

Examples: soft tissue, muscle-like masses, padded structures.

Required modes:
- Volumetric strain
- Shear
- Volume preservation or compressibility
- Contact and attachment to skeletons and shells

Candidate constitutive models include corotated elasticity for a relatively simple baseline and hyperelastic models such as Neo-Hookean materials for larger reversible deformation. Nearly incompressible behavior requires particular care because some discretizations become poorly conditioned or exhibit volumetric locking. A volumetric solver is a later stage; it should reuse material and contact concepts without forcing rods and shells into a volumetric mesh.

### Rigid and articulated structures

Examples: skeleton segments and rigid accessories.

Required modes:
- Rigid-body motion
- Joint constraints
- Attachment and coupling to deformables
- Contact with all supported geometry classes

## Shared material description

The material layer should expose physical quantities where meaningful:

- Density or mass distribution
- Thickness and cross-sectional dimensions
- Axial, shear, bending, and torsional stiffness
- Volumetric stiffness or compressibility
- Damping
- Material orientation and anisotropy
- Optional yield/plastic response

Geometry-specific mappings are required. For a rod, useful continuum quantities include axial rigidity EA, principal bending rigidities EI, and torsional rigidity GJ. For a shell, membrane stiffness, in-plane shear response, and bending rigidity are distinct. For a volume, the constitutive law relates deformation gradients or strain measures to stress. These quantities share a material-data philosophy, not one universal stiffness scalar.

The exact parameterization depends on the geometry class. A rod's bending rigidity and a shell's bending modulus are not interchangeable fields merely because both affect bending. Solver compliance must be derived from or calibrated against these material quantities, the discretization, and the timestep. A user-facing material definition should not expose XPBD compliance as though it were an intrinsic material property.

## Contact and non-penetration

The contact pipeline is shared across geometry classes and consists of:

1. Broad-phase candidate generation using spatial partitioning or bounding-volume hierarchies.
2. Narrow-phase closest-feature and separation queries for the relevant primitive pairs: segment-segment and segment-triangle for filaments, vertex-triangle and edge-edge for shells, and primitive/surface pairs for rigid and volumetric bodies.
3. Contact persistence and filtering to avoid unstable contact churn.
4. Normal contact resolution enforcing non-penetration within a declared numerical tolerance.
5. Tangential friction response.
6. Self-contact and thickness handling where required.

Discrete collision checks can miss fast-moving objects between time samples. Thin cloth, hair, and fast appendages therefore require continuous collision detection, conservative advancement, speculative contacts, or a measured combination. A finite-iteration real-time solver cannot promise mathematically exact zero penetration in every case; the engineering target is bounded penetration, no unacceptable tunnelling, and stable contact at a defined runtime budget.

Contact generation and contact resolution should remain separate modules, while the resolution stage must be coupled with deformation constraints. Solving deformation first and correcting collisions afterward can reintroduce penetration or visibly distort the material.

## Real-time strategy

Real-time performance is a first-class constraint, but the target hardware and application frame budget have not yet been specified. Benchmarks should therefore report absolute timings and scaling first; a concrete per-frame budget will be fixed when the target environment is known.

Performance techniques to evaluate:
- Substepping and adaptive iteration counts
- Spatial hashing and hierarchical broad phase
- Warm-started and persistent contacts
- Locality-aware data layout and parallel constraint batches
- Level of detail and distance-dependent simulation resolution
- Reduced-order or subgrid models for details below the resolvable geometric scale

Accuracy must not be silently traded away. Every optimization should be compared against a reference case using penetration, constraint error, energy/shape deviation, and runtime.

## Development phases

### Phase 0 — Numerical baselines

- Establish deterministic Python experiments.
- Characterize the current XPBD strand's timestep, resolution, and compliance dependence.
- Define common measurement conventions and reproducible parameter sets.

### Phase 1 — Material models and independent contact prototype

These workstreams proceed in parallel because contact is a core requirement, not a final integration feature.

Material and geometry:
- Define geometry-independent material concepts and geometry-specific constitutive mappings.
- Extend the strand toward rod mechanics with rest curvature and twist.
- Develop a thin-shell experiment with in-plane and bending response.
- Establish compression and wrinkle-resolution experiments.

Contact:
- Build broad-phase and narrow-phase prototypes on simple analytic and mesh-based cases.
- Compare discrete, speculative, and continuous collision methods.
- Measure tunnelling, penetration depth, candidate counts, and runtime before coupling to deformable solvers.

### Phase 2 — Coupled contact and deformation

- Add non-penetration and friction constraints to the deformation solve loop.
- Test strand-surface, shell-shell, and rigid-deformable contact.
- Add self-contact and thickness handling where the benchmarks justify their cost.
- Verify that contact correction does not reintroduce stretch, bend, or volume errors.

### Phase 3 — Coupled simulation

- Couple material constraints and contact in one solve loop.
- Add articulated rigid structures and attachment constraints.
- Test mixed scenes rather than isolated solvers only.

### Phase 4 — C++ runtime

- Port validated hot paths.
- Profile memory layout, SIMD, and parallel execution.
- Add runtime budgets and quality/performance controls.
- Keep Python reference tests for numerical regression.

## Required benchmark metrics

- Maximum and average constraint error
- Maximum penetration depth and tunnelling/missed-contact count
- Shape and trajectory deviation from reference cases
- Energy drift where the formulation makes it meaningful
- Runtime per simulated step and scaling with degrees of freedom/contact count
- Memory use and deterministic reproducibility

## Current status

- Python XPBD strand baseline: implemented in PR #3; not yet merged.
- Strand discretization and stiffness calibration: Issue #4.
- Shared architecture and contact roadmap: Issue #5.
- Material parameter model: Issue #6.
- Contact and non-penetration: Issue #7.
- Thin-shell and wrinkle mechanics: Issue #8.
- Discrete rod mechanics: Issue #9.

The project does not yet have a validated universal material model, shell solver, volumetric solver, or general contact solver. These are explicit research targets rather than existing capabilities.
