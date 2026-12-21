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
7. **Python is the reference laboratory; C++ is the runtime implementation.** Validate equations and numerical behavior in Python before moving performance-critical components to C++.
8. **Time integration, algebraic convergence, contact robustness, and parallel throughput are distinct.** A favorable property in one layer must not be presented as a guarantee in another.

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

## Numerical integration and solver architecture

The solver must be designed as replaceable layers rather than as one monolithic update loop:

1. **Time discretization** defines how the continuous equations are advanced.
2. **Constitutive evaluation** computes forces, energies, or constraints from the material and geometry state.
3. **Algebraic/nonlinear solution** computes the next state or constraint corrections.
4. **Contact resolution** handles unilateral normal constraints and friction while remaining coupled to deformation.
5. **Execution strategy** determines serial ordering, graph coloring, batching, vectorization, and parallel reductions.

The initial comparison should retain the existing Verlet/XPBD strand as a baseline and add an analytically tractable damped oscillator plus a linearized strand system. Explicit and semi-implicit methods are inexpensive but have stability limits that depend on the system's stiffest modes and timestep. XPBD relates compliant constraints to elastic potentials and reduces the direct timestep/iteration dependence of stiffness compared with conventional PBD; it does not, by itself, guarantee convergence of every coupled constraint system or a fixed runtime.

Implicit Euler is a candidate reference for stiff systems because its linear dissipative form admits a useful energy estimate. For a one-dimensional oscillator with mass m, damping c, stiffness k, and timestep h, the step equations are

    m(v_next - v) + h c v_next + h k x_next = 0
    x_next = x + h v_next

When m > 0, h > 0, c >= 0, and k >= 0, the denominator m + h c + h² k is positive, so the scalar update has a unique closed form. The mechanical energy E = (m v² + k x²)/2 satisfies

    E_next - E
      = -h c v_next²
        - m(v_next - v)²/2
        - k(x_next - x)²/2
      <= 0.

This is a precise first theorem target, not a claim that every nonlinear simulation will converge. In a linear multi-degree-of-freedom model, the analogous system matrix is M + h C + h² K. It is symmetric positive definite when the free-degree-of-freedom mass matrix M is positive definite and the damping and stiffness matrices C and K are symmetric positive semidefinite. This gives a principled setting for conjugate-gradient methods and preconditioning. Fixed degrees of freedom should be eliminated or handled so that the positive-definiteness assumptions are stated on the actual dynamic subspace.

For nonlinear elasticity, an implicit step can be expressed as minimizing an incremental potential. A Newton or quasi-Newton iteration is not automatically stable merely because the time integrator is implicit: the Hessian may be indefinite, the objective may be non-convex, and an iterative solve may terminate before reaching an acceptable residual. The experiments must therefore evaluate line search or trust-region globalization, positive-definite Hessian approximations where appropriate, residual tolerances, iteration caps, and explicit handling of failed steps. Energy descent is only claimed when the selected direction and acceptance test justify it.

XPBD and implicit-energy methods should be compared rather than forced into one method. XPBD is a useful local-constraint baseline; implicit systems are a candidate for stiff, strongly coupled behavior. A hybrid may ultimately be justified, but only after its coupling and error behavior are measured.

## Numerical safeguards

Every solver step should expose a status, not only a position array. At minimum, track:

- Finite input and output state, including positions, velocities, forces, energies, and multipliers.
- Constraint residuals and, for linear solves, a normalized residual such as ||A x - b|| / (||A|| ||x|| + ||b||).
- Nonlinear stationarity or force residual and accepted energy change where an energy formulation exists.
- Iteration count, termination reason, and whether the requested tolerance was met.
- Failure count, timestep-retry count, and the last known valid state.

A failed or non-finite solve must not silently propagate. The reference behavior should preserve or restore the last valid state and return an explicit failure status; optional retry with a smaller timestep may be bounded by a configured retry count. Arbitrary position/velocity clipping is not a general stability proof and can violate momentum, energy, and material constraints. Any regularization, damping, or limiter must be an explicit model/solver choice with separately measured effects.

## Batch execution and parallelism

Two forms of parallelism must be benchmarked independently.

**Batching independent systems** places multiple strands, cloth patches, or independent scenes in a shared data layout. It is the safest first route to throughput because the systems do not write into the same state. A structure-of-arrays layout, with the batch dimension explicit, supports NumPy vectorization in experiments and later SIMD/GPU execution.

**Parallelizing one coupled system** requires handling shared degrees of freedom. Jacobi-style updates evaluate corrections from a common state and reduce contributions in parallel; they avoid write conflicts but can converge differently or require more iterations than sequential Gauss–Seidel. Graph coloring permits parallel updates for constraints that do not share degrees of freedom, while preserving a deterministic order between color groups. The ordering, reduction strategy, and reproducibility must be measured rather than assumed.

The first batch benchmark should compare scalar Python loops, NumPy vectorized independent batches, serial constraint updates, and conflict-free or reduction-based parallel updates using identical initial conditions. Sparse or matrix-free operator application, block/diagonal preconditioning, memory locality, and SIMD are implementation candidates after the numerical reference is established. Throughput must be reported alongside per-system latency so that batch speed does not conceal unacceptable single-character latency.

## Real-time strategy

Real-time performance is a first-class constraint, but the target hardware and application frame budget have not yet been specified. Benchmarks should therefore report absolute timings and scaling first; a concrete per-frame budget will be fixed when the target environment is known.

Performance techniques to evaluate:
- Substepping and adaptive iteration counts
- Spatial hashing and hierarchical broad phase
- Warm-started and persistent contacts
- Locality-aware data layout and parallel constraint batches
- Batching independent simulated objects and scenes
- Level of detail and distance-dependent simulation resolution
- Reduced-order or subgrid models for details below the resolvable geometric scale

Accuracy must not be silently traded away. Every optimization should be compared against a reference case using penetration, constraint error, energy/shape deviation, convergence/failure statistics, and runtime.

## Lean formalization strategy

Lean 4 with Mathlib is used as an independent mathematical specification and proof layer. The initial scope is exact real arithmetic, not the IEEE floating-point behavior of Python or C++. A proof about an idealized method does not establish that a source-code implementation refines that method; this requires a separate correspondence argument and numerical testing.

The first formal target is the damped scalar oscillator above: denominator positivity, correctness of the closed-form implicit-Euler update, and one-step non-increase of mechanical energy under the stated hypotheses. The next target is the finite-dimensional linear system with positive-definite mass and positive-semidefinite damping/stiffness operators. Later work may formalize uniqueness of the linear solve, convex projection properties for contact, and selected constraint-update invariants.

The Lean project is version-pinned and built independently in CI. Proofs must state their assumptions explicitly and must not use unproved placeholders or custom axioms. Python experiments provide numerical counterexample searches and regression data; Lean establishes mathematical implications within the formal model. Neither replaces the other.

## Development phases

### Phase 0 — Numerical and mathematical baselines

- Establish deterministic Python experiments.
- Characterize the current XPBD strand's timestep, resolution, compliance, and iteration dependence.
- Add an analytic damped oscillator and compare explicit, semi-implicit, XPBD, and implicit-Euler updates.
- Measure residuals, energy change, finite-state failures, and runtime over stiffness and timestep sweeps.
- Formalize the scalar implicit-Euler energy estimate in Lean.

### Phase 1 — Solver and material prototypes

These workstreams proceed in parallel because contact and solver stability are core requirements, not final integration features.

Solver:
- Compare XPBD and implicit formulations on controlled problems.
- Evaluate linear-system solvers and preconditioners under verified matrix assumptions.
- Compare independent-system batching, Jacobi updates, and graph-colored constraint batches.
- Establish bounded failure and rollback behavior.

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
- Profile memory layout, SIMD, sparse operator application, and parallel execution.
- Add runtime budgets and quality/performance controls.
- Keep Python reference tests and Lean mathematical specifications for regression and model checks.

## Required benchmark metrics

- Maximum and average constraint error
- Maximum penetration depth and tunnelling/missed-contact count
- Shape and trajectory deviation from reference cases
- Energy drift or one-step energy change where the formulation makes it meaningful
- Linear/nonlinear residual, iteration count, convergence rate, and solve-failure count
- Runtime per simulated step, per-system latency, and batch throughput
- Memory use and deterministic reproducibility

## Current status

- Python XPBD strand baseline: merged into `main` with automated tests and CI.
- Shared physical and solver architecture: merged by PR #15, including solver layers, numerical safeguards, execution strategy, and Lean formalization.
- Strand discretization and stiffness calibration: Issue #4.
- Shared architecture and contact roadmap: Issue #5.
- Material parameter model: Issue #6.
- Contact and non-penetration: Issue #7.
- Thin-shell and wrinkle mechanics: Issue #8.
- Discrete rod mechanics: Issue #9.
- Stable implicit solvers and batch execution: Issue #11; independent oscillator batch baseline merged by PR #14, matrix-free implicit spring-chain/CG baseline merged by PR #16, and tridiagonal solver comparison merged by PR #19. Issue #20 extends the study to a 2D sparse triangular spring network with scalar and block-Jacobi preconditioning.
- Lean formalization of solver properties: Issue #12.
- Lean scalar implicit-Euler stability module: compiled successfully in GitHub Actions on Lean 4.36.0 and Mathlib v4.36.0.
- Finite-dimensional implicit system matrix positivity and invertibility: formalized with explicit finite-index assumptions and compiled successfully in GitHub Actions.
- 2D triangular spring lattice: implemented in `experiments/solver_baselines/lattice_2d.py` on `main`. Python 3.10/3.12 CI passes through 16x16 grids. Under directional stiffness ratio 1:100:1000, maximum CG iterations for unpreconditioned/scalar-Jacobi/block-Jacobi were 253/149/127 at 16x16. This remains a linearized network prototype, not a calibrated shell model.
- Dynamic local Cosserat rod: Python reference implementation and a native C++ implicit-Euler implementation are present on `main`. The C++ implementation assembles a nonlinear Newton system, uses a 6x6 block-tridiagonal LDLT solve and Armijo backtracking, supports fixed-node reduction and independent-strand batching, and reports explicit failure states with transactional rollback. The native tests cover assembly/linear residuals, mass and gravity behavior, step commit/rollback, batch failure isolation, and malformed/non-finite input rejection.
- Dynamic rod limitations: the current model does not include contact, self-contact, general articulated-joint constraints, or gyroscopic terms; rotational inertia is frozen within each step. Python/C++ trajectory correspondence and external-reference validation remain incomplete, and no 60-fps performance claim has been established.

The project does not yet have a validated universal material model, nonlinear thin-shell solver, volumetric solver, or general coupled contact solver. The existing 2D spring lattice is a linearized network experiment, not a completed shell model. The current C++ Cosserat implementation is a native nonlinear implicit-Euler rod solver, but its existence does not establish real-time performance, broad nonlinear convergence, full Python/C++ trajectory equivalence, or contact capability. Lean verifies the scalar damped-oscillator energy result and the positive definiteness/invertibility of the finite-dimensional implicit-Euler matrix under explicit assumptions. These theorems do not prove convergence of the implemented finite-precision conjugate-gradient or nonlinear solvers, stability of the current XPBD implementation, or behavior of floating-point C++ runtime code. The spring-chain CG implementation, tridiagonal Thomas comparison, 2D block-sparse lattice preconditioner comparison, and dynamic rod implementation are distinct tested numerical components with different validation scopes. General nonlinear shell and volumetric material solvers, coupled frictional contact, condition-number analysis, and parallel coupled-system solvers remain open research tasks.
