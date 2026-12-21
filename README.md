# MorphoPhysics

MorphoPhysics is an experimental physics-simulation project for deformable and articulated structures used in 3D characters and related applications.

The project investigates how physically plausible motion and deformation can be achieved under real-time computational constraints, without tying the simulation to a particular character rig, asset format, renderer, or application framework.

## Goals

- Prioritize real-time performance while retaining controllable physical fidelity.
- Reuse general physical models across different structures instead of building isolated solvers for every use case.
- Keep assumptions about topology, scale, attachment, and boundary conditions explicit and as limited as practical.
- Validate numerical behavior in Python before implementing performance-critical components in C++.
- Use Lean 4 to formalize mathematical properties of idealized solver models.
- Evaluate stability, constraint error, observable motion, and computational cost rather than relying on visual plausibility alone.

## Areas of investigation

The intended scope includes flexible filaments such as hair, fur, and tails; cloth and thin deformable surfaces; articulated rigid structures; volumetric soft bodies; and contact, collision, and friction between these components. These are research directions, not claims of currently supported features.

## Development approach

Python experiments are the first stage. Each experiment should isolate a physical question, expose its assumptions and parameters, and produce reproducible results. Lean formalization is used to check mathematical implications under explicit assumptions. C++ implementation will follow when a model and its numerical behavior are sufficiently understood.

The initial experiment focuses on a flexible strand. It provides a small test bed for attachment constraints, stretch and bend behavior, time integration, and stability. The experiment is deliberately independent of a renderer or a specific character representation.

## Repository layout

- `experiments/`: numerical experiments and scripts.
- `tests/`: automated checks for numerical behavior.
- `MorphoPhysics/`: Lean formalization of idealized mathematical properties.
- `cpp/`: native C++ numerical kernels, tests, and benchmarks.

The layout will evolve as the validated models and implementation boundaries become clearer.


## Python experiment: flexible strand

Install the numerical dependency and run the automated checks:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Run the initial strand experiment and export every particle position to CSV:

```bash
python -m experiments.strand_dynamics.run --output build/strand.csv
```

The CSV contains `frame`, `time_s`, `particle`, `x`, `y`, and `z` columns. The runner reports simulation time, simulated steps per second, maximum stretch error, and maximum bend error. The default initial lateral velocity excites a transverse response so the strand does not remain in a purely vertical static configuration.

The solver uses Verlet-style position integration and XPBD constraints. Stretch constraints preserve distances between adjacent particles. Bending is approximated by a vector-valued second-difference constraint over three consecutive particles, providing a linear restoring response around a straight rest configuration. Its compliance is currently a discretization-dependent numerical parameter, not yet a mesh-independent material constant. The rest curvature is stored in the simulation coordinate frame; material-frame transport for arbitrarily curved rest shapes is not implemented. Torsion, collision, self-collision, aerodynamic loading, branching, and cloth or volumetric behavior remain outside this experiment.

## Python experiment: discrete rod rest strains

The first discrete-rod prototype defines material frames on the edges of a 3D polyline and measures axial stretch, two material-frame bending components, and material twist. Its configuration includes vertex positions, a base material director, and unwrapped twist increments at interior joints; rotating the geometry and director together preserves the rest energy. Curved and helical reference configurations are stored as rest states rather than being forced toward a straight centerline. The elastic energy separates axial rigidity, two bending rigidities, and torsional rigidity.

This section describes the initial edge-frame kinematic and constitutive prototype. Its discrete curvature uses the curvature-binormal representation and rejects antiparallel adjacent tangents, where that representation is singular. Twist increments are unwrapped generalized coordinates at interior joints. The tests isolate stretch, bend, and twist responses, verify zero rest energy for straight, curved, and helical configurations, and check objectivity under rigid-body rotation. The later local nodal Cosserat dynamics model is documented separately below; the two formulations have different state variables and should not be conflated.


## C++ native solver: tridiagonal LDLᵀ for rod material phases

The fixed-geometry discrete-rod material-phase Hessian is exactly tridiagonal. The C++17 header-only kernel in `cpp/include/morphophysics/solvers/tridiagonal_ldlt.hpp` factors this scalar SPD system as (A = LDL^T) and solves it in (O(n)) time and (O(n)) storage. It performs no pivoting, diagonal shifting, or hidden regularization; non-finite inputs and non-positive computed pivots are explicit errors.

Build and run the native tests:

```bash
cmake -S cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp --parallel
ctest --test-dir build/cpp --output-on-failure
```

The native benchmark consumes actual phase Hessian bands and right-hand sides exported by the Python reference model:

```bash
python -m experiments.strand_dynamics.export_rod_phase_systems --vertices 32 64 128 256 512 1024 --seeds 1729 1730 --output build/rod-phase-systems
build/cpp/benchmark_rod_phase_ldlt --input-dir build/rod-phase-systems --repeats 1000 --samples 7 --output build/rod-phase-cpp-benchmark.csv
```

In the initial GitHub Actions run, the 1022-DOF phase system took a median of about 17.1 microseconds for factorization plus solve, with a recomputed true relative residual below (9.2\times10^{-17}) and relative solution error against the NumPy dense reference below (2.1\times10^{-14}). This timing is specific to the hosted runner and benchmark setup. It measures the fixed-geometry phase subsystem only, not a dynamic rod simulation or the fully coupled position-phase system. The Lean rest-state theorem gives the exact-arithmetic SPD condition under its explicit assumptions; runtime pivot checks remain necessary.


## C++ parallel batch solver: independent rod phase systems

For workloads containing many independent strands, the batch kernel in `cpp/include/morphophysics/solvers/batch_tridiagonal_ldlt.hpp` applies the scalar tridiagonal LDLᵀ solve across strands using OpenMP when available. Each strand remains a serial (O(n_s)) solve, while independent strands execute concurrently. The total arithmetic and storage remain (O(\sum_s n_s)). A failure in one strand is recorded in that strand's result slot and does not abort other systems. Builds without OpenMP use the same API with a serial fallback.

After exporting actual rod phase systems as shown above, benchmark a batch of repeated independent strand systems:

```bash
OMP_NUM_THREADS=2 build/cpp/benchmark_batched_rod_phase_ldlt --input-dir build/rod-phase-systems --replicas 256 --samples 7 --output build/rod-phase-batch-benchmark.csv
```

This exposes strand-level CPU parallelism; it does not parallelize the recurrence within one long tridiagonal system. In the initial two-thread GitHub Actions run, 3,072 systems (256 copies of 12 exported rod systems, totaling 1,026,048 phase DOFs) were solved 1.72x faster than the same in-process serial loop. This is a runner-specific batch measurement and should be remeasured on target hardware. Parallel cyclic reduction remains a separate GPU/long-strand candidate with different work and numerical-stability trade-offs. The Lean rest-state theorem establishes the SPD assumptions for each strand phase Hessian; a formal theorem for the aggregate block-diagonal batch operator remains future work.

## Python experiment: batched oscillator solver baseline

Run the independent damped-oscillator benchmark:

```bash
python -m experiments.solver_baselines.run --count 100000 --steps 240 --dt 0.0166666667 --stiffness 10000
```

The experiment compares explicit Euler, symplectic Euler, and implicit Euler for independent linear oscillators. It reports batch throughput, state magnitudes, maximum trajectory error against the analytic damped-oscillator solution, per-step energy change, and the implicit equation residual. The timing excludes the separate analytic-reference replay.

The NumPy implementation is a vectorized independent-system batch baseline. It is not a multithreaded solver for coupled constraints. A failed step that produces non-finite state or diagnostics is rejected without mutating the last valid state. The benchmark is intended to expose the stability/accuracy/cost trade-off before choosing a method for coupled deformable systems.

## Python experiment: implicit linear spring chain

Run the matrix-free implicit chain benchmark:

```bash
python -m experiments.solver_baselines.run_chain --points 1000 --steps 120 --dt 0.0166666667 --stiffness 1000
```

The model uses positive point masses, a grounded endpoint spring, and nearest-neighbour springs. Its stiffness matrix is symmetric positive definite; mass-proportional and stiffness-proportional Rayleigh damping form a positive-semidefinite damping operator. The implicit-Euler system is tridiagonal and is applied without explicitly assembling a dense matrix. A Jacobi-preconditioned conjugate-gradient solver reports iteration count and a recomputed relative residual.

The solver does not commit a time step when the iteration cap is reached, the true residual misses the requested tolerance, or any candidate state or diagnostic becomes non-finite. Tests compare its solution with a dense direct solve on small chains and verify non-increasing mechanical energy in the unforced damped case.

This is a finite-dimensional linear reference problem. It validates the matrix-free operator and iterative/direct solves on a controlled chain; it does not yet represent nonlinear material response, shells, self-contact, or parallel constraint scheduling.

The same chain can be solved with either iterative or structure-specific methods:

```bash
python -m experiments.solver_baselines.run_chain --solver cg --preconditioner jacobi
python -m experiments.solver_baselines.run_chain --solver cg --preconditioner none
python -m experiments.solver_baselines.run_chain --solver thomas
python -m experiments.solver_baselines.sweep_chain --sizes 16 64 256 1024 --stiffnesses 100 1000 --mass-ratio 10 --stiffness-ratio 100 --steps 30 --repeats 5 --warmup-steps 1
```

The comparison reports the recomputed residual, CG iteration count, median/minimum/maximum per-step timing across repeated runs, and energy change under identical initial conditions. Each sample excludes the configured warm-up steps and recreates the same initial state. The Thomas algorithm is a no-pivot direct method specialized to tridiagonal systems; its pivot checks rely on the positive-definite chain model. Its iteration count is reported as not applicable. It is not a general replacement for sparse solvers on arbitrary deformable meshes or contact systems. Small-system timings are sensitive to interpreter and allocation overhead, so solver choice must be based on scaling and residual behavior rather than one small timing sample. The Lean proof establishes positive definiteness and invertibility of the idealized implicit system under explicit assumptions, but does not prove convergence of this particular floating-point CG implementation.

## Python experiment: 2D sparse triangular spring lattice

Run a matrix-free implicit-Euler benchmark comparing unpreconditioned CG, scalar Jacobi, and 2x2 per-node block-Jacobi:

```bash
python -m experiments.solver_baselines.run_lattice_2d --sizes 4 8 16 --stiffness 100 --stiffness-ratio 10 --mass-ratio 5 --directional-ratios 1 100 1000 --steps 30 --repeats 5 --warmup-steps 1
```

The lattice has two translational degrees of freedom per node and central springs along three edge directions. For an edge with unit direction d and stiffness k, its linearized energy is (\frac12 k(d^T(u_j-u_i))^2); the resulting matrix-free stiffness operator is symmetric positive semidefinite. Positive point masses make the implicit-Euler system positive definite. Directional stiffness factors scale the horizontal, positive-slope diagonal, and negative-slope diagonal edge families independently; they provide a controlled anisotropy test for the preconditioner, not a calibrated orthotropic cloth material.

The benchmark measures true residual, CG iterations, repeated median/min/max step time, and unforced energy change. It compares scalar diagonal Jacobi with local 2x2 block-Jacobi inverses. The latter captures the coupling between x/y components within each node's diagonal block, but does not include off-node coupling.

In the Python 3.10/3.12 CI sweep with directional ratios 1:100:1000, mass ratio 5, edge stiffness range 100–1000, dt approximately 1/60 s, and tolerance 1e-9, the maximum CG iterations for grids 4x4, 8x8, and 16x16 were respectively 53/43/31, 161/107/89, and 253/149/127 for unpreconditioned/scalar-Jacobi/block-Jacobi. Every case converged with finite state and decreasing unforced energy. At 16x16, block-Jacobi reduced the maximum iteration count by about 15% relative to scalar Jacobi. These results apply to this linear triangular network and anisotropy range; they do not establish a universal advantage for block preconditioning.

This is a linearized spring network, not a nonlinear shell or cloth solver. It has no bending constitutive law, continuum calibration, wrinkle mechanics, friction, self-contact, or collision handling. Dense matrix assembly is used only in small reference tests.

## Python experiment: spatially varying anisotropy

Run the deterministic 2D lattice study in which the preferred diagonal spring direction changes across the domain:

```bash
python -m experiments.solver_baselines.run_spatial_anisotropy --sizes 8 16 --anisotropy-ratios 10 100 --transition-widths 0 0.1 0.3 --mass-ratios 1 5 --stiffness-ratios 10 100 --dts 0.0166666667 0.0333333333 --seeds 1729 1730 1731 --steps 20 --repeats 3 --warmup-steps 1 --output build/spatial-anisotropy.json
```

The stiffness field is fixed independently of the preconditioner. It contains two regions with different preferred diagonal spring families and a controllable smooth transition. The experiment compares unpreconditioned CG, scalar Jacobi, node Block-Jacobi, all three globally selected line families, and an additive three-direction line preconditioner. It reports the recomputed true residual, maximum iteration count, energy change, finite-state status, failure reason, and repeated per-step timing. The additive method is the equal-weight sum of the three orientation-specific line-preconditioner actions; since each action is symmetric positive definite, their convex sum is also symmetric positive definite for PCG. Small-grid tests compare the matrix-free operator and implicit solve against dense references and check symmetry and positive action.

Each individual line variant remains a global non-overlapping partition. The additive variant combines the three global actions; it is not a local-direction or overlapping Schwarz method. Its purpose is to test whether coupling several global line families improves iteration counts enough to justify their added application cost. The model is still a linearized triangular spring lattice, not a nonlinear orthotropic shell or a calibrated cloth constitutive model.

## Python experiment: dynamic local Cosserat rod

The local nodal Cosserat reference now has a first implicit-Euler dynamics layer. Each node carries position and a proper rotation, with world-frame translational and angular velocities. Nodal mass and sectional rotary inertia are obtained from density, cross-section area, principal area moments, and rest-edge dual lengths. The step solves a nonlinear backward-Euler objective using exact first energy derivatives, chart-transformed Gauss-Newton blocks, a no-pivot 6x6 block-tridiagonal LDLT reference solver, and Armijo backtracking.

Fully fixed nodes can be eliminated from the path system; the reference runner fixes node 0 as a strand-root attachment, and the reduced matrix remains block tridiagonal (with zero links across fixed-node gaps). Fixed-node velocities must be zero and reaction forces are not reconstructed in this phase. A failed nonlinear solve, non-positive Schur pivot, non-finite candidate, or failed line search returns the original state without mutation. The generalized residual is scaled dimensionally consistently by dividing rotational torque components by the characteristic length (default: total rest length), and the Newton matrix is transformed by the matching congruence; this is a numerical coordinate scale, not a material parameter. The linear residual is recomputed from the assembled scaled bands. Rayleigh damping is frozen per step as mass-proportional damping plus a stiffness-proportional term based on the initial-configuration Gauss-Newton stiffness. Rotational inertia is also frozen at the start of the step; gyroscopic effects, general articulated-joint constraints, and contact are not included.

Run the small deterministic timestep/resolution study:

```bash
python -m experiments.strand_dynamics.run_cosserat_dynamics --nodes 9 17 33 --dts 0.0083333333 0.0041666667 --final-time 0.0333333333 --output build/cosserat-dynamics.json
```

The study holds physical length, density, cross-section, elastic moduli, initial continuum velocity profile, gravity, and final simulation time fixed. It compares spatial refinement against the finest computed mesh and time refinement against the smallest computed step, reporting RMS and maximum position errors, orientation-angle errors on SO(3), velocity errors, true nonlinear and linear residuals, Newton iterations, line-search trials, damping and energy diagnostics, and wall time. The reference is the finest computed run, not an exact solution, so these are refinement-consistency measurements rather than absolute-error or convergence-order proofs. The same study also steps independent batches of one and four rooted strands. This Python reference batch is sequential and intentionally has no inter-strand contact; it establishes per-strand state/failure isolation and reports sequential throughput, not parallel speedup. The Python reference is also used to export actual implicit Newton matrices for verification by the existing C++ block-tridiagonal LDLT kernel:

```bash
python -m experiments.strand_dynamics.export_cosserat_dynamics --nodes 3 5 8 --dts 0.0083333333 0.0166666667 --seeds 1729 1730 --output-dir build/cosserat-dynamic-systems
build/cpp/verify_cosserat_block_system --input-dir build/cosserat-dynamic-systems
```

These checks validate the linearized Newton matrix and its block solver. A native C++ nonlinear implicit-Euler time integrator is also present in `cpp/include/morphophysics/dynamics/cosserat_dynamics.hpp`; its native tests cover Newton-system assembly and block solving, mass/gravity behavior, successful step commit, failure rollback, and independent-strand batch behavior. The Python study and C++ implementation are not yet established as fully trajectory-equivalent across a broad parameter matrix. The nodal model is shearable and still requires broader time-step/spatial convergence, angular-momentum and gyroscopic validation, comparison against an independent DER baseline, and contact coupling.

## Python reference: configuration-dependent sectional inertia and gyroscopic oracle

The dynamic Cosserat step currently freezes each world-frame sectional inertia tensor over a time step and omits gyroscopic torque. Before changing that integrator, a separate analytical oracle now exposes the rigid-section equation in world coordinates:

`I(R) = R J_body R^T`,
`r = I(R) alpha + omega x (I(R) omega) - tau`.

For a world-frame left perturbation `R(epsilon) = Exp(epsilon [delta_theta]) R`, the inertia derivative is `delta I = [delta_theta] I - I [delta_theta]`. The exact local Jacobians are checked for orientation, angular velocity, and angular acceleration. The angular-velocity block is `-[I omega]x + [omega]x I`; the orientation block differentiates both `I alpha` and the gyroscopic term. These are derivatives of the continuous rigid-section balance with world-frame `omega` and `alpha` held fixed, not yet the Jacobian of a fully discrete rod time step.

The dedicated tests compare all derivative blocks with central finite differences, check spatial-inertia covariance under superposed world rotations, verify that gyroscopic torque does no instantaneous work, and check the spatial angular-momentum rate identity. Spherical inertia is a zero-gyroscopic limiting case. This module is an independent mathematical/numerical reference only: it does not alter `implicit_euler_step`, claim a complete flexible-rod inertial assembly, or establish a discrete energy/momentum-conserving integrator.

## Python experiment: free-rod momentum, energy, and objectivity diagnostics

The free-rod study measures mechanical-energy and momentum balance for unconstrained, unforced local Cosserat rods. It covers straight, curved, and twisted rest configurations, three spatial resolutions, two time steps, and both conservative and Rayleigh-damped cases:

```bash
python -m experiments.strand_dynamics.run_cosserat_momentum --nodes 5 9 17 --dts 0.0005 0.00025 --final-time 0.001 --output build/cosserat-momentum.json
```

Curved rest directors are transported along the centerline tangent, while the twisted case imposes a material-frame twist. The transverse shear and bending stiffnesses are anisotropic so the material-frame orientation is observable in the constitutive response. Every case starts from the same rigid-body continuum velocity field sampled at its own nodes. The conservative mode uses zero Rayleigh damping; the damped mode uses mass-proportional coefficient 0.5 s^-1 and stiffness-proportional coefficient 0.0002 s.

Linear momentum and total angular momentum are evaluated in world coordinates. Angular momentum about the fixed initial center of mass includes orbital motion and sectional spin:
```text
P = sum_i m_i v_i
L = sum_i ((x_i - x_0) cross (m_i v_i) + R_i J_body_i R_i^T omega_i)
```

Each case records initial/final mechanical energy, relative energy drift, linear/angular momentum drift, accumulated Rayleigh dissipation estimate, external work, absolute and relative nonlinear residuals, recomputed relative linear residuals, Newton iterations, and per-step diagnostics. The conservative case should preserve linear momentum up to nonlinear-solve and floating-point error. The Rayleigh-damped case is not expected to preserve linear momentum because mass-proportional damping contributes a distributed dissipative force. Angular-momentum conservation is measured rather than assumed: the current reference freezes rotational inertia within a step and omits gyroscopic terms. Backward Euler also introduces numerical energy dissipation, which is reported separately from the Rayleigh dissipation estimate.

For explicit refinement errors, the runner interpolates the finest-mesh reference state to each coarser mesh's material coordinates. Positions and linear/angular velocities use componentwise interpolation; orientations use geodesic interpolation on SO(3), (R(u)=R_i\exp(\alpha\log(R_i^TR_{i+1}))). The spatial comparison is therefore between each coarser final state and the finest-node-count result at the same geometry, damping mode, time step, and final time. The temporal comparison is between the larger and smaller time steps at identical geometry, damping mode, node count, and final time. Reported metrics include length-normalized position RMS/max error, orientation RMS/max geodesic angle, and relative RMS linear/angular velocity error. These are self-convergence consistency indicators against the finest computed discrete case, not errors against an exact solution; three spatial levels and two time steps do not by themselves establish an asymptotic convergence order.

The relative nonlinear residual must be interpreted together with the configured absolute tolerance: convergence is accepted when the true residual norm is below the sum of the absolute and relative thresholds. Both residual measures are therefore emitted. The finest node count and smallest time step are not an exact physical solution; this experiment measures balances and refinement consistency, not continuum convergence order.

The unit tests additionally apply a superposed rigid translation and rotation to straight, curved, and twisted rods, transform world-frame velocities and generalized loads, and compare the transformed one-step trajectory. This checks objectivity of the implemented discrete update independently of momentum conservation. It does not establish agreement with a continuum Cosserat solution or a DER/Kirchhoff reference, and it does not validate contact-coupled dynamics.

## Lean formalization

Build the Lean 4 project with:

```bash
lake build
```

Lean and Mathlib versions are pinned by `lean-toolchain`, `lakefile.toml`, and `lake-manifest.json`. The proofs concern exact mathematical models and do not, by themselves, prove the behavior of floating-point runtime implementations.

## Project plan

The physical scope, material models, contact strategy, solver architecture, formalization strategy, and development phases are documented in [PROJECT.md](PROJECT.md).

## Status

This project is at an experimental stage. Interfaces, numerical methods, and directory structure may change. No production-ready solver or stable API is currently promised.

## License

Released under the MIT License. See [LICENSE](LICENSE).
