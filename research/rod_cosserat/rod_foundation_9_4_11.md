# Rod mechanics foundation: Issues #9, #4, and #11

## Scope

This workstream establishes a verifiable discrete Cosserat-rod reference before treating it as a reusable runtime model. It combines the outstanding dynamic mechanics in #9, discretization/material calibration in #4, and implicit-solver robustness in #11. The three issues remain open until their respective acceptance criteria are met; this document does not redefine an intermediate milestone as completion.

## Existing baseline (main, 2026-12-18)

The repository already contains a local nodal Cosserat model with positions and proper nodal rotations, rest shear and relative rotations, quadratic shear/stretch and curvature/twist energies, analytic first strain/energy derivatives, and element Gauss–Newton Hessian blocks. The dynamic Python reference uses lumped translational mass and sectional rotary inertia, Lie-group backward Euler updates, a Gauss–Newton nonlinear solve, a 6x6 block-tridiagonal LDLᵀ solve, Armijo backtracking, true residual diagnostics, and rollback on failure.

The current dynamic refinement runner compares node counts and time steps at one fixed material/mass setup. Its spatial reference is the finest computed mesh and its temporal reference is the smallest tested step; these are self-consistency comparisons, not exact continuum errors or convergence-order proofs. The current batch wrapper is sequential and independent-strand only. Existing C++ checks verify exported dynamic Newton linear systems against dense NumPy references; they do not constitute a native C++ nonlinear Cosserat time integrator.

The constitutive energy exposes both the original shear/stretch and bend/twist aggregates and a mode-resolved decomposition: axial extension (material component 3), transverse shear (components 1–2), bending (curvature components 1–2), and twist (curvature component 3). For general symmetric sectional matrices, off-diagonal contributions are reported as constitutive_coupling; this term can be signed and is required so that the five components sum exactly to the total energy. The same decomposition is now available in the Python and C++ reference layers. The isolated-mode fixtures use a straight material frame; the bending fixture integrates the centerline along the rotating material tangent so that it does not inadvertently introduce shear.

## Model and derivative conventions

For node configurations $(x_i,R_i)$, with $R_i\in SO(3)$ mapping material coordinates to world coordinates, define the edge shear/stretch strain and relative curvature strain using the repository's rest-state convention:

- $\gamma_i = R_i^T(x_{i+1}-x_i)/\ell_i^0 - \gamma_i^0$.
- $\kappa_i = \operatorname{Log}(R_i^TR_{i+1}(R_{i+1}^0)^T R_i^0)/\ell_i^0$, equivalently the exact relative-rotation expression implemented by the reference model.

The elastic energy is the sum of edge-local quadratic terms $\frac12\ell_i^0\gamma_i^T S\gamma_i$ and $\frac12\ell_i^0\kappa_i^T B\kappa_i$. Here $S$ and $B$ are sectional constitutive matrices; they are not XPBD compliance parameters. The precise rest-relative-rotation ordering must follow the implementation and its tests, not a visually similar textbook convention.

Generalized coordinates use world-frame left rotational perturbations $R_i(\delta\theta)=\exp([\delta\theta])R_i$. The analytic strain Jacobians are exact first derivatives in this chart. The assembled Gauss–Newton matrix $J^TKJ$ is a positive-semidefinite approximation, not the exact energy Hessian away from zero strain. The dynamic solve's fixed bandwidth follows from the local edge support in augmented nodal variables; the fixed-geometry material-phase tridiagonal result from the earlier DER formulation must not be conflated with the fully coupled rod Hessian.

The current Cosserat model is shearable. A Kirchhoff/no-shear limit is a separate constrained or stiff-shear regime and must be checked for locking and conditioning; it is not silently assumed by the present formulation.

## Work packages

### A. Constitutive and kinematic verification (#9)

1. Preserve the existing straight, curved, and twisted rest-state fixtures.
2. Add component-resolved strain/energy diagnostics: axial, two transverse shear components, two material bending components, and twist.
3. Apply one mode at a time with controlled perturbations and verify energy response, zero rest strain, and cross-mode leakage under the chosen material frame.
4. Compare analytic gradients with central finite differences over multiple step sizes and report the error curve; test translation/rotation objectivity and frame validity.
5. Derive and test the block support of the assembled Gauss–Newton operator. Keep exact Hessian claims separate from Gauss–Newton properties.

### B. Discretization and physical parameter study (#4, #9)

Hold physical length, density, cross-section, continuum constitutive rigidities, initial continuum fields, boundary conditions, and final physical time fixed while refining the spatial mesh. Sweep time step independently at each resolution. Include a separate parameter study over axial/shear, bending, and torsional rigidity, and over uniform versus nonuniform nodal mass distributions.

Record at least: component strain norms, elastic and kinetic energy, trajectory/orientation differences, maximum constraint or stationarity residual, Newton and linear iterations, line-search trials, failure/rollback counts, and runtime. Normalize errors by physical scales and compare fields at common material coordinates.

A finest-computed solution is a discrete reference only. Where feasible, add manufactured or analytically tractable cases (uniform extension, constant-curvature bending, uniform twist, and rigid motion) to obtain independent error measures. Report observed refinement trends; do not claim an asymptotic order from only two levels.

Do not introduce ad hoc stiffness rescaling. Derive any resolution mapping from the discrete energy and continuum sectional quantities, then verify it against the refinement sweep. Keep physical material constants separate from timestep-, mesh-, and solver-dependent numerical parameters.

### C. Implicit integration and solver robustness (#11)

Separate time-integrator properties from nonlinear/linear solve convergence. For every step, preserve the last valid state on non-finite values, failed factorization, line-search failure, iteration exhaustion, or an unacceptable recomputed true residual. Record the failure reason rather than clipping state variables or silently regularizing pivots.

Compare the block-tridiagonal direct solve against a dense reference on small systems and against suitable iterative alternatives only where their symmetry/positive-definiteness assumptions hold. Test mass/stiffness contrasts, nonuniform mass, timestep, mesh resolution, and stiffness regimes. Report setup and solve time separately, along with memory and residual.

Measure energy/work and linear/angular momentum balances in unforced and externally forced cases. Backward Euler's numerical dissipation, explicit physical damping, and external work must be reported separately. The existing frozen-inertia/frozen-Rayleigh and omitted-gyroscopic approximations must remain visible in experiment metadata until replaced and independently validated.

### D. Python/C++ correspondence

Python remains the numerical reference. C++ parity is staged:

1. Compare strain, energy decomposition, analytic gradient, and Gauss–Newton element blocks on deterministic fixtures.
2. Compare assembled block bands and linear solves against Python and dense references.
3. Implement the native C++ nonlinear time step only after the above correspondence is established.
4. Compare one-step and short-trajectory results under identical parameters, including failure/rollback cases.

A C++ linear-system verifier is not evidence that the nonlinear integrator has been ported. Record absolute and relative errors with scale-aware tolerances; do not demand bitwise equality across different floating-point evaluation orders.

## Initial experimental matrix

Use deterministic seeds and common physical final time. The first matrix should include:

- Spatial resolutions: 5, 9, 17, 33, and 65 nodes, reduced if a case fails for a documented resource reason.
- At least three time steps with integer step counts over the same final time.
- Independent low, nominal, and high axial/shear, bending, and torsional rigidity factors.
- Uniform and smoothly varying positive density/mass distributions with the same total mass.
- Straight, curved, and twisted rest states, plus isolated extension, transverse shear, bending, and twist perturbations.
- Rooted and free boundary conditions where the model's equations and momentum diagnostics support them.

The matrix is a design target, not a claim that these cases already ran. Start with small analytically interpretable subsets, validate each, and expand only after the reference behavior is understood.

## Completion gates

- **#9:** mode-resolved constitutive behavior, derivatives, dynamic equations, and stated model limitations are independently checked; rest curvature/twist, objectivity, and coupled-coordinate structure are covered.
- **#4:** reproducible mesh/time/material/mass sweeps exist; resolution dependence and any justified parameter mapping are documented with numerical evidence.
- **#11:** implicit integration and algebraic convergence are evaluated separately; solver comparisons use matched residual/error criteria; failure and rollback paths are tested; parallel/batch claims are measured rather than inferred.
- **Python/C++:** the native implementation agrees with the reference on energies, gradients, matrices, solutions, and trajectories within documented tolerances, including selected failure cases.

No issue should be closed merely because an intermediate runner or a linear-system kernel passes CI.


### Implemented increment: mode-resolved energy and parameter sensitivity

The Python and C++ constitutive layers now expose matching energy aggregates and the five-part decomposition (axial, transverse shear, bending, twist, constitutive coupling). Python tests isolate axial extension, transverse shear, pure bending with a director-consistent centerline, and twist; an additional test checks exact energy recomposition for off-diagonal symmetric constitutive matrices. The C++ analytic test covers the straight-rest axial and transverse-shear cases and energy recomposition.

The dynamic experiment runner now accepts independent axial, transverse-shear, bending, and twist stiffness scale factors. It also supports a linear nodal mass redistribution parameter constrained to preserve positive nodal masses and total lumped mass; the corresponding nodal rotary inertia is scaled consistently. The mass experiment is explicitly a controlled lumped-mass redistribution, not yet a continuum variable-density quadrature study. The parameter sensitivity runner compares each one-factor perturbation against a common baseline at the same mesh, timestep, and final physical time.

The Python PR workflow includes a short parameter-sensitivity smoke run. The full experimental matrix remains a research run rather than a CI timing assertion. No numerical convergence result is claimed until the generated experiment output is inspected and compared across the prescribed mesh/time/material cases.
