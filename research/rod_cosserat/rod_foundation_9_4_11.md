# Rod mechanics foundation: Issues #9, #4, and #11

## Scope

This workstream establishes a verifiable discrete Cosserat-rod reference before treating it as a reusable runtime model. It combines the outstanding dynamic mechanics in #9, discretization/material calibration in #4, and implicit-solver robustness in #11. The three issues remain open until their respective acceptance criteria are met; this document does not redefine an intermediate milestone as completion.

## Existing baseline (main, 2026-12-18)

The repository already contains a local nodal Cosserat model with positions and proper nodal rotations, rest shear and relative rotations, quadratic shear/stretch and curvature/twist energies, analytic first strain/energy derivatives, and element Gauss–Newton Hessian blocks. The dynamic Python reference uses lumped translational mass and sectional rotary inertia, Lie-group backward Euler updates, a Gauss–Newton nonlinear solve, a 6x6 block-tridiagonal LDLᵀ solve, Armijo backtracking, true residual diagnostics, and rollback on failure.

The current dynamic refinement runner compares node counts and time steps at one fixed material/mass setup. Its spatial reference is the finest computed mesh and its temporal reference is the smallest tested step; these are self-consistency comparisons, not exact continuum errors or convergence-order proofs. The current batch wrapper is sequential and independent-strand only. Existing C++ checks verify exported dynamic Newton linear systems against dense NumPy references; they do not constitute a native C++ nonlinear Cosserat time integrator.

The constitutive energy exposes both the original shear/stretch and bend/twist aggregates and a mode-resolved decomposition: axial extension (material component 3), transverse shear (components 1–2), bending (curvature components 1–2), and twist (curvature component 3). For general symmetric sectional matrices, off-diagonal contributions are reported as constitutive_coupling; this term can be signed and is required so that the five components sum exactly to the total energy. The same decomposition is now available in the Python and C++ reference layers. The isolated-mode fixtures use a straight material frame; the bending fixture integrates the centerline along the rotating material tangent so that it does not inadvertently introduce shear.

## Scope boundary for Issue #4

Issue #4's original acceptance criteria are specifically about the initial XPBD strand model: particle-count and timestep/substep/iteration sweeps, independent stretch/bend compliance sweeps, constraint error and tip-trajectory measurements, and resolution-consistent calibration of the discrete second-difference bending term. The Cosserat study in this workstream instead varies continuum sectional rigidities, density distribution, mesh resolution, and backward-Euler timestep. These are relevant rod-discretization results, but they do not directly validate XPBD compliance or the original XPBD bending calibration. Unless Issue #4 is explicitly re-scoped, its original XPBD acceptance study remains outstanding and the issue must remain open.

## Cosserat nonlinear stagnation: conditioning and residual cancellation diagnostics

The failure diagnostics now record the three scaled residual components (inertial product, right-hand side, and elastic gradient), their norm sum, the residual-to-component-sum cancellation ratio, and—only when Armijo line search fails—the spectral bounds and condition number of the scaled Gauss–Newton system. The spectral estimate is formed from a dense reconstruction of the block-tridiagonal matrix on the failure path; it does not alter the solve or the convergence criteria.

The latest study artifact at code head `fe2c83e` reports:

- 33 nodes, dt=1/240 s: nonlinear residual 8.067e-14 against tolerance 2.445e-14; linear relative residual 5.783e-15; scaled Gauss–Newton eigenvalue range 1.912e-8 to 3.470e-1, condition number 1.815e7; residual cancellation ratio 5.446e-9.
- 33 nodes, dt=1/480 s with axial-stiffness scale 2: nonlinear residual 3.228e-14 against tolerance 2.116e-14; linear relative residual 1.712e-15; scaled Gauss–Newton eigenvalue range 1.818e-8 to 2.077e-1, condition number 1.142e7; residual cancellation ratio 2.863e-9.

For double precision, multiplying these condition estimates by machine epsilon gives approximately 4.03e-9 and 2.54e-9, respectively, which is of the same order as the measured residual cancellation ratios. In both cases, the predicted objective decrease is far below one ULP (ratios 1.11e-7 and 3.13e-8), despite the recomputed linear residuals remaining near 1e-15. This is strong evidence that the final Armijo decision is limited by the combination of conditioning and objective-value resolution, rather than by an inaccurate block-tridiagonal linear solve.

This is an empirical consistency check, not a rigorous forward-error bound for the nonlinear residual. The condition number belongs to the scaled Gauss–Newton matrix, not the exact nonlinear Hessian. The residual remains above its configured tolerance, so the step is still reported as failed and rolled back; no tolerance has been relaxed and no precision-limited convergence has been declared. The next diagnostic is to measure the residual after the full Newton trial step and determine whether a residual-based merit function can make progress without accepting the tiny backtracked steps that previously stagnated.

## Roundoff-limited residual-merit fallback: first study result

The first controlled fallback implementation was verified at code head `6ff4648` by Python CI #582 (241 tests and both studies/artifacts) and C++ CI #284. It preserves the ordinary objective Armijo path. Only when the full Newton step predicts a decrease smaller than one objective ULP does it assemble the full-step residual and evaluate a residual-merit fallback. Acceptance additionally requires (1) the floating-point objective difference to lie within the sum of the current and candidate objective-evaluation roundoff estimates, and (2) the candidate residual norm to satisfy the existing Armijo contraction form `||r_new|| <= (1-c*alpha)||r_old||`. The fallback is attempted only for the full Newton step; it does not accept the tiny backtracked steps that previously stagnated.

The objective-evaluation estimate uses `gamma_k = k*epsilon/(1-k*epsilon)`, with operation count `k = 2*n_dof + 128*n_elements + 3`, multiplied by the sum of absolute objective-term contributions. The factor 128 is a conservative per-element operation-count estimate for this implementation, not a formal bound for all transcendental and library operations. The estimate is therefore used as a numerical-resolution indicator, not as a proof of the true objective error.

In the verified Cosserat study, all 12 mesh/timestep cases and all 10 material/mass sensitivity cases completed with zero nonlinear failures. The previously failing 33-node, dt=1/240-s baseline completed all 8 steps with one residual-merit fallback. The previously failing axial-stiffness-scale-2 case completed all 16 steps with one fallback. Other fallback uses occurred in the 9-node/1/480-s, 17-node/1/240-s, 17-node/1/360-s, 33-node/1/120-s, and bending-scale-0.5 cases. No residual tolerance, iteration limit, or linear-solver threshold was relaxed.

This result demonstrates recovery for the tested near-stationary line-search failures; it does not prove global convergence or unconditional energy decrease. A fallback step may show a tiny positive objective difference in ordinary double precision, but only within the estimated evaluation error and with a strong residual contraction. The next run records each accepted fallback event so the objective difference, estimated error, residual contraction, and scaled Gauss–Newton condition number can be inspected individually.

### Residual-merit fallback event audit at CI head 70f5f0c

Python CI #585 passed all 241 tests, the Cosserat study, the XPBD study, and both artifact uploads; C++ CI #287 passed. The Cosserat artifact records every accepted residual-merit fallback event. Across the 12 mesh/timestep runs and 10 material/mass sensitivity runs, all cases completed with zero nonlinear failures; ten fallback events were recorded.

For the previously failing 33-node, dt=1/240-s baseline, the fallback reduced the residual from 4.111e-14 to 4.143e-16 (98.99% reduction). The apparent objective increase was 3.309e-24, while the combined objective-evaluation error estimate was 6.971e-20; the scaled Gauss–Newton condition number was 1.815e7. For the axial-stiffness-scale-2 case, the residual decreased from 4.316e-14 to 3.692e-16 (99.14% reduction), the apparent objective increase was 3.309e-24 against an estimated error of 6.248e-20, and the condition number was 1.142e7. All recorded events had predicted reduction below the estimated objective-evaluation roundoff scale and satisfied the residual contraction condition.

The fallback is therefore no longer merely an unverified hypothesis: it completes the previously failing cases in the fixed study matrix, and its acceptance conditions are recorded and asserted by tests. The objective error estimate remains an implementation-level conservative estimate rather than a formal bound. The current evidence supports the method for the tested near-stationary regimes, but broader initial configurations, longer trajectories, and other material scales remain necessary before treating it as a generally validated globalization strategy.

### Cross-language fallback verification at CI head ceefb12

The fallback trigger was refined after the C++ reference case showed a predicted decrease of 7.08e-23 against a local objective ULP of 6.62e-24, while still lying below the operation-count-based objective evaluation error estimate. A one-ULP trigger was therefore too restrictive. Both Python and C++ now use the same condition: the full-step predicted decrease must be below the current objective-evaluation roundoff estimate. The acceptance checks remain unchanged: the objective difference must lie within the combined current/candidate evaluation estimates, and the full-step residual must satisfy the residual contraction condition.

Python CI #601 passed all 241 tests and both full studies/artifacts; C++ CI #303 passed all six CTest targets, including an 8-step, 33-node C++ run with the same material constants, density, initial velocity, timestep, damping, and fixed-root condition as the Python reference case. The C++ test asserts that the residual-merit fallback activates and all eight steps complete. This verifies fallback-path correspondence for one matched reference case; it is not yet a full trajectory parity comparison.

The updated Python artifact at `cosserat-resolution-study` records ten fallback events across the 12 mesh/timestep cases and 10 material/mass sensitivity cases. All 22 cases completed with zero nonlinear failures. The predicted-reduction/objective-roundoff-estimate ratios for accepted events range from approximately 1.11e-5 to 3.08e-4. In the 33-node, dt=1/240-s case, the residual decreased from 8.067e-14 to 1.106e-15; the apparent objective increase was 6.617e-24 against a combined evaluation estimate of 1.039e-19. The axial-stiffness-scale-2 case reduced residual from 4.316e-14 to 3.692e-16.

This closes the specific C++ fallback-path mismatch for the matched case, while leaving full Python/C++ trajectory parity, broader solver robustness, and formal error-bound analysis open. The objective-evaluation estimate remains a conservative implementation-level estimate, not a formal proof of the exact floating-point error.

## XPBD strand compliance calibration for Issue #4

The original Issue #4 concerns the point-mass XPBD strand, not the Cosserat sectional-rigidity model. Its stretch and bend compliance must therefore be studied separately. For uniform material spacing h, the existing distance constraint has C_s approximately h epsilon under uniform axial strain epsilon. With L/h edges, the discrete constraint energy sum(C_s^2)/(2 alpha_s) scales as L h epsilon^2/(2 alpha_s). Matching the continuum axial energy EA L epsilon^2/2 gives alpha_s proportional to h/EA; at fixed EA, alpha_s(h)=alpha_s(h_ref) h/h_ref.

The existing bend constraint is the vector second difference C_b=x_(i-1)-2x_i+x_(i+1)-C_rest. For a smooth field with curvature kappa, C_b is approximately h^2 kappa. With O(L/h) interior constraints, sum(||C_b||^2)/(2 alpha_b) scales as L h^3 kappa^2/(2 alpha_b). Matching EI L kappa^2/2 gives alpha_b proportional to h^3/EI; at fixed EI, alpha_b(h)=alpha_b(h_ref)(h/h_ref)^3. These are energy-consistency scalings for the specific unnormalized constraints implemented in `XPBDStrand`; they must not be transferred to a different bend constraint normalization.

A new reproducible XPBD study compares fixed reference compliance against the derived h and h^3 scaling over 8/16/32/64 nodes, and separately sweeps frame timestep, substeps, solver iterations, stretch/bend compliance, and initial lateral velocity. It uses dual-length nodal masses (half spacing at the endpoints and full spacing in the interior) so total line mass is invariant under mesh refinement, with the anchored root assigned zero inverse mass. It records stretch/bend constraint errors, the corresponding discrete constraint energies, tip trajectories against explicitly identified discrete references, and runtime per frame and per simulated second. Manufactured uniform-extension and constant-curvature tests check the energy-scaling derivation independently of the dynamic trajectories. The dynamic study remains empirical: trajectory agreement with a finest or high-accuracy discrete run is not an exact continuum error bound, and the scaling law alone does not establish convergence of the finite-iteration XPBD solver.

### XPBD study results at CI head 7871d02

Python CI #564 passed 239 unit tests and executed the XPBD study; C++ CI #266 also passed. The uploaded `xpbd-resolution-study` artifact contains 8 mesh-policy cases, 3 frame-timestep cases, 4 substep cases, 4 iteration cases, and 4 compliance-sensitivity cases. Initial-velocity sensitivity was added after this run and remains pending a subsequent artifact.

For the mesh study (dt=1/60 s, 4 substeps, 12 iterations), the RMS tip-trajectory differences against the 64-node continuum-scaled discrete reference were 3.247e-2 m (8 nodes), 3.151e-2 m (16 nodes), and 2.740e-2 m (32 nodes). These values decrease with refinement in this specific setup, but they are not an observed convergence order and the 64-node trajectory is not a continuum solution. At fixed substep count, maximum stretch error increased from approximately 5.07e-5 m at 8 nodes to 1.06e-3 m at 64 nodes. This shows that the chosen fixed temporal resolution and finite iteration budget do not keep local constraint error uniform as spatial resolution increases; mesh refinement must be assessed jointly with substep and iteration refinement.

At 32 nodes, 12 iterations, and dt=1/60 s, increasing substeps from 1 to 2, 4, and 8 reduced RMS tip error against the 8-substep reference from 1.221e-1 m to 2.735e-2 m, 5.248e-3 m, and zero by definition. Maximum stretch error decreased from 4.216e-3 m to 1.699e-3 m, 4.288e-4 m, and 9.673e-5 m. With 4 substeps, increasing iterations from 4 to 8, 16, and 24 reduced RMS tip error against the 24-iteration reference from 1.900e-2 m to 7.674e-3 m, 2.031e-3 m, and zero by definition. The frame-timestep sweep at one substep similarly showed increasing error as dt increased from 1/120 to 1/30 s.

The independent compliance sweep showed that changing stretch compliance by factors 0.5 and 2.0 produced sub-micrometre RMS tip differences from the baseline trajectory in this case, whereas bend-compliance factors 0.5 and 2.0 produced RMS differences of 6.668e-4 m and 1.045e-3 m. The lower bend compliance also reduced the maximum bend constraint error from 1.391e-4 m to 1.069e-4 m. These are sensitivity results for the stated initial field, mesh, timestep, substeps, and iteration count, not universal parameter-response laws.

The initial-lateral-velocity sweep (32 nodes, dt=1/60 s, 4 substeps, 12 iterations) uses the 0.6 m/s tip-velocity profile as its reference. Tip x positions at final time were 0.000 m, 0.0750 m, 0.1498 m, and 0.2979 m for initial tip-velocity amplitudes 0.0, 0.3, 0.6, and 1.2 m/s, respectively. RMS trajectory differences from the 0.6 m/s reference were 1.210e-1 m, 6.056e-2 m, zero by definition, and 1.212e-1 m. Maximum differences were 1.602e-1 m, 8.017e-2 m, zero, and 1.606e-1 m. This confirms that the selected initial field materially changes the trajectory and that the experiment records this sensitivity independently of the compliance and solver-iteration sweeps.

The manufactured energy checks verify that the h-scaled stretch compliance preserves the uniform-strain discrete energy to floating-point precision. For constant-curvature bending, the h^3-scaled second-difference energy approaches its continuum limit monotonically; relative errors for 16/32/64/128 nodes are approximately 6.68%/3.23%/1.59%/0.79%. The remaining first-order trend is consistent with the finite interval represented by the N-2 interior bend constraints. The scaling is therefore supported by the discrete energy derivation and this manufactured-field check, while dynamic mesh convergence remains coupled to temporal resolution and finite XPBD iterations.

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
- **#4:** both the original XPBD strand criteria (particle-count, timestep, substep, iteration, stretch/bend-compliance sweeps and resolution-consistent compliance calibration) and the Cosserat mesh/time/material/mass study are covered with reproducible numerical evidence; the two model classes remain distinct.
- **#11:** implicit integration and algebraic convergence are evaluated separately; solver comparisons use matched residual/error criteria; failure and rollback paths are tested; parallel/batch claims are measured rather than inferred.
- **Python/C++:** the native implementation agrees with the reference on energies, gradients, matrices, solutions, and trajectories within documented tolerances, including selected failure cases.

No issue should be closed merely because an intermediate runner or a linear-system kernel passes CI.


### Implemented increment: mode-resolved energy and parameter sensitivity

The Python and C++ constitutive layers now expose matching energy aggregates and the five-part decomposition (axial, transverse shear, bending, twist, constitutive coupling). Python tests isolate axial extension, transverse shear, pure bending with a director-consistent centerline, and twist; an additional test checks exact energy recomposition for off-diagonal symmetric constitutive matrices. The C++ analytic test covers the straight-rest axial and transverse-shear cases and energy recomposition.

The dynamic experiment runner accepts independent axial, transverse-shear, bending, and twist stiffness scale factors. Its mass-gradient parameter now defines a continuum line-density field rho(s)=rho0*(1+g*(2*s/L-1)), interpolated linearly per element. Nodal translational masses and sectional rotary inertias are row-sum lumped by integrating density times the linear shape functions. For |g|<1 the density remains positive, and the symmetric profile preserves the same integrated total mass as the uniform-density case. The parameter sensitivity runner compares each one-factor perturbation against a common baseline at the same mesh, timestep, and final physical time.

The Python PR workflow includes a short parameter-sensitivity smoke run. The full experimental matrix remains a research run rather than a CI timing assertion. No numerical convergence result is claimed until the generated experiment output is inspected and compared across the prescribed mesh/time/material cases.


## First reproducible CI study results

Run: [Python PR checks #536](https://github.com/p-rer/MorphoPhysics/actions/runs/50193407993). Artifact: `cosserat-rod-foundation-study`. Conditions: physical final time 1/30 s; node counts 9, 17, 33; timesteps 1/120, 1/240, 1/480 s; the base material and initial field from `_build_case`. The selected spatial reference is the finest mesh that completed the full interval at the finest timestep, not an exact continuum solution.

### Completion and nonlinear-solver observations

- 9 nodes: all three timesteps completed.
- 17 nodes: all three timesteps completed.
- 33 nodes: 1/120 s failed at step 3 with `line_search_failed`; 1/240 s failed at step 5 with `line_search_failed`; 1/480 s completed all 16 steps.
- At the two 33-node failures, final nonlinear residuals were respectively 6.73e-14 (relative 3.93e-9) and 7.94e-14 (relative 1.10e-8). Maximum linear relative residuals were 1.94e-14 and 5.15e-15. This localizes the observed failure to nonlinear globalization/convergence rather than an inaccurate linear solve; it does not yet identify the underlying cause.
- Failed steps preserve the last valid state. The experiment runner records failure step, status, residuals, iteration count, and line-search trial count, then continues independent cases rather than discarding the entire study.

### Refinement comparisons

The 33-node, 1/480-s run completed and was selected as the discrete reference. At 1/480 s, the RMS position difference was 1.688e-3 m for 9 versus 33 nodes and 4.633e-4 m for 17 versus 33 nodes. The corresponding RMS orientation differences were 7.859e-3 rad and 1.812e-3 rad. This is consistent with decreasing discretization error under refinement for this case; it is not a proof of an asymptotic convergence order.

At 9 nodes, RMS position differences relative to 1/480 s were 8.861e-4 m at 1/120 s and 2.961e-4 m at 1/240 s. At 17 nodes they were 9.260e-4 m and 3.098e-4 m. Halving the timestep reduced these measured differences in both meshes. The data contain only three timestep levels and one final-time/initial-condition setup; no general temporal order is claimed.

### Material and mass sensitivity

The one-factor study used 33 nodes, 1/480 s, and 1/30 s final time. All ten perturbations completed. Axial, transverse-shear, bending, and twist stiffnesses were independently scaled by 0.5 and 2.0. The first recorded artifact used a synthetic nodal multiplier for the mass-gradient sensitivity. The current branch replaces that approximation with exact element integration of a linearly interpolated density field and reruns the sensitivity matrix; the old mass-sensitivity values are historical and are not the current quadrature result.

These reported state differences are sensitivities relative to the baseline simulation, not errors against a known physical solution. The twist-only perturbations had negligible translational differences in this initially untwisted, straight configuration; this is expected from the chosen initial field and does not establish twist irrelevance in general geometries or coupled motions.

### Independent-strand batch observation

At 33 nodes and 1/480 s, both one-strand and four-strand independent batches completed all 16 steps. Four strands were executed sequentially and without inter-strand contact. The measured 236.6 ms/frame and 59.1 ms/strand-step are specific to this CI environment and are not general performance guarantees.

### Remaining interpretation limits

The 33-node failures at 1/120 and 1/240 s remain unresolved. The current results establish a reproducible failure boundary for this particular model, initialization, and solver configuration, not a general stability limit. The next investigation must inspect the Armijo objective decrease and nonlinear residual scaling at those failed steps, then vary one factor at a time (time step, stiffness, mass distribution, and rotation-coordinate scale) while preserving the last valid state. The lumped mass-gradient experiment is not a continuum variable-density quadrature validation. The native C++ nonlinear integrator is also not yet implemented; current C++ validation covers constitutive energy decomposition and existing native linear-system/assembly paths.


### Variable-density quadrature refinement

The mass model has since been upgraded from synthetic nodal rescaling to an elementwise linear-density quadrature. For element density interpolated from endpoint values rho_i and rho_(i+1), the row-sum lumped endpoint weights are l*(rho_i/3+rho_(i+1)/6) and l*(rho_i/6+rho_(i+1)/3). The same weights multiply the sectional area moments for body rotary inertia. Tests verify exact reduction to the existing constant-density dual-length lumping and conservation of integrated mass and sectional rotary inertia for the symmetric linear density profile. The full CI study now also includes dt=1/360 s to narrow the observed 33-node nonlinear convergence boundary.


## Superseding study: variable-density quadrature and timestep bracket

Current reproducible run: [Python PR checks #540](https://github.com/p-rer/MorphoPhysics/actions/runs/50194741529). Artifact: `cosserat-rod-foundation-study` (artifact ID 17181856714). Matching C++ verification: [C++ PR checks #242](https://github.com/p-rer/MorphoPhysics/actions/runs/50194741554).

The current runner uses the linearly interpolated continuum density field and elementwise row-sum mass/rotary-inertia quadrature described above. Python CI passed all 243 unit tests, the strand smoke test, the Cosserat parameter smoke test, and the full study/artifact upload. C++ CI passed the build, all 6 CTest tests, the new constant/variable-density quadrature checks, and the native assembly/block-system comparisons.

### Timestep and mesh outcomes

All runs use final time 1/30 s. The timestep set is 1/120, 1/240, 1/360, and 1/480 s.

| Nodes | 1/120 s | 1/240 s | 1/360 s | 1/480 s |
|---:|---|---|---|---|
| 9 | Complete | Complete | Complete | Complete |
| 17 | Complete | **line_search_failed**, step 5 | Complete | Complete |
| 33 | **line_search_failed**, step 1 | Complete | Complete | Complete |

The failure pattern is non-monotonic in timestep: the 17-node case fails at 1/240 s but completes at 1/120 and 1/360 s; the 33-node case fails at 1/120 s but completes at 1/240, 1/360, and 1/480 s. Consequently, these data do not establish a monotonic timestep stability boundary. They establish path-dependent nonlinear convergence failures for specific mesh/timestep combinations.

For the failed runs, the linear solves remained accurate:
- 33 nodes, 1/120 s: nonlinear residual 3.086e-14 (relative 4.402e-9), maximum linear relative residual 1.181e-14, 34 line-search trials.
- 17 nodes, 1/240 s: nonlinear residual 3.154e-14 (relative 3.143e-9), maximum linear relative residual 1.609e-15, 30 line-search trials.

The observed failures therefore occur in the nonlinear line-search/convergence path, not because the block-tridiagonal linear solve has a large residual. The current evidence does not yet identify whether the dominant cause is objective/gradient conditioning, local nonconvexity, or a convergence criterion interacting with finite precision.

The 33-node, 1/480-s trajectory remains the finest successful discrete reference. RMS position differences against it were 1.688e-3 m for 9 nodes and 4.633e-4 m for 17 nodes; RMS orientation differences were 7.859e-3 rad and 1.812e-3 rad respectively.

Temporal RMS position differences against the 1/480-s trajectory at the same mesh were:

| Nodes | 1/120 s | 1/240 s | 1/360 s |
|---:|---:|---:|---:|
| 9 | 8.861e-4 m | 2.961e-4 m | 9.879e-5 m |
| 17 | 9.260e-4 m | unavailable (solver failure) | 1.034e-4 m |
| 33 | unavailable (solver failure) | 3.157e-4 m | 1.054e-4 m |

Where both runs completed, smaller timesteps reduced the measured trajectory difference. These comparisons are discrete-reference errors for this one initial field and final time; they do not establish a general temporal convergence order.

### Material and continuum density sensitivity

The parameter study uses 33 nodes, 1/480 s, and final time 1/30 s. The baseline completed all 16 steps. Axial scales 0.5/2, transverse-shear scales 0.5/2, twist scales 0.5/2, and line-density gradients -0.5/+0.5 all completed. The bending scale 0.5 failed at step 14 (`line_search_failed`, nonlinear residual 2.519e-14, relative 5.088e-9, maximum linear relative residual 1.949e-15); bending scale 2 completed. This is another non-monotonic nonlinear-solver outcome and must not be interpreted as a physical bending instability without further investigation.

The density profile is rho(s)=rho0*(1+g*(2*s/L-1)). For each element, the left/right row-sum lumping weights are l*(rho_i/3+rho_(i+1)/6) and l*(rho_i/6+rho_(i+1)/3). These weights are applied to cross-sectional area for translational mass and to the two area moments and their sum for body rotary inertia. The symmetric profile preserves integrated total mass and sectional rotary inertia. Python and C++ tests verify that constant density reproduces the existing dual-length lumping and that the linearly varying profile conserves the integrated quantities.

The mass-gradient cases produced RMS position differences of 1.069e-4 m (g=-0.5) and 1.676e-4 m (g=+0.5) relative to the uniform-density baseline. These are sensitivity differences, not errors against an external physical solution.

### Independent batch observation

At 33 nodes and 1/480 s, one-strand and four-strand independent batches completed all 16 steps. Four strands were processed sequentially, without inter-strand contact. The CI environment measured 541.5 ms/frame and 135.4 ms/strand-step for four strands. This is an environment-specific sequential baseline, not a parallel speedup claim.

### Current interpretation and next solver investigation

The nonlinear failures are not monotonic in timestep and occur even when the linear residual is around 1e-14. The next work should therefore avoid inferring a simple dt/h stability law. It should instrument the objective decrease, directional derivative, actual/predicted reduction, and residual trajectory per Newton iteration for the failing combinations; compare the analytic energy gradient against finite differences at those exact states; and isolate mass, bending, and rotational-coordinate scaling one factor at a time. Any change to line-search acceptance or convergence tolerance must be justified by these diagnostics rather than by merely increasing iteration limits or relaxing tolerances.


### Analytic derivative and Gauss–Newton structure tests

The Python test suite now independently compares the full analytic energy gradient against centered finite differences using additive translations and world-frame left rotational perturbations. It also assembles the dense Gauss–Newton matrix from 12x12 element blocks and verifies element/block symmetry, positive semidefiniteness within floating-point tolerance, exact assembly against the element reference, and block-tridiagonal node support. The C++ analytic tests already perform centered gradient checks and verify symmetry/positive-semidefiniteness of the local Gauss–Newton blocks.

These checks establish properties of the Gauss–Newton approximation, not the exact nonlinear energy Hessian. The exact Hessian still contains second derivatives of the strain map and is not asserted to be positive semidefinite.


### Armijo objective-resolution diagnosis and rejected fallback

The per-iteration trace identifies a concrete numerical limitation in the absolute-value Armijo test. In the 9-node, 1/240-s case, the final predicted decrease was 3.686e-31 while the objective ULP was 3.309e-24 (predicted decrease/ULP = 1.114e-7). The last candidate's directly subtracted objective differed by only a few ULPs and appeared to increase by 9.926e-24. In the axial-stiffness-scale-2 case, a late iteration had predicted decrease 8.295e-31 against an objective ULP of 1.654e-24; the directly computed objective change rounded to exactly zero. These observations explain why the scalar Armijo comparison cannot reliably resolve the requested decrease at those iterations.

A hybrid experiment was attempted: compute the objective difference by the symmetric quadratic energy identity when the predicted decrease falls below one ULP, and permit a residual-decrease fallback only when the stable objective difference remains within one ULP. This experiment was **reverted**. It did not restore the physical-step invariance test: the solver accepted many steps with norms around 1e-16 while the residual plateaued near 1.167e-13 over 14 iterations. Therefore, replacing the scalar subtraction alone is insufficient; it does not establish that the Gauss–Newton direction is effective in this regime.

The current implementation retains the original Armijo acceptance rule and the per-iteration diagnostic history, including predicted-decrease/ULP ratio, objective values, actual/predicted reduction, direction norm, and line-search step. No convergence tolerance or iteration limit was relaxed. The next solver study must compare the Gauss–Newton model against the true local energy curvature and assess a mathematically specified globalization method (for example, a trust-region model with a justified metric) before changing acceptance behavior.

Current verification after reverting the experimental fallback: [Python PR checks #549](https://github.com/p-rer/MorphoPhysics/actions/runs/50197052424), artifact `cosserat-rod-foundation-study` (ID 17181244402), and [C++ PR checks #251](https://github.com/p-rer/MorphoPhysics/actions/runs/50197052282). Python unit tests, smoke tests, full study, and artifact upload passed; C++ build and all checks passed.

## Native nonlinear trajectory parity fixtures (2026-12-18)

The C++ PR workflow now uses deterministic Cosserat fixtures. It exports 12 small Newton systems (3, 5, and 8 nodes; two time steps; two seeds), plus a 9-node coupled variable-density case, a 5-node chart-failure case, and the dedicated 33-node foundation system. The exporter emits trajectory references for five selected cases:

- 3 nodes, dt = 1/120 s, seed 1729: 3 steps.
- 5 nodes, dt = 1/120 s, seed 1730: 3 steps.
- 8 nodes, dt = 1/60 s, seed 1729: 3 steps.
- 9 nodes, dt = 1/240 s, seed 1741: 4 steps; helical rest geometry, twisted material frames, symmetric off-diagonal positive-definite sectional stiffness, and linearly varying density.
- 33 nodes, dt = 1/240 s: 8 steps.

The native verifier compares positions, rotations, translational/angular velocities, simulation time, nonlinear residual, iteration and line-search counts, elastic/kinetic energies, and damping diagnostics against the Python trajectories. Both the PR and manual C++ workflows require `--expected-trajectory-count 5` and `--expected-failure-count 1`; missing trajectory or failure fixtures therefore cannot silently skip parity checks.

The chart-failure fixture uses a finite high angular velocity and a deliberately restrictive rotation-chart limit with one line-search trial. The Python exporter confirms `line_search_failed` and exact preservation of positions, rotations, both velocity fields, and time. The C++ verifier replays the same native input, checks the identical failure status, and checks exact state preservation. C++ PR checks #313 passed the build, all six CTest targets, Newton-system comparisons, five short trajectory comparisons, and the one failure/rollback comparison.

This establishes parity for five selected short trajectories and one selected chart-boundary rollback case, not over the full parameter space. Other failure modes, broader material/rest-geometry families, and global solver robustness remain open.

## Exact elastic Hessian versus Gauss–Newton: adjacent reference comparison

The repository already contains a matched-residual comparison in `experiments/strand_dynamics/run_cosserat_momentum_ablation.py`. It compares the exact discrete elastic Hessian and the Gauss–Newton Jacobian for the same spatial-momentum residual; the GN option changes the Jacobian, not the residual. The study covers 48 cases (3, 4, and 5 nodes; curved and twisted rest geometries; two time steps; four ablations), with 12 cases per ablation, 360 completed steps per ablation, and zero failures. For the matched-residual exact/GN pair, the exact-Hessian solve required at most one Newton iteration and the GN solve at most two. Maximum final-state differences against exact-Hessian reference were: position RMS (4.54\times10^{-11}) relative to rod length, orientation RMS (5.36\times10^{-9}) rad, linear-velocity RMS (2.46\times10^{-8}) relative, and angular-velocity RMS (1.58\times10^{-6}) relative.

This is an adjacent reference result, not a direct solver comparison for the force-form implicit-Euler objective in `cosserat_dynamics.py`: the spatial-momentum residual includes configuration-dependent spatial inertia and uses a dense small-system Newton solve. It demonstrates the expected finite-tolerance relationship when only the elastic Jacobian approximation changes, but it does not validate substitution of an exact Hessian into the primary residual or establish large-system performance.

The remaining exact-Hessian task for this PR is therefore narrowed to the primary implicit-Euler objective and its globalization/linear-solver choices. Any exact-Hessian path must account for the residual-weighted strain-curvature term and the SO(3) increment-chart curvature; because the resulting tangent can be indefinite away from rest, it cannot be sent to the current SPD-only block LDLT without a separate definiteness or trust-region strategy.

## Exact Hessian of the primary force-form implicit-Euler objective

The module `experiments/strand_dynamics/cosserat_implicit_exact_hessian.py` now assembles a dense small-system reference Hessian for the primary force-form backward-Euler objective used by `cosserat_dynamics.py`. In physical increment coordinates, its structure is

\[
H_\delta =
A + \Delta t^2
\left(
T^T H_E T + C_{\mathrm{chart}}
\right),
\]

where (A=M+\Delta t C) is the constant inertial/Rayleigh matrix prepared for the step, (H_E) is the exact discrete elastic-energy Hessian in world-left tangent coordinates, (T) maps SO(3) increment-coordinate variations through the left Jacobian, and (C_{\mathrm{chart}}) is the second-order chart-curvature contribution from differentiating the pulled-back elastic gradient. The result is reduced by the same fixed-node principal submatrix and transformed by the same generalized-coordinate congruence (P^T H_\delta P) as the existing Gauss–Newton assembly.

The implementation does not symmetrize the result or add diagonal regularization. Three tests cover: (1) agreement with a centered finite-difference Jacobian of the primary assembled nonlinear residual on a deformed curved/twisted three-node rod with nonzero rotational increments and damping; (2) reduction to the existing Gauss–Newton matrix at zero strain; and (3) fixed-node principal-submatrix elimination. The Python unit-test step passed on the new code head in PR checks #318/#616.

This is an exact-Hessian assembly oracle for small systems, not a solver substitution. It does not currently provide an indefinite-capable linear solver, trust-region globalization, convergence comparison, or C++ implementation. The exact elastic tangent can have negative curvature away from rest; the production block LDLᵀ path remains the SPD Gauss–Newton path until a separate solver strategy has been derived and validated. No production runtime behavior was changed by this increment.

## Primary force-form implicit-Euler exact-Hessian comparison (2026-12-18)

The primary residual-form implicit-Euler objective now has a small-system exact-Hessian oracle and a separate dense exact-Newton reference step with squared-residual Armijo globalization. The oracle includes the exact discrete elastic Hessian and the SO(3) increment-chart curvature, uses the same frozen inertial/Rayleigh matrix, fixed-node principal-submatrix elimination, and generalized-coordinate congruence as the production Gauss–Newton assembly. It does not symmetrize or regularize the exact matrix. The reference solver uses a general dense direct solve and recomputes the true linear residual; it is not a production or C++ replacement.

Six Python tests cover centered residual-Jacobian agreement on a deformed curved/twisted rod, exact-to-GN reduction at zero strain, fixed-node elimination, exact/GN convergence to the same discrete step, exact-step rollback on chart rejection, and an indefinite exact dynamic Hessian while the corresponding GN matrix remains SPD.

The PR smoke study uses two 1/240-s cases, one warm-up per method and five timed repeats with alternating method order. Both methods converged in both cases, with zero failures:

| Case | GN iterations | Exact iterations | GN median | Exact median | Final relative residual, GN / exact |
|---|---:|---:|---:|---:|---:|
| Straight, uniform density, 3 nodes | 2 | 2 | 6.149 ms | 67.715 ms | 1.069e-12 / 2.716e-14 |
| Helical rest, twisted frames, off-diagonal SPD stiffness, variable density, 5 nodes | 5 | 3 | 18.183 ms | 166.885 ms | 5.279e-10 / 5.280e-14 |

The exact/GN final states agree to (1.30\times10^{-15}) and (8.08\times10^{-14}) RMS position error relative to rest length, and to (2.10\times10^{-14}) and (2.46\times10^{-11}) rad RMS orientation error, respectively. The two ordinary comparison cases' exact-Hessian minimum eigenvalues were positive (1.092e-7 and 1.294e-6). A separate deliberately stiff/deformed three-node curvature probe (stiffness multiplier 1e7, dt=0.1 s) produced an exact primary-objective Hessian minimum eigenvalue of -2.86619e5 while the corresponding Gauss–Newton matrix minimum eigenvalue was +4.78378e-2. This confirms that the full exact dynamic tangent can be indefinite, whereas the tested GN matrix remains SPD. The stress parameters are intentionally severe and do not represent a typical calibrated material/time-step pair. In the two ordinary hosted-runner cases, the dense exact-Newton reference was about 11.0x and 9.2x slower by median single-step wall time, despite using fewer iterations in the helical case. This is a small-system comparison of distinct linear solvers/globalization paths, not a portable performance claim or a large-system conclusion.

The Python PR workflow (#628) completed successfully: all unit tests, primary exact/GN smoke, rod mesh/material/density study, XPBD study, and all artifact uploads passed. The subsequent PR workflow (#632) passed all unit tests including the indefinite-Hessian stress assertion, the exact/GN smoke and curvature-probe artifact, and the rod mesh/material/density study; the XPBD stage was still running when this note was written. C++ PR workflows #330 and #334 passed build, all six CTest targets, native assembly/block checks, five short trajectory comparisons, and one exact rollback comparison. The exact-Hessian reference remains Python-only; production dynamics remain Gauss–Newton.

## Schur stability and roundoff-limited line-search corrections (2026-12-18)

A deliberately ill-conditioned but symmetric positive-definite 12x12 block-tridiagonal test exposed a false Schur-complement symmetry failure in the Python block LDLT. The old update formed (L S^{-1}L^T) as ((L S^{-1})L^T); independent floating-point products introduced approximately (9.3\times10^{-10}) antisymmetry in a matrix whose dense Cholesky factorization succeeded, exceeding the existing (10^{-10}) symmetry tolerance. The tolerance was not loosened. With (S=CC^T), the update now computes (W=C^{-1}L^T) and (L S^{-1}L^T=W^TW), using the Gram form and explicit finite checks. The regression test verifies dense SPD, the legacy asymmetry margin, agreement with the dense solve, and recomputed true residual. Python PR checks #639 and later #642 passed the unit tests with this update.

The same stress trajectory exposed a second, independent acceptance bug in the primary GN line search. When predicted objective reduction ((1.38\times10^{-28})) was far below the objective evaluation error estimate ((1.40\times10^{-17})), the ordinary objective Armijo comparison ran first and accepted a rounded-equal objective despite a worse nonlinear residual. The acceptance order is now reversed for roundoff-limited steps: an objective decrease is accepted only when its error-corrected lower bound satisfies Armijo; otherwise, a candidate can be accepted only when the objective difference lies within the combined evaluation estimates and the nonlinear residual contracts; otherwise it is rejected. Backtracked steps below the objective resolution are not accepted. The old fixed expectation that the 33-node case must trigger the residual fallback was removed because the more stable Schur update changed that case's numerical path; the test now checks bounded nonlinear residual and consistency of recorded fallback events rather than requiring a particular branch.

At stiffness scale (10^7), the corrected GN method rejects the residual-worsening candidate at iteration 6: residual (2.3021\times10^{-10}) versus candidate (3.9004\times10^{-10}), with acceptance mode `roundoff_residual_merit_rejected`. The step reports `line_search_failed` and returns the original state unchanged. This is an explicit, controlled failure, not a converged result. At scales (10^3) and (10^5), GN converges in seven iterations with the same stress geometry and (dt=0.1\) s.

The exact-Newton stress iteration budget was extended to 100. At scale (10^3), exact Newton converges in 19 iterations. At scale (10^5), it does not converge in 100 iterations (1,361 line-search evaluations); 97 accepted steps have length (1.2207\times10^{-4}), and residual decreases from (4.2908\times10^4) to (1.1673\times10^{-1}) before transactional rollback. At scale (10^7), it does not converge in 100 iterations (472 line-search evaluations); residual decreases from (4.2908\times10^6) to (9.1451), again followed by rollback. These results identify very slow progress under severe stiffness/conditioning, not a proof of global divergence. The exact-Hessian reference is still a research oracle; no production solver replacement follows from these results.

Verification at code head `6a11acb63f991931b1db757f9af837ca7efa32b9): Python PR checks #642 passed all unit tests, the exact/GN comparison and curvature probe, the rod parameter study, XPBD study, and artifacts. C++ PR checks #344 passed the Release build, all six CTest targets, Newton/block comparisons, five short trajectory fixtures, and one rollback fixture. A further assertion was then added to require the (10^7) roundoff-limited residual-worsening candidate to be rejected with rollback; its validation is tracked by the next PR workflow.

## Expanded rest-geometry parity matrix (2026-12-20)

The native trajectory matrix now includes two additional independently generated rest-state families: an exactly straight, untwisted rod with uniform density, and a low-curvature rod with a nonzero positive rest-twist gradient and positive density gradient. Together with the existing curved/helical, high-curvature negative-twist, variable-density cases, this separates straight, curvature-dominated, and twist-dominated rest configurations in the Python/C++ trajectory checks. The exporter permits zero winding so the straight configuration is represented directly rather than approximated by a small curvature.

The native verifier and nightly workflow now require eight trajectory fixtures. Python tests check orthonormal rest frames, positive segment lengths and masses, finite rotary inertia, zero rest shear/curvature strain, and negligible rest elastic energy for the three explicit geometry families. This extends the geometric acceptance coverage in Issue #9 and the cross-language validation requested by Issue #11; it does not establish dynamic convergence or conservation properties. Validation of this increment is pending CI.


## Confirmation: expanded rest geometry and rollback matrix (2026-12-20)

The eight-trajectory rest-geometry parity increment is now validated. On code head `7d2169ab1e641d9b912d7a5cc549a2d7ddc6ef57`, C++ PR checks #369 (workflow `50613367871`) passed the Release build, all six CTest targets, 19 exported native Cosserat assemblies, and all eight Python/C++ trajectory comparisons. The native failure verifier confirmed both `line_search_failed` and `nonlinear_iteration_limit` with complete rollback preserved.

Python PR checks #667 (workflow `50613367907`) passed all 253 unit tests. The strand smoke, rod parameter study, exact-Newton/Gauss–Newton comparison, rod mesh/timestep/material/mass study, XPBD resolution study, and artifact uploads all completed successfully. The exact-Hessian stress probe is diagnostic rather than part of the ordinary-case failure count; its per-case convergence outcomes must therefore be read from the artifact, not inferred from the green workflow conclusion.

The additional iteration-limit fixture is generated from a five-node, variable-state system with `max_iterations=0`. Before export, it verifies that the initial scaled residual norm is strictly above the configured mixed absolute/relative convergence threshold. The Python reference then checks that the failure file reports `nonlinear_iteration_limit` and that positions, rotations, linear velocities, angular velocities, and time all remain unchanged. The C++ verifier independently checks the same status and state rollback.

The optional angular-balance unit-test expansion was not retained: the prior absolute threshold `2e-12` was only validated for the original straight three-node case and was exceeded by some curved/twisted cases by at most `3.41e-12`. No tolerance was loosened and no solver/model state was altered to force the assertion. A residual-mediated exact-arithmetic identity and its assumptions have instead been documented in `docs/research/cosserat_momentum_ablation_study.md`; a finite-precision regression based on that identity remains outstanding.

After the tested code head, commits `3a27a11992b06cc5e516a378f984e3552a4d603b` and `a8bbaf7c678c470881e8a80b2803e4adf64b0458` changed research documentation only. These commits did not alter the validated code; repository workflows may nevertheless run again on documentation-only heads. PR #109 remains Draft, and Issues #9 and #11 remain open because coupled physical validation, broader parameter coverage, and the production solver boundary are not complete.


## Expanded rod refinement and parameter study artifact (2026-12-20)

The Python PR checks #673 artifact `cosserat-rod-full-study.json` was inspected directly. The main rod grid contains 12 completed runs (9/17/33 nodes × four time steps from 1/120 to 1/480 s); all 12 completed with zero nonlinear failures. Across these runs, the maximum scaled nonlinear residual was `8.91873e-9`, maximum recomputed relative linear residual was `3.34511e-14`, and the maximum Newton iteration count was 5. The residual-merit roundoff fallback was exercised 105 times in total; these are accepted small-residual steps recorded in diagnostics, not solver failures.

Spatial refinement at fixed `dt=1/480 s` reduced the RMS position discrepancy against the 33-node reference from `1.688e-3 m` at 9 nodes to `4.633e-4 m` at 17 nodes. RMS orientation discrepancy reduced from `7.859e-3 rad` to `1.812e-3 rad`. The reference is the finest successful computed run, not an exact solution. At 9 nodes, reducing `dt` from 1/120 to 1/360 s reduced RMS position discrepancy against the 1/480 s reference from `8.861e-4 m` to `9.879e-5 m`; RMS orientation discrepancy reduced from `2.802e-3 rad` to `3.173e-4 rad`.

The 15-case parameter sensitivity sweep (axial, transverse shear, bending, twist, density gradient, initial velocity, rest curvature, and rest twist) also reported zero nonlinear failures. This is a local sensitivity study around one short-horizon configuration, not a constitutive calibration or broad stability envelope. In particular, the `±0.5` rest-curvature cases produced RMS position differences of about `7.3e-2 m` against the zero-rest-curvature baseline; this is a change in the prescribed rest geometry and should not be interpreted as numerical error.

The one- and four-strand batch reports used 33 nodes per strand and 16 steps at `dt=1/480 s`; both completed without failures. The wrapper is sequential and explicitly has no inter-strand contact. The reported hosted-runner time was approximately 89 ms per strand-step; it is not a native C++ performance result.

The artifact also exposes a nonzero discrete energy-work remainder
`external_work_estimate - damping_dissipation_estimate - mechanical_energy_change_sum`. For 33 nodes this decreases from `5.939e-4` at `dt=1/120 s` to `1.512e-4` at `dt=1/480 s`; the 9- and 17-node rows show the same approximately fourfold reduction when the time step is quartered. This trend is consistent with first-order backward-Euler algorithmic dissipation, but the aggregate output alone does not prove that explanation or provide a complete energy identity for the rotational update and nonlinear elastic energy. Keep the remainder visible as a diagnostic; do not relabel it as physical damping or silently subtract it from the reported mechanical-energy change. A stepwise energy identity and a refinement-based decomposition remain follow-up work.
