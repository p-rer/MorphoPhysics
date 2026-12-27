# Dynamic local Cosserat rod: implicit-Euler reference

## Scope

This study adds a first dynamic reference integrator to the local nodal Cosserat model. Each node carries a world position x_i and a material orientation R_i in SO(3). The translational and rotational tangent variables are ordered as [dx_i, dtheta_i], where rotational perturbations are world-frame left increments. The formulation is a shearable Cosserat rod; it is not a Kirchhoff rod and does not impose inextensibility or zero shear.

The Python implementation is the research reference, and the contact-free implicit-Euler integrator has a native C++17 port merged by PR #70. The native implementation is parity-tested against deterministic Python systems and short trajectories; it is not a contact solver or a validated avatar runtime.

## Discrete inertia

For rest edge lengths h_i, define nodal dual lengths by assigning half of each adjacent edge to each endpoint. The line mass is rho A and the nodal mass is

    m_i = rho A ell_i^dual.

For principal cross-section area moments I_1 and I_2, the polar moment is I_3 = I_1 + I_2. The nodal body-frame rotary inertia is

    J_i^body = rho ell_i^dual diag(I_1, I_2, I_1 + I_2).

The spatial tangent inertia at the start of a step is block diagonal, with translational block m_i I_3 and rotational block R_i J_i^body R_i^T. This is a one-dimensional sectional-inertia quadrature. It omits cross-section warping, gyroscopic terms, and higher-order inertia interpolation. Positive density, area, principal area moments, and all nodal masses/inertia tensors are required; no inertia floor is inserted.

## Lie-group backward Euler

For a time step h, solve for the total world-frame increment delta_i = [delta x_i, delta theta_i] using

    x_i^{n+1} = x_i^n + delta x_i
    R_i^{n+1} = Exp(delta theta_i) R_i^n
    v_i^{n+1} = delta x_i / h
    omega_i^{n+1} = delta theta_i / h.

The angular velocity is spatial/world-frame. The rotational inertia is frozen at the beginning-of-step orientation in the Newton metric; this gives a first-order tangent-space approximation and omits gyroscopic and configuration-dependent inertia derivatives.

With mass matrix M, external generalized force f, and Rayleigh damping C, the backward-Euler residual is

    (M + h C) delta - h M u^n - h^2 f + h^2 grad E(q(delta)) = 0,

where u^n stacks the old linear and angular velocities. The damping operator is frozen for the step as

    C = alpha M + beta K_0,

with K_0 the positive-semidefinite Gauss-Newton stiffness at the old configuration. alpha is mass-proportional damping (1/s) and beta is stiffness-proportional damping (s). This is a numerical Rayleigh model, not a calibrated viscoelastic constitutive law.

The scalar objective whose gradient is the implemented residual is

    Phi(delta) = 1/2 delta^T (M + h C) delta
                 - delta^T (h M u^n + h^2 f)
                 + h^2 E(q(delta)).

## Nonlinear solve and sparsity

Each edge energy depends only on its two endpoint configurations. Its strain Jacobian is assembled in world-left-trivialized coordinates. Because the unknown is the finite rotation vector delta_theta, the SO(3) left Jacobian maps coordinate variations to world tangent variations. The element Gauss-Newton blocks are transformed by this chart map before assembly.

The linear system uses

    H_GN = M + h C + h^2 T(delta)^T K_GN(q(delta)) T(delta),

where K_GN is assembled from element-local J^T K J blocks and T is the block-diagonal SO(3) chart map. With node ordering, the result is 6x6 block tridiagonal. The mass matrix makes the damped Newton metric positive definite when all nodal masses and sectional inertias are positive and alpha,beta are non-negative. This statement concerns the Gauss-Newton system under those assumptions; it is not a proof that the exact nonlinear Hessian is positive definite.

A no-pivot block LDL^T/Cholesky-Schur solver computes each Newton direction. Every solve recomputes the true banded linear residual. Armijo backtracking evaluates the actual nonlinear objective, not a quadratic prediction. Rotation increments near the SO(3) chart boundary are rejected. Non-finite states, non-positive Schur pivots, line-search failure, and iteration-limit exhaustion leave the caller's state unchanged.

## Validation and limits

The tests cover lumped mass conservation, positive sectional rotary inertia, a dense-reference block solve, chart-coordinate gradient differences at nonzero rotations, SPD of representative implicit Newton systems, free uniform translation, gravity loading, damping diagnostics, and transactional rollback. A Python exporter sends actual dynamic Newton matrices to the existing C++ block-tridiagonal LDL^T kernel for independent native solve comparison.

The spatial/time refinement and independent DER/Kirchhoff comparisons are documented in the later validation studies and in docs/research/cosserat_spatial_momentum_kirchhoff_transient.md. Those studies use finest-computed references where no exact solution is available; they do not establish a formal convergence order. Results retain true nonlinear/linear residuals, Newton iterations, line-search trials, mechanical energy change, damping estimates, failures, and wall time. Hosted-runner times are environment-specific.

The contact-free step supports fixed-node constraints, but does not reconstruct constraint reactions. It does not include contact, friction, self-contact, aerodynamic forces, or plasticity. The local nodal model permits shear. Its behavior must be compared against the DER baseline and a constrained or carefully regularized Kirchhoff limit before selecting a production strand model. Configuration-dependent inertia, gyroscopic response, and exact-Hessian alternatives have separate Python reference studies; they are not terms in the frozen-inertia/Gauss-Newton production-port model described here.


## Root attachment and convergence measurement

A set of fully fixed nodal configurations can be supplied through `ImplicitEulerOptions.fixed_nodes`. These nodes are removed by principal-submatrix elimination; the remaining free nodes retain a block-tridiagonal matrix, with zero links across any fixed-node gaps. Fixed-node velocities and increments must be zero. Reactions at fixed nodes are not reconstructed in this phase. This provides a minimal strand-root attachment while keeping the constraint handling separate from the constitutive model.

The convergence runner holds length, density, cross-section, elastic moduli, initial continuum velocity profile, gravity, and final simulation time fixed. It compares coarse spatial solutions with the finest computed spatial solution at the same time step and coarse time-step solutions with the smallest computed time step at the same spatial resolution. Position fields are linearly resampled and rotations are interpolated geodesically on SO(3). The reference is the finest computed run, not an exact solution; observed errors therefore measure refinement consistency rather than absolute error or a proven convergence order.


## Dimensionally consistent generalized-coordinate scaling

The raw generalized residual combines translational forces (N) and rotational torques (N m). Its Euclidean norm is therefore not dimensionally homogeneous. A characteristic length L_c is used to scale the rotational coordinates:

    z_i = [delta x_i, L_c delta theta_i]
    delta_i = P z_i
    P = diag(1, 1, 1, 1/L_c, 1/L_c, 1/L_c).

The Newton equation is transformed by congruence:

    H_z = P^T H_delta P
    r_z = P^T r_delta.

Thus the rotational residual components are divided by L_c and have force units, and the transformed matrix remains symmetric positive definite whenever the physical Gauss-Newton matrix is SPD and P is nonsingular. The default L_c is the total rest length; `ImplicitEulerOptions.rotation_length_scale` allows an explicit numerical override. This value is a coordinate/preconditioning scale, not a material parameter. The physical increment used to update positions and orientations is recovered as delta = P z. The energy, constitutive parameters, and physical trajectory are unchanged by the coordinate transformation. Absolute and relative nonlinear residual norms are measured in this scaled system.



## Independent multi-strand reference execution

\`implicit_euler_batch\` advances a sequence of independent rod systems with common time step and gravity, optionally using per-strand external loads and solver options. Each strand retains its own state, mass properties, Newton solve, and diagnostics. A numerical failure is reported for that strand and does not prevent the remaining independent strands from advancing; malformed batch inputs are rejected before execution. The reference implementation is deliberately sequential Python and contains no inter-strand contact or shared constraints. Its batch timing measures independent-object execution overhead only, not parallel throughput or a production hair solver.


## Native C++17 implicit dynamics port

The current native implementation is in `cpp/include/morphophysics/geometry/so3.hpp`, `cpp/include/morphophysics/rod/cosserat_analytic.hpp`, and `cpp/include/morphophysics/dynamics/cosserat_dynamics.hpp`. It provides SO(3) exponential/logarithm and Jacobians, discrete shear/stretch and curvature/twist strains, analytic strain Jacobians, elastic energy gradients, positive-semidefinite Gauss-Newton element blocks, 6x6 block-tridiagonal backward-Euler assembly, and the nonlinear implicit step.

The step uses the same discrete model as the current Python reference. Sectional rotary inertia is transformed to world coordinates at the beginning-of-step orientation and held fixed during that step. Rayleigh mass/stiffness damping, fixed-node elimination, SO(3) left-increment chart maps, and the total-rest-length default coordinate scale are retained. No separate gyroscopic force is added because it is absent from the reference backward-Euler residual. The implementation does not include contact, cross-section warping, higher-order inertia interpolation, or an exact nonlinear Hessian.

The step recomputes the true linear residual after the block LDLT solve, applies Armijo backtracking to the actual objective, rejects candidates outside the rotation chart, and commits state only after nonlinear convergence and finite diagnostic evaluation. Failed nonlinear solves and line-search exhaustion return the original state. Independent strands can be advanced serially or through optional OpenMP parallelism; batch inputs are validated before dispatch and numerical failures are isolated per strand.

### Native verification

The C++ CI contains six CTest targets. The Cosserat-specific tests cover centered finite-difference checks of strain Jacobians, energy gradients, and the inverse-left-Jacobian directional derivative; Gauss-Newton symmetry and positive semidefiniteness; mass/inertia validation; fixed-node path gaps; recomputed block-system true residuals; no-op commit; iteration-limit rollback; chart-boundary line-search rollback; non-finite input rejection; gravity/free-translation response; and serial/parallel batch parity.

A dedicated C++ verifier reconstructs the Python-exported model/state and compares the native Newton diagonal blocks, lower blocks, and scaled right-hand side against the Python reference. The current deterministic matrix suite covers 12 systems: 3, 5, and 8 nodes; two time steps; and two seeds. The relative Frobenius errors for each compared array must not exceed (3\times10^{-8}).

The trajectory verifier additionally compares three consecutive native implicit steps against Python for each of these cases:

- 3 nodes, dt = 1/120 s, seed 1729;
- 5 nodes, dt = 1/120 s, seed 1730;
- 8 nodes, dt = 1/60 s, seed 1729.

Position and rotation component errors are bounded by (2\times10^{-9}+2\times10^{-7}|x_{ref}|_{max}); linear/angular velocity errors by (2\times10^{-7}+2\times10^{-5}|v_{ref}|_{max}). Time, nonlinear residual, iteration/line-search counts, and energy/damping diagnostics are also compared with explicit tolerances. These are short parity fixtures, not a spatial/time refinement study or an exact-solution error estimate.

### Independent-strand throughput measurement

The C++ batch benchmark records batch wall time and per-strand assembly, factorization, linear-solve, line-search, and total-step timings. Assembly time includes step-term preparation and nonlinear matrix assembly; linear-solve time includes the block solve and recomputed true-residual evaluation. Per-strand phase values are averaged across strands and summarized by the median across seven samples. Batch wall time includes batch prevalidation and parallel dispatch. Each mode receives one warm-up call, and serial/parallel measurement order alternates.

Batch prevalidation is itself parallelized when parallel execution is requested. Each strand's model, state, mass, force, and fixed-node conditions are checked independently in a validation phase; all validation results are collected before any strand is advanced. Therefore, a malformed input rejects the batch before integration begins, while avoiding a serial prevalidation bottleneck.

The current CI benchmark covers three configurations:

| Strands × nodes | Generalized DOFs | Peak RSS | Serial median | Parallel median | Speed ratio |
|---|---:|---:|---:|---:|---:|
| 8 × 8 | 384 | 4,564 KiB | 1.196129 ms | 0.789865 ms | 1.5143× |
| 32 × 16 | 3,072 | 5,224 KiB | 7.567878 ms | 3.856420 ms | 1.9624× |
| 64 × 32 | 12,288 | 6,928 KiB | 31.496606 ms | 16.431492 ms | 1.9168× |

The recorded build environment was GCC 15.2.0 on an x86_64 GitHub Actions runner with an AMD EPYC 9V45 CPU, four available logical CPUs, and two OpenMP threads. All three configurations completed with a mean and maximum of three Newton iterations per strand-step and zero strand failures. Maximum nonlinear relative residuals were 3.25e-10, 6.36e-10, and 6.32e-10; maximum recomputed linear relative residuals were 2.15e-15, 4.69e-15, and 2.13e-14, respectively.

Per-strand phase medians (assembly / factorization / linear solve / line search / total, in ms) were:

| Strands × nodes | Serial phase means | Parallel phase means |
|---|---|---|
| 8 × 8 | 0.11416 / 0.01214 / 0.00417 / 0.00888 / 0.14715 | 0.15532 / 0.01318 / 0.00487 / 0.01100 / 0.19445 |
| 32 × 16 | 0.18493 / 0.01973 / 0.00586 / 0.01297 / 0.23382 | 0.18708 / 0.02031 / 0.00591 / 0.01330 / 0.23586 |
| 64 × 32 | 0.38004 / 0.04085 / 0.01325 / 0.02623 / 0.48198 | 0.38584 / 0.04145 / 0.01327 / 0.02631 / 0.48840 |

The phase figures are per-strand elapsed times, not exclusive CPU times; parallel values include scheduling and contention. The batch wall-time speed ratios are the relevant aggregate throughput measure. The 8×8 case has the greatest relative overhead, while the two larger configurations achieve approximately 1.92–1.96× with two OpenMP threads. Peak RSS is process-level maximum resident memory for each benchmark invocation, not a per-strand allocation estimate.

These measurements are specific to the listed runner, compiler, thread count, strand counts, and discretizations. They demonstrate scaling in these independent-strand cases only; they do not establish a general performance guarantee or include inter-strand contact and shared constraints.

The full Python unit-test workflow is skipped for C++-only changes, deterministic reference-exporter changes, and this research report. The C++ workflow still runs the Python exporters as fixture generators and performs native C++ build, CTest, Python-oracle parity, and benchmark verification.


## Discrete mechanical-energy balance

The implemented backward-Euler residual, written in physical increment
coordinates with h denoting the time step, is

    r_delta = (M_0 + h C_0) delta - h M_0 u_0
              - h^2 f + h^2 grad_delta E(q(delta)).

Here M_0 is the spatial mass/inertia matrix assembled at the beginning-of-step
orientation, C_0 = alpha M_0 + beta K_GN(q_0) is frozen for the step, and
u_1 = delta/h. The gradient is with respect to the finite increment chart,
including the SO(3) left-Jacobian map. Multiplying the residual equation by
delta^T/h^2 gives the discrete work identity below.

Let M_1 be the spatial inertia matrix evaluated at the final orientation,
and define

    Delta K = 1/2 u_1^T M_1 u_1 - 1/2 u_0^T M_0 u_0
    D_alg = 1/2 (u_1-u_0)^T M_0 (u_1-u_0)
    D_Rayleigh = h u_1^T C_0 u_1
    W_ext = delta^T f
    R_E = delta^T grad_delta E(q(delta)) - (E(q_1)-E(q_0))
    I_update = 1/2 u_1^T (M_1-M_0) u_1.

The exact algebraic identity for the nonlinear residual is

    Delta K + D_alg + D_Rayleigh - W_ext
      + R_E - I_update = delta^T r_delta / h^2.

The terms have distinct meanings. D_alg is the backward-Euler kinetic
algorithmic dissipation and is non-negative when M_0 is positive definite.
D_Rayleigh is the work of the frozen Rayleigh operator and is non-negative
when alpha,beta are non-negative and K_GN is positive semidefinite. R_E is
the finite-increment elastic work defect; it is not a material damping term.
I_update accounts for the difference between the frozen rotational inertia
used by the residual and the final-orientation inertia used to report physical
kinetic energy. It can have either sign. The right-hand side is the work of the remaining nonlinear residual. It is
zero for an exactly solved nonlinear system, but can also vanish when a
nonzero residual is orthogonal to the increment; it is therefore not a
residual-norm convergence certificate.

For fixed nodes, increments and velocities are zero, so their contributions
to this identity vanish; external reactions are not reconstructed. This
identity is specific to the stated frozen-inertia, frozen-Rayleigh,
backward-Euler formulation. It is not a continuous-time conservation law and
does not establish physical energy conservation. The regression
`test_discrete_energy_balance_separates_algorithmic_and_inertia_terms`
evaluates every term independently and compares the decomposition with the
assembled, coordinate-scaled nonlinear residual work.


## Expanded Python/C++ trajectory correspondence

The PR native-verification workflow exports 20 matched Newton-system fixtures.
It compares native C++ diagonal/lower blocks, right-hand side, and block-LDLT
solution against the Python assembly and dense reference. The latest expanded
matrix contains nine multi-step trajectory fixtures:

- Three seeded baseline cases spanning 3, 5, and 8 nodes and two time steps.
- A 9-node helical case with off-diagonal sectional stiffness and linearly
  varying density.
- A 7-node high-curvature, negatively twisted-rest case with decreasing density.
- A 7-node straight-rest limiting case with uniform density.
- An 8-node twisted-rest case with positive density gradient.
- A 9-node case with both the root and a deformed interior node fixed. The
  interior constraint splits the reduced free-node path; the inter-segment
  lower block is exactly zero.
- The 33-node foundation trajectory advanced for eight steps.

At every trajectory step, C++ state and selected diagnostics are compared with
the Python reference. The interior-anchor reference additionally asserts that
fixed positions and orientations remain unchanged and fixed-node velocities
remain zero. Two failure fixtures separately compare chart-boundary line-search
failure and nonlinear iteration-limit failure, requiring exact preservation
of positions, rotations, linear/angular velocities, and time.

At PR head
`6be69d95c3b6ece8c2e45f0ff9ba5a97ec50f956`, C++ PR checks passed the Release
build, all CTest targets, 20 native assembly/block-solve comparisons, all nine
multi-step trajectories, and both rollback fixtures. The native/Python relative
assembly errors in the added interior-anchor case were approximately
`1.2e-16` (diagonal blocks), `1.6e-16` (lower blocks),
`2.0e-14` (right-hand side), and `2.7e-15` (dense-reference solution).
These are observed discrepancies for this test matrix, not general error
bounds. The matrix broadens tested fixed-node and geometry families but does
not establish parity for arbitrary rods, materials, or time steps.


## Stepwise backward-Euler energy remainder identity

The production step solves the chart-coordinate residual
```
R = (M_n + dt C_n) delta - dt M_n u_n
    - dt^2 f + dt^2 grad_delta E(q(delta)) = 0,
u_{n+1} = delta / dt.
```
Here `M_n` contains the start-of-step spatial rotary inertia,
`C_n = alpha M_n + beta K_0` is the frozen Rayleigh operator, and
`grad_delta E` is the derivative in the translational / SO(3) increment
coordinates. This identity is for an unconstrained step; fixed-node reactions
would add reaction work.

Taking the inner product with `delta / dt^2` and using
`a^T M(a-b) = (a^TMa-b^TMb)/2 + (a-b)^TM(a-b)/2` gives
```
W_ext - D_damp - delta_K_n - delta_E_grad
    = D_BE - R^T delta / dt^2,
D_BE = 1/2 (u_{n+1}-u_n)^T M_n (u_{n+1}-u_n),
D_damp = dt u_{n+1}^T C_n u_{n+1},
W_ext = f^T delta,
delta_E_grad = grad_delta E(q_{n+1})^T delta.
```
The reported mechanical kinetic energy uses the endpoint spatial inertia,
whereas the residual uses the frozen start-of-step inertia. Define
```
D_I = 1/2 sum_i omega_{i,n+1}^T
      (I_{i,n+1} - I_{i,n}) omega_{i,n+1},
D_E = grad_delta E(q_{n+1})^T delta - (E_{n+1}-E_n).
```
Then the reported energy remainder obeys
```
W_ext - D_damp - delta_K_physical - delta_E
    = D_BE + D_E - D_I - R^T delta / dt^2.
```
This is an algebraic decomposition of the implemented residual and energy
diagnostics, not a conservation theorem. `D_BE` is backward-Euler algorithmic
dissipation, `D_E` is the endpoint-gradient chain-rule defect, and `D_I`
is the difference between endpoint and frozen inertia metrics. The residual
term accounts for finite nonlinear stopping error. In particular, the
remainder must not be interpreted as an additional physical damping term.

The regression `test_backward_euler_energy_remainder_matches_discrete_balance`
checks this decomposition on a curved five-node rod with nonzero initial
velocity, gravity, external force and torque, and both Rayleigh damping terms.
It reconstructs the final increment from the accepted endpoint velocities and
uses the assembled residual to retain the finite stopping-error correction.
The check validates this selected Python case; broader geometry, stiffness,
and timestep coverage is still required. The identity assumes no fixed nodes
and uses the same constant-in-step external generalized load as the residual.
