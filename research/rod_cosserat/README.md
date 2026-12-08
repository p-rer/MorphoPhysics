# Cosserat rod research notes

## Scope and decision status

This note records literature-backed candidates for extending the current discrete elastic rod (DER) reference model toward a geometrically exact, fully coupled rod. The candidate is exploratory; it does not replace the existing DER implementation or establish that a particular discretization is superior.

## Literature synthesis

| Work | Relevant contribution | Intended use | Limitation for this project |
|---|---|---|---|
| Bergou et al. (2008), *Discrete Elastic Rods* | Adapted frames, Bishop/parallel-transport frames, holonomy, curvature-binormal bending, material twist; the centerline is dynamic while material frame twist is quasistatic | Preserve as the graphics-oriented DER baseline; use its rest-shape, anisotropic bending, and objectivity tests as regression references | Its quasistatic material-frame treatment does not directly provide a fully coupled nodal position-orientation Newton system |
| Simo & Vu-Quoc (1991), *A Geometrically-Exact Rod Model Incorporating Shear and Torsion-Warping Deformation* | Geometrically exact configuration with centerline position and cross-section orientation; finite shear, extension, bending, and torsion | Foundation for local strain measures in body coordinates and objective rotation updates on SO(3) | More general than required initially; torsion-warping and shear constitutive details need not all be implemented in the first prototype |
| Jung et al. (2011), *A Discrete Mechanics Approach to the Cosserat Rod Theory—Part 1* | Discrete Cosserat mechanics, configuration-manifold treatment, frame-indifference and symmetry/conservation structure; null-space handling for director orthonormality | Guide objective discrete energy and possible later variational time integration | Focuses on static equilibria; its discrete-mechanics formulation is not automatically the same as the proposed local finite-difference energy |
| Giusteri et al. (2022), *Simulation of Viscoelastic Cosserat Rods Based on the Geometrically Exact Dynamics of Special Euclidean Strands* | SE(3)/se(3) strain and velocity variables, staggered spatial grid, semi-implicit time evolution, internal dissipation | Candidate reference for a later dynamic/staggered formulation and viscoelastic extension | A distinct discretization and solver architecture; do not mix its equations piecemeal with a nodal energy model |
| Lang et al. (2025), *A Discrete Mechanics Approach ... Part II* | Recent comparison and analysis of vertex/nodal and staggered-grid discrete Cosserat rods | Use to compare grid placement and static-equilibrium properties before committing to a production discretization | Static-equilibrium emphasis; dynamic accuracy and runtime must be measured independently |

## Candidate local nodal discretization

Use nodal configurations (x_i, R_i) with x_i in R^3 and R_i in SO(3), where each rotation maps material coordinates to world coordinates. For reference segment length h_i, define a body-frame shear/stretch strain

    gamma_i = R_i^T (x_{i+1} - x_i) / h_i - gamma_i^0

and a relative-rotation curvature/twist strain

    kappa_i = Log((R_i^T R_{i+1}) (R_i^0^T R_{i+1}^0)^T) / h_i

with the exact rest-rotation convention to be checked against the chosen material-frame definition. A first prototype may use gamma_i^0 = e_3 for an initially unsheared, unit-stretch reference segment and zero rest relative rotation for a straight untwisted rod. General curved/twisted rest states require per-segment rest transforms and a consistent left/right trivialization; the expression above is a candidate convention, not yet a validated universal formula.

A local energy of the form

    E = 1/2 sum_i h_i [ gamma_i^T S_i gamma_i + kappa_i^T B_i kappa_i ]

couples only neighboring nodal configurations (x_i, R_i) and (x_{i+1}, R_{i+1}). Under local tangent-space rotation increments, its exact Hessian therefore has a bounded block graph bandwidth under natural node ordering. This is a structural consequence of local support, not a claim that the Hessian is SPD: rigid modes, unconstrained boundary conditions, nonlinear configurations, and constitutive choices affect definiteness. The actual block bandwidth and block size must be measured from assembled derivatives.

## Required validation gates

1. **Rest state:** zero energy and zero gradient for straight, curved, and twisted rest configurations.
2. **Objectivity:** energy invariance under a common rigid transformation x_i -> Q x_i + c, R_i -> Q R_i, with Q in SO(3).
3. **Constitutive isolation:** independently excite axial extension, transverse shear, two bending directions, and twist.
4. **Derivatives:** compare analytic or automatic derivatives with centered finite differences; verify Hessian symmetry and directional second derivatives.
5. **Sparsity:** assemble small dense Hessians and verify that blocks outside the predicted local stencil are zero to numerical tolerance. Report derivative noise and scaling with finite-difference step.
6. **Locking and constraints:** compare shearable Cosserat behavior with a constrained Kirchhoff limit; check shear locking under mesh refinement before using a large shear penalty.
7. **Convergence:** refine spatial resolution and timestep while holding physical length, mass density, and constitutive moduli fixed.
8. **Solver:** compare dense reference, block-banded LDLᵀ when SPD conditions hold, and an appropriate indefinite/KKT or trust-region method otherwise. Recompute true residuals and define rollback on failure.
9. **Dynamics:** validate linear modes, buckling, large rotations, and energy/dissipation behavior before claiming dynamic accuracy.

## Implementation sequence

- Phase A: pure kinematic maps and strain/energy evaluation; no time integration.
- Phase B: objectivity, rest-state, derivative, and Hessian-stencil tests.
- Phase C: compare nodal and staggered placements against the literature and current DER baseline.
- Phase D: only after the Hessian structure is verified, evaluate block-banded Newton/LDLT and dynamic integration.
- Phase E: port validated kernels to C++; formalize the local-support-to-block-sparsity statement in Lean.

## Bibliographic records

Complete DOI records are stored in [references.bib](references.bib). The project should cite these keys in experiment reports and design notes rather than relying on untracked URLs.
