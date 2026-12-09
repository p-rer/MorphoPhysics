# Segment-contact reference model and Hessian support oracle

## Purpose and boundary

This note defines a narrow reference model for validating the contact-node support premise used by the block contact-graph theorem. It is a frictionless, centerline-capsule penalty between two disjoint rod segments. It is not a complete collision pipeline and does not replace the broader contact architecture in Issue #7.

The native C++17 local-Cosserat implicit-Euler integrator was already ported and merged by PR #70. The remaining native contact work is therefore an extension of an existing dynamic solver, not the initial port of the contact-free rod integrator.

## Geometry and potential

For segment endpoints (x_a, x_b) and (x_c, x_d), the narrow-phase reference computes the clamped closest points

\[
p(s)=x_a+s(x_b-x_a),\quad q(t)=x_c+t(x_d-x_c),
\qquad (s,t)\in[0,1]^2.
\]

The centerline distance is d=|p(s*)-q(t*)|. The effective capsule radius is the sum of the two strand radii. The frictionless penalty potential is

\[
E_c=\frac{k_c}{2}\max(r_{\mathrm{eff}}-d,0)^2.
\]

This potential is continuous and continuously differentiable at activation, but its classical Hessian is not continuous there. The closest-feature map is also only piecewise smooth when the minimizer moves between interior, endpoint, or parallel-feature cases. The finite-difference Hessian oracle must therefore be evaluated away from both activation and closest-feature transitions.

The reference rejects zero-length segments, non-finite input, invalid indices, non-positive radius/stiffness, and segment pairs sharing endpoint nodes. Shared-endpoint pairs are expected to be filtered by the candidate-generation layer rather than treated as physical self-contact. The energy remains defined for parallel segments, but the current derivative and Hessian oracles reject parallel or near-parallel pairs because the closest-point minimizer is non-unique or ill-conditioned there.

## Hessian support

The potential depends only on the four endpoint positions. Therefore, in a node-block Hessian, any row or column associated with a node outside {a,b,c,d} is structurally zero. A conservative graph representation includes the clique over the four endpoint nodes, i.e. six undirected node pairs. This is the concrete modeling premise corresponding to the Lean predicates BlockInteractionHessianSupported and BlockSupportClique in MorphoPhysics/Rods/BlockLocalEnergyDerivatives.lean.

The Python reference also provides the envelope-theorem gradient on a fixed closest-feature region and a rank-one Gauss-Newton contact tangent, k g_d g_d^T, which is positive semidefinite by construction. The exact penalty Hessian includes distance-curvature terms and is not guaranteed positive semidefinite. The dense second-difference Hessian is a diagnostic oracle, not a proof of exact differentiability or exact sparsity. It verifies the implementation's support on a fixed smooth fixture. The Lean theorem remains the exact structural implication conditional on the interaction support premise.

## Solver implications

Adding this contact Hessian to the rod Hessian creates nonlocal block couplings. The 6x6 block-tridiagonal LDLT used by the contact-free native integrator cannot be applied to the fully coupled matrix without an explicit approximation or elimination argument. The current no-pivot SPD block-tridiagonal LDLT cannot directly solve the nonlocal contact system. Even a general sparse solver must not assume the exact penalty Hessian is SPD. The Python contact-coupled reference includes both a dense Cholesky oracle and a matrix-free preconditioned conjugate-gradient path. Each active contact contributes a rank-one operator update k g_d (g_d^T v), where g_d is the gradient of closest centerline distance embedded in the translational DOFs of its four endpoint nodes. The existing SPD path block LDLT is used as the PCG preconditioner; it remains the contact-free rod operator and is required to pass its no-pivot SPD factorization. Its block factors are computed once per Newton linear solve and reused for all PCG preconditioner applications. This construction preserves symmetry and positive definiteness when the base path operator is SPD and all contact coefficients are non-negative. The Python tests compare matrix-free products and PCG solutions against the dense oracle. The repository already has a reusable C++ factorization object in cpp/include/morphophysics/solvers/block_tridiagonal_ldlt.hpp: BlockTridiagonalLDLT<6>::solve(rhs) reuses the stored Cholesky blocks and multipliers. The native implementation can therefore reuse the existing factorization as the PCG preconditioner. It needs a new coupled operator/PCG iteration, but not a new path factorization kernel. Each contact term can be applied without assembling a global sparse matrix: compute the four-endpoint distance-gradient vector and add its rank-one product to the operator action, factor the path preconditioner once, and run PCG while recomputing the true residual for termination. This is the concrete candidate C++ implementation architecture, not yet a measured performance result or a convergence guarantee for large contact graphs. A first SPD-compatible native candidate is the contact Gauss-Newton tangent, but its convergence and energy behavior must be checked against the actual penalty objective. An exact-Hessian method requires an indefinite-capable solver or a safeguarded trust-region strategy. The contact graph is a Hessian coupling graph, not the raw broad-phase candidate list.

## Explicit non-goals

The reference includes dense small-system contact-augmented Newton assembly, matrix-free low-rank contact operator application, path-preconditioned CG, and a transactional backward-Euler step. This validates the frictionless penalty's integration into the existing Cosserat residual, line search, and rollback structure. The path preconditioner reuses the existing block LDLT; the contact operator does not require materializing a global sparse matrix. It does not claim zero penetration. The penalty stiffness is a numerical contact parameter and must not be confused with the rod's physical material stiffness. These remain separate design and validation obligations under Issue #7.


## Native C++ port contract for this reference scope

The native implementation corresponding to this Python reference should preserve the following operations and invariants:

1. For each active contact, compute the unique closest-feature parameters and the distance-gradient vector on the four endpoint position blocks. The contact energy and penalty gradient must use the same closest-feature state during one Newton assembly.
2. Apply the contact Gauss-Newton contribution matrix-free as y += dt^2 * k_c * g_d * dot(g_d, x). The vector is embedded only in the translational components of the four endpoint six-DOF blocks. No global sparse matrix materialization is required for this operator.
3. Keep the contact-free rod path matrix as the PCG preconditioner. Factor its block-tridiagonal SPD system once per Newton linear solve and reuse the factors for every preconditioner application. Do not silently add diagonal shifts if a Schur pivot fails.
4. Check the PCG curvature and preconditioned residual for positive finite values. Recompute the true residual b - A x before accepting convergence and report iteration-limit or breakdown failures explicitly.
5. Recompute contact geometry and the full objective during line search. A closest-feature transition is a nonsmooth event; the reference rejects locally non-unique parallel features rather than fabricating a normal. A production implementation must either preserve this rejection contract or introduce and separately validate a deterministic regularization/feature-state policy.
6. Commit the new state only after nonlinear convergence and finite diagnostics. On assembly, factorization, PCG, line-search, or commit failure, preserve the input state exactly.

The C++ parity suite should compare, on deterministic small systems, contact energy, endpoint gradient, matrix-free operator products, PCG direction versus the dense Python oracle, true residual, fixed-node elimination, accepted nonlinear steps, and rollback. It should include multiple simultaneous contacts and both active and inactive contacts. Performance evaluation should then vary node count, active contact count, contact graph degree, and stiffness-to-inertia ratio while recording iteration counts, true residuals, wall time, and failures. Hosted-runner timing alone is not a performance guarantee.
