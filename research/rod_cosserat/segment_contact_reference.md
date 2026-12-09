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

The reference rejects zero-length segments, non-finite input, invalid indices, non-positive radius/stiffness, and segment pairs sharing endpoint nodes. Shared-endpoint pairs are expected to be filtered by the candidate-generation layer rather than treated as physical self-contact.

## Hessian support

The potential depends only on the four endpoint positions. Therefore, in a node-block Hessian, any row or column associated with a node outside {a,b,c,d} is structurally zero. A conservative graph representation includes the clique over the four endpoint nodes, i.e. six undirected node pairs. This is the concrete modeling premise corresponding to the Lean predicates BlockInteractionHessianSupported and BlockSupportClique in MorphoPhysics/Rods/BlockLocalEnergyDerivatives.lean.

The Python second-difference Hessian is a diagnostic oracle, not a proof of exact differentiability or exact sparsity. It verifies the implementation's support on a fixed smooth fixture. The Lean theorem remains the exact structural implication conditional on the interaction support premise.

## Solver implications

Adding this contact Hessian to the rod Hessian creates nonlocal block couplings. The 6x6 block-tridiagonal LDLT used by the contact-free native integrator cannot be applied to the fully coupled matrix without an explicit approximation or elimination argument. A future native implementation must either assemble a general sparse coupled system or state and validate a split/lagged contact approximation. The contact graph is a Hessian coupling graph, not the raw broad-phase candidate list.

## Explicit non-goals

This reference does not implement broad phase, persistent contact state, friction, CCD, conservative advancement, contact stabilization, cross-section director-dependent contact geometry, or multi-contact nonlinear solve. It does not claim zero penetration. The penalty stiffness is a numerical contact parameter and must not be confused with the rod's physical material stiffness. These remain separate design and validation obligations under Issue #7.
