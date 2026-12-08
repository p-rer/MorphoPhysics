# Cosserat derivative reference oracle

## Coordinate convention

The reference derivative layer uses a local tangent vector with six components per node. The first three components are additive world-frame translations. The last three are left-trivialized world-frame rotation increments, applied as

    x_i(delta) = x_i + delta_x_i
    R_i(delta) = Exp(delta_theta_i) R_i

This retraction preserves SO(3) up to floating-point error and gives a reproducible coordinate chart around the configuration. It is not a global parameterization; the rotation logarithm and finite-difference stencil become ill-conditioned near the pi cut locus.

## Current implementation

The module `cosserat_derivatives.py` provides centered finite-difference energy gradients and a dense second-difference Hessian. These routines are deliberately reference oracles for small systems, not production derivatives or a scalable solver. The Hessian uses O(n_dof^2) energy evaluations and storage and should not be used in runtime simulation.

For an energy assembled as a sum of edge terms, each term depends only on nodes i and i+1. Therefore the exact Hessian in node-ordered tangent coordinates has zero blocks whenever |i-j| > 1. The finite-difference test checks this support property on a perturbed curved configuration. This test does not establish that a future additional energy (contact, nonlocal friction, long-range constraints, or global stabilization) has the same stencil.

## Validation and next gates

- Check directional first derivatives against independent centered energy differences.
- Check Hessian symmetry and off-stencil block magnitudes over several step sizes.
- Compare the finite-difference Hessian against a separately derived analytic or automatic-differentiation implementation.
- Derive element-local Jacobians and tangent blocks on SO(3), including the differential of Log and the chosen left/right trivialization.
- Verify rest-state null modes and objectivity of the tangent operator.
- Assemble a small dense reference Hessian, then verify the block-banded extraction and C++ factorization against it.
- Do not infer positive definiteness from locality. Rigid modes, boundary conditions, constitutive parameters, and deformed configurations determine definiteness.

## Scope boundary

This work only establishes a numerical differentiation convention and tests the sparsity implied by the existing pairwise energy. It does not provide an analytic Hessian, a dynamic integrator, a contact model, or a proof that the physical discretization avoids shear locking.
