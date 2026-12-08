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


## Analytic element strain Jacobians (research implementation)

The module `experiments/strand_dynamics/cosserat_analytic.py` now derives the exact first derivative of the current edge strain map in the same world-frame left-trivialized nodal coordinates. For an edge from node i to i+1, let

    e = x_(i+1) - x_i
    q = R_i^T e / L_i
    D = R_i^T R_(i+1) (R_i^rest^T R_(i+1)^rest)^T
    phi = Log(D)

For world-frame increments R_k(delta) = Exp(delta_theta_k) R_k, the shear derivative uses

    dq/dx_i = -R_i^T/L_i,  dq/dx_(i+1) = R_i^T/L_i
    dq/dtheta_i = R_i^T [e]/L_i

and the curvature derivative is

    dphi = J_l(phi)^(-1) R_i^T (dtheta_(i+1) - dtheta_i).

The implementation evaluates the closed-form inverse SO(3) left Jacobian, with a small-angle series and explicit rejection near the logarithm cut locus. Each edge Jacobian is 6x12, ordered as [translation, rotation] for its two endpoints. Tests compare every local column against independent centered perturbations of the actual rod strain implementation, and compare the assembled analytic energy gradient against the dense finite-difference gradient oracle.

The routine `gauss_newton_element_hessians` returns L J^T K J element blocks. These are symmetric positive-semidefinite Gauss-Newton approximations for the current quadratic strain energy; they are not the exact nonlinear Hessian because they omit residual-weighted second derivatives of the strain map. Consequently, their PSD property must not be confused with positive definiteness of the assembled physical tangent or with convergence of a nonlinear solver. The implementation remains a Python research reference and has not yet been ported to C++.

The next validation gate is to run the new tests on Python 3.10/3.12, inspect error over several perturbation magnitudes and configurations (including small rotations and near-cut-locus rejection), and then compare the assembled Gauss-Newton operator against dense reference products before choosing a nonlinear solve strategy.


The dense reference assembler `assemble_gauss_newton_hessian` scatters each 12x12 element block into the corresponding adjacent-node 6x6 block positions. Its tests verify global symmetry, positive semidefiniteness up to a stated floating-point tolerance, and exact zeros outside the node-block tridiagonal stencil. A second gradient test uses non-diagonal SPD shear and curvature metrics, so the derivative check is not restricted to diagonal material parameters. These remain small-system reference checks; the assembled dense matrix is not intended for production storage.
