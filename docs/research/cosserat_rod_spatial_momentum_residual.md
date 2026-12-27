# Coupled nodal backward-Euler spatial-momentum rod residual

## Purpose and scope

The existing implicit-Euler rod step is a transactional nonlinear reference, but it freezes the spatial inertia at the start of the step, uses a Gauss--Newton elastic matrix, and omits the configuration-dependent rotational momentum balance. This note introduces a separate small-system residual oracle. It does not replace the existing solver or claim a variational or momentum-preserving time integrator.

The configuration uses nodal positions and material-to-world rotations. The body-frame sectional inertia is constant and symmetric positive definite. Spatial angular velocity and angular momentum are world-frame quantities. The endpoint chart is
\[
x_{n+1}=x_n+\Delta x,\qquad
R_{n+1}=\operatorname{Exp}(\widehat\phi)R_n,\qquad
v_{n+1}=\Delta x/\Delta t,\qquad
\omega_{n+1}=\phi/\Delta t.
\]
The chart is restricted to the principal rotation-vector domain.

## Semidiscrete balances

For node \(i\), let \(m_i\) be its lumped mass and \(J_{b,i}\) its body-frame sectional inertia. The configuration-dependent spatial inertia is
\[
I_i(R)=R J_{b,i}R^T.
\]
The exact continuous spatial angular-momentum balance is
\[
\dot L_i=\tau_i,\qquad L_i=I_i(R)\omega_i.
\]
Because \(\dot I=[\omega]I-I[\omega]\), this is equivalent to the Euler equation
\[
I\dot\omega+\omega\times(I\omega)=\tau.
\]
Thus the gyroscopic contribution is implicit in the time derivative of spatial angular momentum; it must not be removed by freezing \(I\) while claiming to solve the same balance.

The selected endpoint backward-Euler balance, with mass-proportional damping coefficient \(\alpha_m\geq0\), is
\[
(1+\Delta t\alpha_m)L_{n+1}-L_n-\Delta t\tau_{\rm ext}
+\Delta t\,g_\theta=0,
\]
where \(g_\theta\) is the endpoint world-frame rotational gradient of the elastic energy. Multiplication by \(\Delta t\) and substitution of the endpoint chart gives the world-frame covector
\[
q_i=(1+\Delta t\alpha_m)I_i(R_{n+1})\phi_i
-\Delta t I_i(R_n)\omega_{n,i}
-\Delta t^2\tau_{{\rm ext},i}
+\Delta t^2 g_{\theta,i}.
\]
The residual in increment coordinates is its cotangent pullback
\[
r_{\phi,i}=J_l(\phi_i)^Tq_i.
\]
The transpose is required by invariance of virtual work. Omitting it mixes world-frame torque covectors with coordinate covectors.

The translational balance is
\[
r_{x,i}=(1+\Delta t\alpha_m)m_i\Delta x_i
-\Delta t m_i v_{n,i}
-\Delta t^2 f_{{\rm ext},i}
+\Delta t^2 g_{x,i}=0.
\]
Here \((g_x,g_\theta)=\nabla E\) is the exact endpoint gradient of the current discrete shear/stretch and bend/twist energy. The optional stiffness-proportional Rayleigh term reproduces the existing reference step's frozen initial-configuration Gauss--Newton operator:
\[
r_{\rm damp,k}=\Delta t\,\alpha_k K_{\rm GN}(q_n)\Delta q.
\]
This is deliberately a frozen operator, not a consistent configuration-dependent damping tangent.

## Exact residual Jacobian

For a rotational coordinate direction \(v\), the induced spatial rotation direction is
\[
a=J_l(\phi)v.
\]
Therefore
\[
DI[a]=[a]I-I[a],
\]
and
\[
D(I\phi)[v]=(DI[a])\phi+Iv.
\]
The derivative of the pulled-back momentum covector contains both terms
\[
D(J_l^Tq)[v]=D(J_l^T)[v]q+J_l^TDq[v].
\]
The implementation also differentiates the elastic chart gradient. Let \(P\) be block diagonal with translation blocks \(I_3\) and rotational blocks \(J_l(\phi_i)\). If \(G=\nabla E\) and \(H\) is the exact Hessian in endpoint world-left exponential coordinates, the rotational chart change \(\eta=\log(\exp(\phi+\delta)\exp(-\phi))\) has
\[
D\eta[v]=J_l(\phi)v,\qquad
D^2\eta[u,v]=D J_l(\phi)[v]u
-\tfrac12(J_l(\phi)v)\times(J_l(\phi)u).
\]
Consequently, the coordinate-gradient Jacobian contains both the derivative of the left-Jacobian covector pullback and this noncommutative chart-connection term:
\[
D(P^TG)[v]
=P^THPv+C_{\rm chart}v,
\]
with rotational block entries
\[
(C_{\rm chart})_{u,v}
=G_\theta^T\left(
D J_l(\phi)[v]u
-\tfrac12(J_l(\phi)v)\times(J_l(\phi)u)
\right).
\]
The cross-product correction is required because the exponential chart is not additive in the Lie algebra. It also makes the elastic coordinate Hessian symmetric in the absence of the inertial terms. Omitting this contribution would differentiate the tangent gradient in an inconsistent chart.

The oracle builds the full dense Jacobian for small systems. It supports two controlled ablations: configuration-dependent endpoint inertia versus the inertia frozen at the beginning of the step, and the exact elastic Hessian versus the Gauss--Newton approximation. The latter changes the nonlinear Jacobian but not the residual itself; with complete convergence, both choices target the same residual root, so their differences must be reported through iteration counts, failures, and finite-tolerance effects rather than interpreted as different physical equations. The exact Hessian may be indefinite in a deformed configuration, so an SPD-only block LDLT cannot be substituted without changing the nonlinear solve strategy.

## Verification

The tests compare the complete nodal residual Jacobian with centered finite differences over a three-node curved and twisted rod, anisotropic positive-definite constitutive matrices, distinct nodal inertias, nonzero velocities, nonzero endpoint loads, and both zero and nonzero mass damping. A separate superposed-rigid-rotation test checks that the translational and rotational residual components transform covariantly.

The residual uses constant endpoint external force and torque within a step. Endpoint-dependent loads require their own derivatives and are not supported by this oracle. Stiffness-proportional Rayleigh damping is included only as the same frozen initial-configuration Gauss--Newton operator as in the existing step; a fully consistent configuration-dependent damping operator remains outside scope.

## Relation to independent rod literature

Bergou et al. (2008) formulate Discrete Elastic Rods using a centerline, parallel-transport/Bishop frames, curvature binormals and a material-frame twist angle; the paper treats the centerline dynamically while the material frame is quasistatic. It is therefore a valuable geometric and constitutive reference, but not a direct oracle for fully dynamic sectional rotational inertia.

Giusteri et al. (2022) formulate geometrically exact Cosserat rod dynamics using \(\mathfrak{se}(3)\) strain/velocity variables on a staggered spatial grid and a semi-implicit time update. Their placement of momenta on nodes and stresses/strains on segments differs from the present nodal energy discretization. The present residual is consequently compared to that literature at the balance-law and structural level, not asserted to be a reproduction of its scheme.

Jung et al. (2011) provide a discrete-mechanics treatment of Cosserat rod static equilibria and frame-indifference/conservation structure. This is relevant to future variational and symmetry-preserving time discretizations, but static equilibrium agreement alone does not validate the present backward-Euler trajectory.

## Validation boundary

The residual/Jacobian pair provides an independently finite-differenced local nonlinear system for the chosen nodal discrete energy and endpoint momentum balance. The dense exact-Newton step is a small-system reference and is not intended as a production solver. It does not yet establish a long-time dynamic error envelope, a DER trajectory match, exact conservation under finite-step integration, or performance superiority. Those require reproducible multi-resolution experiments and a scheme-matched external reference. No production solver or C++ implementation is changed by this work.

## Finite-precision angular-momentum regression

The residual-mediated angular-momentum identity is checked against the finite-precision backward-Euler endpoint reconstruction in `tests/test_cosserat_angular_momentum_balance.py`. The regression now spans 24 one-step cases: 3/5 nodes × `dt` in `{0.00025, 0.0005}` s × curved/twisted rest geometry × density gradient `g` in `{-0.5, 0, +0.5}`. The mesh and timestep dimensions are varied independently; this is a two-value sensitivity check, not a measured temporal convergence order.

Each case independently checks the linearly varying-density mass integral, the residual-corrected angular-momentum defect, and discrete elastic objectivity. The finite-precision envelope uses `gamma_k = ku/(1-ku)`, `u = eps/2`, and `k = 4096 N`, scaled by the sum of contributing term norms. This is an empirical regression envelope for the tested NumPy operations, not a rigorous floating-point error theorem or a bound for arbitrary BLAS/LAPACK implementations. The 24-case regression passed in the Python unit-test stage at code head `1e0b88701a45861f21a20b93e243e191c0739569` (271 tests total).
