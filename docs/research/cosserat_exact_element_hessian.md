# Exact discrete Cosserat element energy Hessian

## Scope and coordinates

This note describes the exact second derivative of the current quadratic, shearable discrete Cosserat edge energy. For one edge, the local variables are ordered as
\[
q_e=(x_i,\theta_i,x_j,\theta_j),
\]
where translations are additive in world coordinates and rotations use the world-frame left chart
\[
R_i(\delta)=\operatorname{Exp}(\widehat{\delta\theta_i})R_i.
\]
The edge strains are
\[
s=\frac{R_i^T(x_j-x_i)}{L_0}-s_0,
\qquad
k=\frac{1}{L_0}\phi,
\qquad
\phi=\operatorname{Log}(R_i^TR_jR_{ij,0}^T).
\]
The energy is
\[
E_e=\frac{L_0}{2}
\left(s^TK_s s+k^TK_k k\right).
\]
This is exact for the model and chart above. It does not assert that the constitutive model is a continuum-exact Cosserat discretization or that the time integrator has been changed.

## First derivative

Let \(A(\phi)=J_l(\phi)^{-1}\), \(e=x_j-x_i\), and \(R_i\) denote the current left endpoint frame. With world-left rotational increments,
\[
D\phi[\delta q]
=A(\phi)R_i^T(\delta\theta_j-\delta\theta_i).
\]
The shear differential is
\[
Ds[\delta q]
=\frac{R_i^T}{L_0}
\left(\delta x_j-\delta x_i+[e]_\times\delta\theta_i\right).
\]
These are the columns already returned by `segment_strain_jacobians`.

## Second derivative of shear/stretch strain

For two local directions \(a,b\), let \(A_i=[\theta_{i,a}]_\times\), \(B_i=[\theta_{i,b}]_\times\), and \(\delta e_a=\delta x_{j,a}-\delta x_{i,a}\). The second derivative follows from
\[
\operatorname{Exp}(-\widehat\theta_i)
=I-\widehat\theta_i+\frac12\widehat\theta_i^2+O(\|\theta_i\|^3),
\]
giving
\[
D^2s[a,b]=\frac{R_i^T}{L_0}
\left[
\frac12(A_iB_i+B_iA_i)e
-A_i\delta e_b-B_i\delta e_a
\right].
\]
The mixed translation-rotation terms are retained; omitting them would make the Hessian incorrect for deformed centerlines.

## Second derivative of curvature/twist strain

Define
\[
Q=R_i^TR_jR_{ij,0}^T,
\quad
\xi_a=R_i^T(\theta_{j,a}-\theta_{i,a}),
\quad
\xi_b=R_i^T(\theta_{j,b}-\theta_{i,b}).
\]
The first left-trivialized differential is \(DQ[a]Q^T=[\xi_a]_\times\). The mixed derivative of the endpoint exponentials is encoded by
\[
M_{ab}=\frac12(A_iB_i+B_iA_i+A_jB_j+B_jA_j)
-A_iB_j-B_iA_j,
\]
where \(A_j=[\theta_{j,a}]_\times\), \(B_j=[\theta_{j,b}]_\times\). Differentiating the left-trivialized differential yields
\[
D_b\big(DQ[a]Q^T\big)
=R_i^TM_{ab}R_i-[\xi_a]_\times[\xi_b]_\times.
\]
This expression is skew-symmetric analytically; the implementation checks that property before applying the vee map. Write its vee as \(\zeta_{ab}\).

Since \(D\phi[a]=A(\phi)\xi_a\), differentiating once more gives
\[
D^2\phi[a,b]
=DA(\phi)[A(\phi)\xi_b]\,\xi_a
+A(\phi)\zeta_{ab}.
\]
The first term uses the directional derivative of the inverse left Jacobian added in PR #62. The second term carries the simultaneous endpoint-frame and product-chart contributions. The expression differentiates both endpoint rotations in the same left-increment chart; it is not merely the derivative of \(A(\phi)\) with \(R_i\) held fixed. Finally,
\[
D^2 k[a,b]=L_0^{-1}D^2\phi[a,b].
\]

## Exact energy Hessian

Stack the six strain components as \(\varepsilon=(s,k)\), define \(K=\operatorname{diag}(K_s,K_k)\), and let \(J=D\varepsilon\). The exact local energy Hessian is
\[
H_e=L_0\left[
J^TKJ+
\sum_{c=1}^6(K\varepsilon)_cD^2\varepsilon_c
\right].
\]
The second term is evaluated from the strain Hessian tensors without numerical symmetrization. Its symmetry is checked as a diagnostic of the derivation and implementation. Element contributions remain path-local and assemble into a block-tridiagonal global Hessian.

At zero strain, the residual-weighted curvature term vanishes and the exact Hessian reduces to the Gauss–Newton matrix. Away from rest, the exact Hessian can be indefinite even when the material matrices are positive definite and the Gauss–Newton matrix is positive semidefinite. Therefore the exact matrix must not be passed to an SPD-only solver without a separate definiteness strategy.

## Verification and limitations

The tests compare (i) directional contractions of the analytic strain Hessians against centered second differences of the strain map, and (ii) the assembled exact energy Hessian against the independent dense second-difference energy oracle. Additional checks cover rest-state reduction, unmodified Hessian symmetry, path sparsity, a deformed state with negative exact-Hessian curvature, and rejection near the SO(3) logarithm cut locus.

These are finite-dimensional numerical consistency checks for the chosen discrete energy and local chart. They do not by themselves validate the physical time-discrete equations, prove a floating-point error bound, establish solver convergence, or replace comparison with an independent DER/Kirchhoff-rod model. No production integrator or solver is changed by this increment.
