# Python oracle for the SO(3) backward-Euler spatial-momentum residual

## Scope and conventions

This module is a local, single-sectional reference for the world-frame, left-multiplicative chart
\[
R_{n+1}=\operatorname{Exp}(\widehat\phi)R_n,
\qquad \omega_{n+1}=\phi/\Delta t.
\]
Rotations map body coordinates to world coordinates. Angular velocity, angular momentum, torque, and the endpoint elastic rotational gradient are world-frame quantities. The body inertia is symmetric positive definite.

The selected time discretization is backward Euler applied to the spatial angular-momentum balance:
\[
L_{n+1}-L_n-\Delta t(\tau_{\rm ext}-g_\theta)=0,
\qquad L=I(R)\omega,\quad I(R)=RJ_bR^T.
\]
After substituting the endpoint chart velocity and pulling the covector back to increment coordinates:
\[
r(\phi)=J_l(\phi)^Tq(\phi)=0,
\]
\[
q=I(R_{n+1})\phi-\Delta t I(R_n)\omega_n
-\Delta t^2\tau_{\rm ext}(\phi)+\Delta t^2g_\theta(\phi).
\]
The root is unchanged by the invertible chart pullback within the principal chart, but the Newton matrix is that of the pulled-back residual and therefore includes its derivative.

This is one consistent backward-Euler spatial-momentum choice. It is not claimed to be a variational integrator, a momentum-preserving integrator, or the complete flexible-rod equations. No production integrator is changed.

## Exact directional derivative

For \(v\in\mathbb R^3\), let \(a=J_l(\phi)v\). Then
\[
DI[a]=[a]_\times I-I[a]_\times,
\]
\[
Dq[v]=(DI[a])\phi+Iv
-\Delta t^2D\tau_{\rm ext}[v]+\Delta t^2Dg_\theta[v],
\]
and
\[
Dr[v]=D(J_l^T)[v]q+J_l^TDq[v].
\]

The module evaluates \(DJ_l[v]\) analytically by differentiating the closed form
\[
J_l=I+A(s)[\phi]_\times+B(s)[\phi]_\times^2,
\quad s=\phi^T\phi,
\]
including a series expansion near zero to avoid cancellation. The API accepts the endpoint field Jacobians \(D\tau_{\rm ext}/D\phi\) and \(Dg_\theta/D\phi\) explicitly. These are derivatives of world-frame vector components with respect to the increment coordinates; callers must include all endpoint-configuration dependence. Omitting them is valid only for fields actually held constant with respect to \(\phi\).

## Verification

The tests cover:
- The analytic directional derivative of \(J_l\) against central finite differences, including the zero-increment limit.
- The spatial-inertia differential against independent perturbed-rotation evaluation.
- The complete residual Jacobian against central finite differences for 100 seeded randomized positive-definite body inertias, initial orientations, angular velocities, increments, time steps, and affine endpoint torque/gradient fields.
- Invalid chart increments, non-positive time steps, and malformed derivative inputs.

The finite-difference comparison is a numerical consistency check of the implemented formula, not a proof of the derivation. The algebraic decomposition and spatial-inertia differential are separately tested. The endpoint torque and elastic-gradient Jacobians remain caller-supplied, so this oracle does not yet supply the Cosserat rod's coupled elastic Hessian or Rayleigh damping derivative.

## Deliberate exclusions and next work

This oracle excludes translation, inter-section elastic coupling, damping, constraints, contact, and nonlinear solve policy. The next step is to derive and assemble the multi-section elastic gradient/Jacobian from the existing discrete Cosserat energy, then compare a small coupled dense system against independent directional finite differences. Only after that should the complete rod residual be integrated or its solver structure reconsidered.
