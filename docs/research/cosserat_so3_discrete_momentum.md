# SO(3) increment coordinates and the backward-Euler spatial-momentum balance

## Scope

This note derives the kinematic differential and the coordinate pullback required by the current world-frame, left-multiplicative update

\[
R_{n+1}=\operatorname{Exp}(\widehat\phi)R_n,
\qquad \omega_{n+1}=\phi/\Delta t.
\]

It does **not** claim that the resulting scheme is a variational integrator, a momentum-conserving integrator, or the complete flexible-rod residual. It specifies one consistent backward-Euler discretization of the spatial angular-momentum balance and identifies the terms that its exact coordinate Jacobian must contain.

## 1. Convention and kinematics

Rotations map body coordinates to world coordinates. Angular velocity, angular momentum, and applied torque are represented in world coordinates. The hat map satisfies \(\widehat a b=a\times b\). The update is left multiplicative, so the endpoint world-frame perturbation is

\[
R_{n+1}(\epsilon)=\operatorname{Exp}(\widehat{\phi+\epsilon\delta\phi})R_n.
\]

By the differential of the exponential map,

\[
\operatorname{Exp}(\widehat{\phi+\epsilon\delta\phi})
\operatorname{Exp}(-\widehat\phi)
=I+\epsilon\widehat{J_l(\phi)\delta\phi}+O(\epsilon^2),
\]

and hence

\[
\delta\theta=J_l(\phi)\delta\phi,
\qquad
J_l(\phi)=I+\frac{1-\cos\theta}{\theta^2}\widehat\phi
+\frac{\theta-\sin\theta}{\theta^3}\widehat\phi^2,
\quad \theta=\|\phi\|.
\]

The analytic limit at zero is the identity. The chart is singular at nonzero multiples of \(2\pi\); the implementation's stricter increment bound below \(\pi\) avoids the principal-log ambiguity and remains within a nonsingular chart.

For a constant world angular velocity over the step, \(R(t)=\operatorname{Exp}((t-t_n)\widehat\omega_{n+1})R_n\), giving \(\phi=\Delta t\,\omega_{n+1}\). This relation is specific to the chosen exponential interpolation; it is not a generic identity for arbitrary time-varying angular velocity.

## 2. Cotangent pullback

Let \(\tau\) be a world-frame torque at the endpoint. Its virtual work is

\[
\delta W=\tau^T\delta\theta
=\tau^TJ_l(\phi)\delta\phi.
\]

Therefore the generalized force covector conjugate to \(\phi\) is

\[
Q_\phi=J_l(\phi)^T\tau.
\]

The transpose is required by virtual-work invariance. Using \(\tau\) directly as a force in increment coordinates is incorrect except in the limit where \(J_l\) is approximately the identity or for special torque directions.

For a potential \(E(R_{n+1})\), define its world-frame rotational gradient by
\(\delta E=g_\theta^T\delta\theta\). The increment-coordinate gradient is then
\(\nabla_\phi E=J_l(\phi)^Tg_\theta\).

## 3. Backward-Euler spatial angular-momentum balance

For a section with body inertia \(J_b\), define

\[
I(R)=RJ_bR^T,\qquad L=I(R)\omega.
\]

The continuous spatial balance is \(\dot L=\tau\), equivalent to
\(I\alpha+\omega\times(I\omega)=\tau\) when
\(\dot I=[\omega]I-I[\omega]\). A backward-Euler endpoint balance is

\[
L_{n+1}-L_n-\Delta t\,\tau_{n+1}=0.
\]

Using \(\omega_{n+1}=\phi/\Delta t\), multiplying by \(\Delta t\), and pulling the covector back to increment coordinates gives

\[
r_\phi
=J_l(\phi)^T\left(
I(R_{n+1})\phi-\Delta t\,I(R_n)\omega_n
-\Delta t^2\tau_{\mathrm{ext},n+1}
\right)
+\Delta t^2\nabla_\phi E(R_{n+1})=0.
\]

Here the elastic torque is \(-g_\theta\), while \(\nabla_\phi E=J_l^Tg_\theta\). Equivalently, the last term may be written explicitly as
\(\Delta t^2J_l^Tg_\theta\). Rayleigh damping torques, if evaluated at the endpoint, must be included in the same world-frame torque balance and pulled back by \(J_l^T\).

This is a backward-Euler discretization of the spatial momentum balance, not the unique possible Lie-group time discretization. In particular, it is not obtained merely by replacing \(\omega\) with \(\phi/\Delta t\) in the continuous Euler equation.

### Correction to the unpulled candidate

The candidate
\[
I(R_{n+1})\phi-\Delta t I(R_n)\omega_n
+\Delta t^2\nabla_\phi E
\]
mixes a world-frame momentum covector with an increment-coordinate potential gradient. The momentum difference must also be pulled back. The consistent residual above contains
\(J_l(\phi)^T\) multiplying the entire world-frame momentum/torque balance. The candidate and corrected residual agree only at zeroth order as the increment tends to zero; their first-order terms already differ, and they are not equivalent for general finite rotations.

## 4. Exact Jacobian structure

Write
\[
m(\phi)=I(R_{n+1})\phi-\Delta t L_n-\Delta t^2\tau_{\mathrm{ext}},
\quad r_\phi=J_l(\phi)^Tm(\phi)+\Delta t^2\nabla_\phi E.
\]

For a direction \(v\), let \(a=J_l(\phi)v\). The spatial-inertia differential is

\[
D I[a]=\widehat a I-I\widehat a,
\]

so

\[
D m[v]=(\widehat a I-I\widehat a)\phi+Iv
-\Delta t^2D\tau_{\mathrm{ext}}[v].
\]

The exact directional Jacobian is therefore

\[
D r_\phi[v]
=D(J_l^T)[v]m+J_l^TDm[v]
+\Delta t^2D(\nabla_\phi E)[v].
\]

The first term, the configuration-dependent inertia term in \(Dm\), and the derivative of the pulled-back elastic gradient are all required. A Gauss-Newton approximation may omit selected second-derivative terms, but it must be named and its error measured; it is not the exact Jacobian.

## 5. Implications for the existing implementation

The current integrator stores a world-frame angular velocity and updates orientation with a left exponential. It currently constructs a frozen mass block at the beginning of the step, forms \(\omega_{n+1}=\phi/\Delta t\), and minimizes an incremental quadratic objective with a chart-transformed elastic Gauss-Newton Hessian. That is a useful transactional numerical reference, but it is not the residual derived above: its inertia is frozen, the spatial gyroscopic balance is absent, and the exact derivative of the SO(3) pullback is absent.

The current \(J_l\) implementation is already used to transform elastic gradients and Gauss-Newton blocks. The tests added with this note independently verify its differential convention and virtual-work pullback. They do not yet validate the complete residual or its Jacobian.

## 6. Verification boundary and next derivation

The accompanying tests compare the differential of the exponential map with central finite differences for deterministic nonzero increments and verify the cotangent virtual-work identity. These are local kinematic checks, not a substitute for an independent derivation of the complete residual Jacobian.

The next implementation increment must provide: (i) a pure-Python residual for the spatial-momentum backward-Euler choice, (ii) an independently assembled dense directional Jacobian including \(D J_l\), \(D I\), and the elastic Hessian pullback, (iii) central-difference checks over randomized admissible rotations and inertia tensors, and (iv) a comparison against the current frozen-inertia/Gauss-Newton step. No change to the production/reference integrator is justified by this note alone.
