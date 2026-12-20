# Coupled Cosserat spatial-momentum ablation study

## Purpose

This experiment quantifies the effect of selected approximations in the coupled nodal spatial-momentum backward-Euler reference added in PR #65. It is deliberately separate from the production integrator. The solver uses a dense Newton system and is intended only for small reference problems.

The sweep uses free curved/twisted initial rest geometries, no external loads, no fixed nodes, three spatial resolutions, and two time steps. Each case adds deterministic sinusoidal transverse and angular velocity perturbations to the base rigid-body velocity field, so the initial motion excites non-rigid bending and rotational response rather than testing rigid-body transport alone. The perturbation amplitudes and world-space directions are included in each case record. It reports finite-step changes in total linear and angular momentum, mechanical energy, nonlinear residuals, Newton iterations, line-search trials, and failure counts. The initial state is identical across ablations for each geometry/resolution/time-step tuple.

## Ablations

The reference mode uses configuration-dependent spatial inertia and the exact discrete elastic Hessian.

- **Frozen inertia:** freezes the spatial inertia at the beginning of the step. This changes the momentum residual and therefore changes the discrete physical approximation.
- **Gauss--Newton Jacobian:** replaces the exact elastic Hessian with its Gauss--Newton approximation in the Newton Jacobian only. It does not change the residual. If both nonlinear solves converge to the same residual tolerance, their final states should agree; iteration count, line-search activity, finite-tolerance effects, and failure rate are the relevant metrics.
- **Rayleigh damping:** enables the mass-proportional term and the frozen initial-configuration Gauss--Newton stiffness-proportional operator used by the existing reference model. Its energy change is not comparable to a conservative run without accounting for the modeled damping.

These cases intentionally separate a change to the discrete equations (frozen inertia and damping) from a change to the nonlinear linearization (Gauss--Newton versus exact Hessian). They must not be summarized under one undifferentiated “approximation error.”

## Measurements

For each completed case, the JSON report stores the full case parameters, number of completed steps, failure count, maximum absolute and relative nonlinear residuals, Newton iterations, line-search trials, initial/final elastic and kinetic energy, total mechanical-energy change, and linear/angular momentum vectors and drift about a fixed initial center-of-mass origin.

The spatial angular momentum includes both orbital and sectional spin contributions:
\[
H_O=\sum_i (x_i-O)\times m_i v_i+\sum_i R_iJ_{b,i}R_i^T\omega_i.
\]
The reported momentum metric is the relative norm change with respect to the initial momentum. It is a finite-step diagnostic, not a proof of exact discrete angular-momentum conservation.

For each ablation, the final configuration and velocities are also compared with the configuration-dependent exact-Hessian reference for the same geometry, resolution, and time step. Position errors are normalized by the physical rod length; orientation errors use the SO(3) logarithm; velocity errors are normalized by reference RMS velocity. The Gauss--Newton case is explicitly marked as sharing the same residual.

## Residual-mediated angular-momentum balance identity

For the undamped, load-free, unconstrained spatial-momentum step with configuration-dependent sectional inertia, the implemented residual gives a direct relation between the finite-step angular-momentum increment and the backward-Euler orbital update.

Write the translational and rotational chart residuals at the converged increment as \(r_{x_i}\) and \(r_{\phi_i}\), respectively. Let \(p_i=m_i v_i\), \(\ell_i=I_i(R_i)\omega_i\), \(\Delta x_i=x_i^{n+1}-x_i^n\), and \(\phi_i=\Delta t\,\omega_i^{n+1}\). With no external force, external torque, mass damping, stiffness damping, or fixed nodes, the residual definitions imply
\[
r_{x_i}=\Delta t\,(p_i^{n+1}-p_i^n)+\Delta t^2\nabla_{x_i}E,
\]
\[
J_l(\phi_i)^{-T}r_{\phi_i}
=\Delta t\,(\ell_i^{n+1}-\ell_i^n)
+\Delta t^2\nabla_{R_i}E.
\]
Here \(\nabla_{R_i}E\) is the spatial rotational energy gradient used by the residual, and \(J_l\) is the SO(3) left Jacobian associated with \(R_i^{n+1}=\exp(\phi_i^\wedge)R_i^n\).

The orbital angular-momentum increment satisfies
\[
H_{O,\mathrm{orb}}^{n+1}-H_{O,\mathrm{orb}}^n
=\sum_i \Delta x_i\times p_i^n
+\sum_i (x_i^{n+1}-O)\times(p_i^{n+1}-p_i^n).
\]
Adding the sectional-spin increment and substituting the two residual equations gives
\[
\begin{aligned}
H_O^{n+1}-H_O^n
-\sum_i \Delta x_i\times p_i^n
={}&-\Delta t\sum_i
\left((x_i^{n+1}-O)\times\nabla_{x_i}E
+\nabla_{R_i}E\right)\\
&+\frac{1}{\Delta t}\sum_i
\left((x_i^{n+1}-O)\times r_{x_i}
+J_l(\phi_i)^{-T}r_{\phi_i}\right).
\end{aligned}
\]
Objectivity of the discrete elastic energy makes the first sum zero under a superposed infinitesimal spatial rotation. Therefore, in exact arithmetic,
\[
\boxed{
H_O^{n+1}-H_O^n
-\sum_i \Delta x_i\times m_i v_i^n
=\frac{1}{\Delta t}\sum_i
\left((x_i^{n+1}-O)\times r_{x_i}
+J_l(\phi_i)^{-T}r_{\phi_i}\right).
}
\]

This gives the residual-dependent estimate
\[
\left\|H_O^{n+1}-H_O^n
-\sum_i \Delta x_i\times m_i v_i^n\right\|
\leq \frac{1}{\Delta t}\sum_i
\left(\|x_i^{n+1}-O\|\,\|r_{x_i}\|
+\|J_l(\phi_i)^{-T}r_{\phi_i}\|\right).
\]
Unlike a fixed absolute threshold, the right-hand side scales with the actual translational and rotational residuals and with the chosen origin. It is an algebraic a-posteriori residual estimate; it is **not** a rigorous floating-point error bound.

The identity does not apply unchanged to frozen inertia, nonzero Rayleigh damping, external loads, fixed nodes without reaction reconstruction, or contact forces. External loads contribute their net angular impulse; damping and constraints require their corresponding terms. Choosing the exact or Gauss--Newton Jacobian does not alter the residual identity, although it can change convergence and the residual left at the stopping point.

At the time this identity was first derived, the angular-balance unit test covered only the original straight, three-node case with its established \(2\times10^{-12}\) absolute threshold. The finite-precision extension added below evaluates the residual correction on curved/twisted geometries instead of reusing that fixed threshold. The wider 48-case ablation remains a separate finite-step drift study and does not claim exact angular-momentum conservation.

## Interpretation limits

Backward Euler is dissipative even for an undamped conservative semidiscrete model. Consequently, a decrease in mechanical energy is not by itself evidence of physical damping, and energy conservation is not an acceptance condition for this integrator. Damped and undamped cases must be reported separately. The mass and stiffness damping coefficients are numerical/model choices and are kept distinct from the physical density and constitutive stiffness.

A small nonlinear residual establishes that the selected discrete residual was solved; it does not establish physical accuracy. The independent Euler--Bernoulli/Kirchhoff spectral comparison and existing straight/curved/twisted refinement studies supply complementary evidence, but neither alone validates long-time nonlinear trajectories. The present ablation sweep is part of that evidence set and does not close Issue #55 on its own.

## Reproduction

    python -m experiments.strand_dynamics.run_cosserat_momentum_ablation --nodes 3 4 5 --geometries curved twisted --dts 0.0005 0.00025 --final-time 0.01 --output build/cosserat-momentum-ablation.json


## Non-rigid excitation extension

The ablation cases superpose a transverse nodal velocity mode and a spatially varying angular-velocity mode proportional to \(\sin(\pi s)\), where \(s\in[0,1]\) is the normalized material coordinate. Their amplitudes are 0.04 m/s and 0.6 rad/s, respectively. This removes the prior limitation in which the initial velocity field represented only a rigid-body translation and rotation. The CI horizon is extended to 0.01 s (20 or 40 steps for the two time steps). This remains a short-horizon small-system experiment; it is not a substitute for long-time validation or an independent DER trajectory comparison.


## Measured CI result (Python 3.10 and 3.12)

Workflow run `48066054865` completed successfully on both supported Python versions. The two uploaded JSON reports are identical, including all 48 cases and 36 state comparisons. Each ablation has 12 cases and 360 successfully completed time steps in aggregate (20 or 40 steps per case depending on the time step); all failure counts are zero.

| Ablation | Max Newton iterations | Max absolute residual | Max relative linear-momentum drift | Max relative angular-momentum drift | Relative mechanical-energy change |
|---|---:|---:|---:|---:|---:|
| Configuration-dependent inertia + exact Hessian | 1 | 6.30e-14 | 2.40e-15 | 2.27e-7 | -5.957e-4 to -3.237e-4 |
| Frozen inertia + exact Hessian | 1 | 7.33e-14 | 2.82e-15 | 1.37e-6 | -5.958e-4 to -3.237e-4 |
| Configuration-dependent inertia + Gauss--Newton Jacobian | 2 | 5.61e-14 | 2.91e-15 | 2.27e-7 | -5.957e-4 to -3.237e-4 |
| Configuration-dependent inertia + Rayleigh damping | 1 | 7.82e-14 | 4.99e-3 | 4.99e-3 | -1.0703e-2 to -1.0373e-2 |

For the frozen-inertia cases, the largest final-state differences relative to the configuration-dependent exact-Hessian case are 1.16e-9 in length-normalized position RMS, 3.36e-7 rad in orientation RMS, 1.41e-6 in relative linear-velocity RMS, and 6.36e-5 in relative angular-velocity RMS. For Gauss--Newton, which changes only the Jacobian and not the residual, the corresponding maxima are 4.54e-11, 5.36e-9 rad, 2.46e-8, and 1.58e-6. These are finite-tolerance differences, not distinct converged physical roots.

Backward Euler dissipates mechanical energy even in the conservative residual. Therefore the conservative energy decrease is numerical dissipation, not evidence of a physical damping law. The Rayleigh-damped momentum drift and energy loss are reported separately and are not directly comparable to the conservative cases.

This experiment now excites non-rigid transverse and rotational motion and extends the horizon to 0.01 s, but remains a short-horizon small-system ablation. It does not establish a long-time error envelope, a convergence order, or agreement with an independent DER/Kirchhoff trajectory.


## Finite-precision angular-balance regression (2026-12-21)

The residual-mediated identity above now has a finite-precision regression test in `tests/test_cosserat_angular_momentum_balance.py`. It covers 12 one-step cases: 3- and 5-node curved/twisted rods, each with uniform density and two linear density gradients (`rho(s)=950[1+g(2s/L-1)]`, `g=-0.5,0,+0.5`). The density field stays positive and has the same integrated total mass for all three gradients. The variable-density mass and sectional inertia are assembled by the row-sum quadrature in `lumped_mass_properties_variable_density`; the test independently checks total mass against `950 A sum(ell_e)` to a 64-epsilon scaled tolerance.

For every case, the test:
- solves one undamped, unconstrained, configuration-dependent-inertia backward-Euler spatial-momentum step;
- reconstructs the endpoint from the accepted chart increment;
- compares the measured angular-momentum defect after subtracting the backward-Euler orbital update with the residual-mediated correction;
- checks the discrete elastic objectivity moment separately.

The comparison envelope is `gamma_k = (k u)/(1-k u)` with binary64 unit roundoff `u=eps/2` and an explicit operation budget `k=4096 N`, scaled by the sum of norms of the contributing momentum, residual, and energy-gradient terms. This is a deliberately conservative regression envelope for these small cases, not a derived rigorous bound for NumPy/BLAS/LAPACK or arbitrary system sizes. It must not be described as a floating-point theorem. The exact-arithmetic identity and residual-dependent a-posteriori estimate remain the mathematical result; the test only checks the selected finite set of implementations and cases.

The 12-case finite-precision regression is committed on the PR #109 branch. Python PR checks #679 (workflow `50686494726`) completed successfully on code head `1277d583ff09d654fc22b3ec320be5e47264fcba`; the unit-test stage and the complete downstream rod, Exact-Newton/Gauss–Newton, and XPBD study/artifact stages passed. The density profile is parameterized by normalized rest arclength, not node index. The result validates these 12 finite-precision cases only and does not extend the identity to damping, loads, fixed nodes, frozen inertia, or contact.
