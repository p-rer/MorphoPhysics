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

## Interpretation limits

Backward Euler is dissipative even for an undamped conservative semidiscrete model. Consequently, a decrease in mechanical energy is not by itself evidence of physical damping, and energy conservation is not an acceptance condition for this integrator. Damped and undamped cases must be reported separately. The mass and stiffness damping coefficients are numerical/model choices and are kept distinct from the physical density and constitutive stiffness.

A small nonlinear residual establishes that the selected discrete residual was solved; it does not establish physical accuracy. The independent Euler--Bernoulli/Kirchhoff spectral comparison and existing straight/curved/twisted refinement studies supply complementary evidence, but neither alone validates long-time nonlinear trajectories. The present ablation sweep is part of that evidence set and does not close Issue #55 on its own.

## Reproduction

    python -m experiments.strand_dynamics.run_cosserat_momentum_ablation --nodes 3 4 5 --geometries curved twisted --dts 0.0005 0.00025 --final-time 0.01 --output build/cosserat-momentum-ablation.json


## Non-rigid excitation extension

The ablation cases superpose a transverse nodal velocity mode and a spatially varying angular-velocity mode proportional to \(\sin(\pi s)\), where \(s\in[0,1]\) is the normalized material coordinate. Their amplitudes are 0.04 m/s and 0.6 rad/s, respectively. This removes the prior limitation in which the initial velocity field represented only a rigid-body translation and rotation. The CI horizon is extended to 0.01 s (20 or 40 steps for the two time steps). This remains a short-horizon small-system experiment; it is not a substitute for long-time validation or an independent DER trajectory comparison.
