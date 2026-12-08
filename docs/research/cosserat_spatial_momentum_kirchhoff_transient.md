# Spatial-momentum objectivity and Kirchhoff transient validation

## Purpose and scope

This study extends the small-system spatial-momentum reference from algebraic checks to a clamped dynamic response. It has two separate validation layers: (1) objectivity of the configuration-dependent spatial-momentum time step under a superposed rigid transformation, and (2) a small-amplitude cantilever transient compared with the analytical Euler--Bernoulli/Kirchhoff first mode. The second comparison is an independent continuum-limit reference, not a nonlinear code-to-code DER comparison.

The discrete rod remains shearable and retains sectional rotary inertia. The analytical Kirchhoff limit assumes negligible shear deformation and negligible cross-sectional rotary inertia. Differences remaining at fine resolution may therefore represent model discrepancy as well as spatial and temporal discretization error.

## Fixed-node constraint in the spatial-momentum solve

Let (F) be the set of fully fixed node indices and (mathcal{F}) its complement. Fixed nodes require zero initial linear and angular velocity and zero configuration increment:
[
Delta_i=(delta x_i,phi_i)=0,qquad iin F.
]
The free-node residual is the original spatial-momentum balance. The fixed-node residual is replaced by the algebraic constraint residual (r_i=Delta_i). In the Newton Jacobian, the corresponding six rows and six columns are eliminated and replaced by an identity pivot. This is an exact Dirichlet constraint on the nodal configuration and avoids penalty stiffness. The constraint reaction is not reconstructed in this research step and must not be inferred from the fixed-node residual, which is the prescribed kinematic constraint.

The implementation rejects duplicate/out-of-range indices, the all-fixed case, and fixed nodes with nonzero input velocities. Failed assembly or nonlinear solves preserve the caller's original state.

## Objectivity transformation

For any constant (Qin SO(3)) and translation (cinmathbb{R}^3), transform the reference geometry, state, and world-frame loads as
[
egin{aligned}
x_i'&=Qx_i+c,& R_i'&=QR_i,\
v_i'&=Qv_i,& omega_i'&=Qomega_i,\
f_i'&=Qf_i,& 	au_i'&=Q	au_i.
end{aligned}
]
The material constitutive matrices and body-frame sectional inertia are unchanged. Since (R_i'J_i^bR_i'^T=Q(R_iJ_i^bR_i^T)Q^T), the spatial inertia transforms covariantly. The discrete strain energy is invariant and each world-frame vector block of the momentum residual rotates by (Q). Consequently, after solving with identical tolerances, the transformed endpoint must satisfy (x_i'^{n+1}=Qx_i^{n+1}+c), (R_i'^{n+1}=QR_i^{n+1}), (v_i'^{n+1}=Qv_i^{n+1}), and (omega_i'^{n+1}=Qomega_i^{n+1}), up to floating-point and nonlinear stopping tolerances.

The test covers straight, curved, and twisted rest configurations, a non-rigid initial perturbation, a clamped root, and nonzero mass/stiffness-proportional damping. The test is applied to the configuration-dependent inertia + exact-Hessian spatial-momentum step, rather than relying only on the earlier frozen-inertia implicit-Euler path.

## Independent Euler--Bernoulli/Kirchhoff cantilever transient

For a uniform beam with length (L), area (A), second moment (I), density (ho), and Young's modulus (E), the linear bending equation is
[
ho A,ddot w+EI,w''''=0.
]
The first clamped-free wavenumber is the positive root (eta_1) of
[
cosheta_1coseta_1=-1,qquad
eta_1=1.875104068711961.
]
The first angular frequency is
[
omega_1=eta_1^2sqrt{rac{EI}{ho A L^4}}.
]
With
[
sigma_1=rac{cosheta_1+coseta_1}
{sinheta_1+sineta_1},
]
the normalized first mode is
[
arphi(s)=
rac{cosh(eta_1s)-cos(eta_1s)
-sigma_1[sinh(eta_1s)-sin(eta_1s)]}
{cosheta_1-coseta_1
-sigma_1(sinheta_1-sineta_1)},quad sin[0,1].
]
The initial centerline displacement is (w(s,0)=a_0arphi(s)) and the initial section orientation follows the small-slope director field (	heta(s,0)=a_0arphi'(s)/L). Initial velocities and external loads are zero; node 0 is clamped. The analytical modal response is (a(t)=a_0cos(omega_1t)).

The numerical model uses unchanged physical material parameters across all resolutions. The baseline run uses (L=1,mathrm{m}), (r=0.02,mathrm{m}), (ho=1000,mathrm{kg/m^3}), (E=1,mathrm{MPa}), (
u=0.3), shear correction 1, and (a_0=1,mathrm{mm}). It compares 5, 9, and 17 nodes at (Delta t=0.02,mathrm{s}) and (0.01,mathrm{s}), over (0.5,mathrm{s}). Every case records modal-amplitude and tip-displacement histories, true nonlinear residuals, Newton iterations, energy change, and failure count.

The spatial reference is the finest computed resolution for the same time step; the temporal reference is the smaller time step for the same node count. These are refinement-consistency metrics, not exact-error estimators. The analytical continuum mode supplies a separate reference-error metric for each resolution and time step. Because backward Euler is dissipative, the difference from the undamped analytical cosine includes numerical time-integration dissipation. It is not interpreted as a constitutive damping coefficient or as a conservation defect of the continuous model.

## Relation to published rod models

Bergou et al.'s Discrete Elastic Rods (DER) method evolves the centerline while determining the material frame quasistatically, which is different from the present fully dynamic nodal cross-section rotations and sectional inertia. Giusteri et al. formulate geometrically exact Cosserat dynamics using momenta/velocities at nodes and stresses/strains at segment midpoints on a staggered grid, with semi-implicit time integration. That formulation is a strong future nonlinear reference, but its staggered variables and constitutive discretization are not a drop-in oracle for the present nodal energy discretization. The analytical Kirchhoff mode is therefore used here only in the common slender, small-amplitude bending regime.

## Reproduction

```bash
python -m experiments.strand_dynamics.run_kirchhoff_dynamic_reference \
  --nodes 5 9 17 --dts 0.02 0.01 --final-time 0.5 \
  --output build/kirchhoff-dynamic-reference.json
```

The command writes full time histories and refinement comparisons as JSON. Workflow artifacts are the numerical record; rounded values in prose must be derived from those artifacts.

## Acceptance boundary

This layer validates the fixed-node constraint, the objectivity of the newer configuration-dependent spatial-momentum step over the three rest geometries, and its transient response in a linear slender-beam overlap regime. It does not validate large-amplitude nonlinear DER trajectories, contact, material plasticity, all constitutive branches, or production C++ implementation. Issue #55 should only be closed after the matching CI artifacts have been inspected and the measured approximation envelope is explicitly scoped to the tested geometries, resolutions, time steps, and transient horizon.


## Long-horizon approximation envelope

In addition to the fine-step 10 ms ablation already recorded in Issue #55, the CI executes a 0.5 s sweep of the same four residual/linearization/damping choices. It covers straight, curved, and twisted rods, 3/4/5 nodes, and 5/2.5 ms time steps. Each geometry, node-count, and timestep combination starts from the same deterministic non-rigid velocity field. The configuration-dependent inertia + exact-Hessian residual is the reference; frozen inertia changes the discrete residual, Gauss--Newton changes the Jacobian only, and Rayleigh damping changes the modeled dissipative equations.

This longer run is a separate timestep regime from the 0.5/0.25 ms, 10 ms sweep. Its measured error envelope is reported independently and must not be pooled with the fine-step data. The artifact stores the per-step residual and state history, energy/momentum changes, final state differences, failure counts, and the exact parameter set.

Reproduction:

```bash
python -m experiments.strand_dynamics.run_cosserat_momentum_ablation \
  --nodes 3 4 5 --geometries straight curved twisted \
  --dts 0.005 0.0025 --final-time 0.5 \
  --output build/cosserat-momentum-ablation-long.json
```
