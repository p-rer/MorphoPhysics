# Spatial-momentum objectivity and Kirchhoff transient validation

## Purpose and scope

This study extends the small-system spatial-momentum reference from algebraic checks to a clamped dynamic response. It contains three complementary layers: fixed-node Dirichlet treatment, objectivity of the configuration-dependent spatial-momentum time step under a superposed rigid transformation, and a small-amplitude cantilever transient compared with an analytical Euler–Bernoulli/Kirchhoff first mode. The transient comparison is an independent continuum-limit reference, not a nonlinear DER code-to-code comparison.

The discrete rod remains shearable and retains sectional rotary inertia. The analytical Kirchhoff limit assumes negligible shear deformation and negligible cross-sectional rotary inertia. Differences at finite resolution therefore include model discrepancy as well as spatial and temporal discretization error.

## Fixed-node constraint in the spatial-momentum solve

Let F be the set of fully fixed node indices and Fᶜ its complement. Fixed nodes require zero initial linear and angular velocity and zero configuration increment:

    Δᵢ = (δxᵢ, φᵢ) = 0,  i ∈ F.

The free-node residual is the original spatial-momentum balance. The fixed-node residual is replaced by the algebraic constraint residual rᵢ = Δᵢ. In the Newton Jacobian, the corresponding six rows and six columns are eliminated and replaced by an identity pivot I₆. This is an exact Dirichlet constraint on nodal configuration and avoids penalty stiffness. The constraint reaction is not reconstructed in this research step and must not be inferred from the fixed-node residual, which is the prescribed kinematic constraint.

The implementation rejects duplicate/out-of-range indices, the all-fixed case, and fixed nodes with nonzero input velocities. Failed assembly or nonlinear solves preserve the caller's original state.

## Objectivity transformation

For any constant proper rotation Q ∈ SO(3) and translation c ∈ ℝ³, transform the reference geometry, state, and world-frame loads as follows:

    xᵢ′ = Q xᵢ + c       Rᵢ′ = Q Rᵢ
    vᵢ′ = Q vᵢ          ωᵢ′ = Q ωᵢ
    fᵢ′ = Q fᵢ          τᵢ′ = Q τᵢ

The material constitutive matrices and body-frame sectional inertia are unchanged. Since the spatial inertia satisfies

    Rᵢ′ Jᵢᵇ Rᵢ′ᵀ = Q (Rᵢ Jᵢᵇ Rᵢᵀ) Qᵀ,

it transforms covariantly. The discrete strain energy is invariant and each world-frame vector block of the momentum residual rotates by Q. Consequently, after solving with identical tolerances, the transformed endpoint must satisfy xᵢ′ⁿ⁺¹ = Q xᵢⁿ⁺¹ + c, Rᵢ′ⁿ⁺¹ = Q Rᵢⁿ⁺¹, vᵢ′ⁿ⁺¹ = Q vᵢⁿ⁺¹, and ωᵢ′ⁿ⁺¹ = Q ωᵢⁿ⁺¹, up to floating-point and nonlinear stopping tolerances.

The step-level test covers straight, curved, and twisted rest configurations, a non-rigid initial perturbation, a clamped root, and nonzero mass/stiffness-proportional damping. It is applied to the configuration-dependent inertia + exact-Hessian spatial-momentum step rather than relying only on the earlier frozen-inertia implicit-Euler path. The test uses no applied external loads; separate existing residual/objectivity tests exercise transformed force and torque inputs.

## Independent Euler–Bernoulli/Kirchhoff cantilever transient

For a uniform beam with length L, area A, second moment I, density ρ, and Young's modulus E, the linear bending equation is

    ρ A ẅ + E I w⁽⁴⁾ = 0.

The first clamped-free wavenumber is the positive root β₁ of

    cosh(β₁) cos(β₁) = −1,     β₁ = 1.875104068711961.

The first angular frequency is

    ω₁ = β₁² sqrt(E I / (ρ A L⁴)).

With

    σ₁ = (cosh β₁ + cos β₁) / (sinh β₁ + sin β₁),

the normalized first mode is

    φ(s) = [cosh(β₁s) − cos(β₁s) − σ₁(sinh(β₁s) − sin(β₁s))]
           / [cosh β₁ − cos β₁ − σ₁(sinh β₁ − sin β₁)],  s ∈ [0,1].

The continuum initial mode is w(s,0) = a₀ φ(s), with zero initial velocity and no external load. The discrete strain implementation evaluates each segment's shear/stretch strain in its left endpoint director. Sampling the continuum tangent at the nodes therefore creates a nonzero transverse shear strain on a curved segment, even when the continuum Kirchhoff mode is shear-free. The discrete initializer accounts for this quadrature: the first segment remains aligned with the clamped root director, the first free-node transverse displacement is set to the root value, and each subsequent nodal director is aligned with its outgoing segment chord (the final director is extrapolated from the last chord). This makes the initial transverse shear components zero under the current left-endpoint quadrature. The resulting discrete centerline is not an exact sample of the continuum mode; its initial modal projection and tip displacement are measured independently, and each is used as the amplitude for its corresponding analytical modal/tip history. The initial shape-projection RMS discrepancy is reported rather than hidden.

The numerical model uses unchanged physical material parameters across all resolutions. The baseline run uses L = 1 m, r = 0.02 m, ρ = 1000 kg/m³, E = 1 MPa, ν = 0.3, shear correction 1, and a₀ = 1 mm as the requested continuum mode amplitude. It compares 5, 9, and 17 nodes at Δt = 0.02 s and 0.01 s over 0.5 s. Every case records the actual initial modal amplitude and tip displacement, initial shear/stretch and bend/twist energies separately, initial shape-projection discrepancy, modal-amplitude and tip-displacement histories, true nonlinear residuals, Newton iterations, energy change, and failure count.

The spatial reference is the finest computed resolution for the same time step; the temporal reference is the smaller time step for the same node count. These are refinement-consistency metrics, not exact-error estimators. The analytical continuum mode supplies a separate reference-error metric for each resolution and time step. Because backward Euler is dissipative, the difference from the undamped analytical cosine includes numerical time-integration dissipation. It is not interpreted as a constitutive damping coefficient or as a conservation defect of the continuous model.

## Long-horizon approximation envelope

In addition to the fine-step 10 ms ablation, the CI executes a 0.5 s sweep of the same four residual/linearization/damping choices. It covers straight, curved, and twisted rods, 3/4/5 nodes, and 5/2.5 ms time steps. Each geometry, node-count, and timestep combination starts from the same deterministic non-rigid velocity field. The configuration-dependent inertia + exact-Hessian residual is the reference; frozen inertia changes the discrete residual, Gauss–Newton changes the Jacobian only, and Rayleigh damping changes the modeled dissipative equations.

This longer run is a separate timestep regime from the 0.5/0.25 ms, 10 ms sweep. Its measured error envelope is reported independently and must not be pooled with the fine-step data. Its artifact stores per-case residual and state history, energy/momentum changes, final-state differences, failure counts, and the exact parameter set.

Reproduction of the analytic transient:

```bash
python -m experiments.strand_dynamics.run_kirchhoff_dynamic_reference \
  --nodes 5 9 17 --dts 0.02 0.01 --final-time 0.5 \
  --output build/kirchhoff-dynamic-reference.json
```

Reproduction of the 0.5 s ablation extension:

```bash
python -m experiments.strand_dynamics.run_cosserat_momentum_ablation \
  --nodes 3 4 5 --geometries straight curved twisted \
  --dts 0.005 0.0025 --final-time 0.5 \
  --output build/cosserat-momentum-ablation-long.json
```

The commands write full time histories and refinement/ablation comparisons as JSON. Workflow artifacts are the numerical record; rounded values in prose must be derived from those artifacts.

## Relation to published rod models

Bergou et al.'s Discrete Elastic Rods (DER) method evolves the centerline while determining the material frame quasistatically, which differs from the present fully dynamic nodal cross-section rotations and sectional inertia. Giusteri et al. formulate geometrically exact Cosserat dynamics using momenta/velocities at nodes and stresses/strains at segment midpoints on a staggered grid, with semi-implicit time integration. That formulation is a strong future nonlinear reference, but its staggered variables and constitutive discretization are not a drop-in oracle for the present nodal energy discretization. The analytical Kirchhoff mode is therefore used here only in the common slender, small-amplitude bending regime.

## Acceptance boundary

This layer validates the fixed-node constraint, the objectivity of the newer configuration-dependent spatial-momentum step over the three rest geometries, and its transient response in a linear slender-beam overlap regime. It does not validate large-amplitude nonlinear DER trajectories, contact, material plasticity, all constitutive branches, or production C++ implementation. Issue #55 should only be closed after the matching CI artifacts have been inspected and the measured approximation envelope is explicitly scoped to the tested geometries, resolutions, time steps, and transient horizon.
