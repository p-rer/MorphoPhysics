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


## Measured CI results (workflow 48162415336)

The corrected-head workflow passed on Python 3.10 and 3.12. The two Kirchhoff JSON artifacts agree to floating-point roundoff. All six transient cases completed the full 0.5 s interval with zero nonlinear solve failures. Across the six cases, the initial shear/stretch energy is 2.83e-10–3.75e-10 J, compared with 2.75e-7–4.68e-7 J of bend/twist energy; the shear/stretch contribution is 0.080–0.103% of bend/twist energy. This confirms that the former mesh-dependent initial transverse-shear energy has been removed for the tested meshes.

The discrete initial centerline is still not identical to the sampled continuum mode. Its projection RMS discrepancy decreases from 4.34e-5 m (5 nodes), to 8.63e-6 m (9 nodes), to 1.62e-6 m (17 nodes). Against the analytical continuum histories, modal RMS errors range from 1.13e-5 to 5.90e-5 m and tip RMS errors range from 9.99e-6 to 4.70e-5 m. The 5-node case therefore retains a several-percent modal discrepancy relative to the requested 1 mm amplitude; the finest mesh is materially closer but is not an exact continuum solution.

The temporal refinement comparison (0.02 s against 0.01 s) gives modal RMS differences of 1.77e-6–1.98e-6 m. The spatial comparison against 17 nodes gives modal RMS differences of 1.29e-5–5.26e-5 m for 5/9 nodes. These are reference-difference measurements, not asymptotic convergence-order estimates. Relative total mechanical-energy changes over 0.5 s range from -12.9% to -25.4%, despite the very small initial shear contribution. This loss must not be attributed to the removed shear artifact; it reflects the combined effect of backward-Euler numerical dissipation and excitation of discrete modes not represented by the single continuum first-mode reference. The present benchmark does not isolate those contributions. It is consequently a scoped response comparison and not a high-accuracy energy-conservation or modal-purity validation.

The long-horizon ablation artifact contains 72 cases (18 per ablation) across straight, curved, and twisted free rods, with 3/4/5 nodes and 5/2.5 ms steps. All cases completed without solver failures. For the configuration-dependent inertia + exact-Hessian baseline, relative linear-momentum drift is at most 1.65e-14, relative angular-momentum drift ranges from 1.70e-4 to 4.53e-4, and mechanical-energy change ranges from -1.85% to -2.97%. The nonzero angular-momentum drift is retained as a measured limitation rather than described as exact conservation.

Against that baseline, frozen inertia has maximum position RMS difference 1.95e-6 relative to rod length, orientation RMS difference 1.74e-5 rad, and angular-velocity RMS difference 1.33e-4 over this tested envelope. Gauss–Newton changes the Jacobian but not the residual; its maximum orientation RMS difference is 1.04e-6 rad and maximum angular-velocity RMS difference is 4.45e-6. Rayleigh damping is a different dissipative model, with maximum position RMS difference 1.09e-2 relative to rod length, orientation RMS difference 3.03e-2 rad, and velocity RMS difference approximately 2.22e-1. These numbers are restricted to the stated small systems, initial velocity excitation, time steps, and 0.5 s horizon.

The workflow establishes reproducible execution and the regression conditions exercised by the tests. It does not establish convergence order, nonlinear DER equivalence, contact behavior, or a general error bound for arbitrary rod geometries and material parameters.

## Discrete linearized cantilever modes

The continuum first-mode initializer leaves a discrete/continuum shape mismatch, while the backward-Euler transient mixes time-integration dissipation with that mismatch. The next reference is therefore the generalized eigenproblem of the actual discrete rod, linearized at its straight stress-free rest state. Let q collect world-frame nodal translations and left-trivialized infinitesimal rotations, with the clamped-root six degrees of freedom eliminated. The tangent stiffness is the exact energy Hessian K = ∇²E(q₀), and the block-diagonal mass matrix M contains the same nodal translational masses and spatial sectional inertias used by the dynamic integrator. The small-oscillation modes satisfy

    K_ff φ = ω² M_ff φ.

The implementation whitens this symmetric generalized problem with a Cholesky factor M_ff = L Lᵀ, solves (L⁻¹ K_ff L⁻ᵀ) z = ω² z, and maps back with φ = L⁻ᵀ z. This avoids explicitly inverting M and preserves the symmetric eigenproblem. The circular section has a two-dimensional first-bending eigenspace; the reference selects the member with maximal projection onto world-x tip translation, then normalizes its tip-x component to one. It reports the generalized eigen residual and the multiplicity cluster rather than treating the eigensolver output as self-validating.

The current implementation is a linearized discrete reference only. It does not yet replace the nonlinear transient initializer or quantify the backward-Euler dissipation envelope. The next step, conditional on the eigenpair tests passing, is to initialize the nonlinear rod with a small amplitude times this mode (translations and infinitesimal world-frame rotations), project the evolving state back onto the mass-normalized mode, and compare its amplitude with the discrete-frequency cosine. The continuum Euler–Bernoulli frequency remains a separate spatial/model-limit comparison. This separation permits three distinct measurements: discrete-mode initialization error, temporal dissipation relative to the discrete linear mode, and discrete-to-continuum frequency/shape discrepancy.

## Discrete-mode nonlinear transient protocol

The discrete eigenmode is now used to initialize a second clamped transient. The initial nodal translations and world-frame rotation increments are set to the selected first-bending eigenvector multiplied by a small tip-normalized amplitude. At each accepted nonlinear step, the configuration is mapped back to generalized coordinates using additive translations and the principal world-frame rotation logarithm. The modal coordinate is computed by the mass-inner-product projection

    a(t) = (φᵀ M q(t)) / (φᵀ M φ),

and compared against a(t) = a(0) cos(ω_d t), where ω_d is the discrete generalized eigenfrequency. The Euler–Bernoulli frequency is retained as a separate continuum-limit diagnostic. This prevents the continuum frequency from being used as the temporal reference for a finite discrete model.

The CI benchmark runs 5, 9, and 17 nodes at 20 ms and 10 ms over 0.5 s and stores the complete histories, eigenpair residuals, discrete/continuum frequency differences, modal response errors, nonlinear residuals, and mechanical-energy changes. Its interpretation is deliberately separated: deviation from the discrete cosine measures nonlinear effects and backward-Euler temporal dissipation relative to the discrete linear mode; the discrete-to-continuum frequency difference measures spatial and model-limit discrepancy. A successful run establishes execution and the reported numerical envelope only, not exact energy conservation or a general error bound.

Reproduction:

    python -m experiments.strand_dynamics.run_cosserat_discrete_mode_transient \
      --nodes 5 9 17 --dts 0.02 0.01 --final-time 0.5 \
      --output build/cosserat-discrete-mode-transient.json


## Measured discrete-mode transient results (workflow 48173398328)

The full workflow passed on Python 3.10 and 3.12, including the complete unit-test step, all six discrete-mode transient cases, output-file checks, and artifact uploads. Both runtime artifacts contain six cases (5/9/17 nodes × 20/10 ms), each completing 0.5 s with zero failures. The two Python-version artifacts agree to floating-point roundoff in the reported frequencies, modal errors, energy changes, and temporal-refinement metrics.

The generalized eigenpair residuals range from 1.40e-10 to 4.79e-10, with a two-dimensional first-bending cluster as expected for the circular isotropic section. The maximum relative nonlinear residual over all cases is 1.52e-7; Newton iteration counts do not exceed two. Relative mechanical-energy changes are -2.18%, -1.72%, and -1.53% at 20 ms for 5/9/17 nodes, and -1.17%, -0.938%, and -0.842% at 10 ms. Thus the discrete-mode initialization removes most of the much larger energy loss observed with the continuum-mode initializer, but backward-Euler dissipation remains measurable and the result is not energy-conserving.

The modal RMS error against the discrete-frequency cosine is 4.98, 4.03, and 3.61 µm at 20 ms for 5/9/17 nodes, and 2.51, 2.02, and 1.81 µm at 10 ms. The corresponding maximum absolute errors are 7.55, 6.31, and 5.73 µm at 20 ms, and 3.82, 3.18, and 2.88 µm at 10 ms. Halving the time step reduces the modal RMS error by approximately a factor of two for each resolution. The direct 20 ms versus 10 ms trajectory RMS differences are 2.47, 2.00, and 1.80 µm for 5/9/17 nodes. These are finite-horizon reference differences, not a formal temporal convergence-order proof.

The discrete angular frequencies are 1.43024, 1.26012, and 1.18286 rad/s for 5/9/17 nodes. Relative to the Euler–Bernoulli/Kirchhoff continuum value of 1.11186 rad/s, the differences are 28.6%, 13.3%, and 6.39%, respectively. The decreasing gap is consistent with spatial refinement toward the slender-beam limit, but three resolutions and this model do not establish an asymptotic convergence rate. The continuum frequency gap must remain distinct from the temporal modal error above.

The measured response supports the discrete eigenmode construction and provides a cleaner estimate of temporal dissipation than the continuum-mode initialization. Remaining limitations include the linearized reference being defined at the straight stress-free rest state, the local SO(3) logarithm used for modal projection, the small 1 mm amplitude, the 0.5 s horizon, and the absence of external loads, damping, contact, or large-amplitude motion. Angular-momentum drift in the separate long-horizon free-rod ablation remains unresolved; this experiment does not address that conservation question.


## Angular-momentum drift: backward-Euler balance decomposition

The long-horizon baseline's angular-momentum drift was previously only a final-state diagnostic. The 5 ms versus 2.5 ms comparison gives a useful scaling observation: for all nine matched geometry/node-count pairs, halving the step reduces relative angular-momentum drift to 0.502–0.519 of its coarse-step value, while linear-momentum drift remains at or below 1.67e-14 in the fine-step cases. This first-order global scaling is consistent with a time-discretization defect rather than a fixed spatial rotational-invariance defect, but the scaling observation alone is not a causal proof.

For the undamped, unforced configuration-dependent/exact-Hessian baseline, let pᵢⁿ = mᵢvᵢⁿ, hᵢⁿ = Iᵢⁿωᵢⁿ, and fᵢⁿ⁺¹ and τᵢⁿ⁺¹ be the internal nodal force and spatial torque at the accepted endpoint. The converged backward-Euler translational and rotational momentum equations imply

    pᵢⁿ⁺¹ − pᵢⁿ = Δt fᵢⁿ⁺¹
    hᵢⁿ⁺¹ − hᵢⁿ = Δt τᵢⁿ⁺¹
    xᵢⁿ⁺¹ − xᵢⁿ = Δt vᵢⁿ⁺¹.

Rotational invariance of the discrete elastic energy gives the endpoint torque identity

    Σᵢ (xᵢⁿ⁺¹ × fᵢⁿ⁺¹ + τᵢⁿ⁺¹) = 0.

For angular momentum about a fixed origin, these relations yield

    Lⁿ⁺¹ − Lⁿ = Σᵢ (xᵢⁿ⁺¹ − xᵢⁿ) × pᵢⁿ.

Thus the remaining finite-step defect is predicted by the cross product of the backward-Euler position increment with the old nodal linear momentum. It vanishes for a single rigid translation/rotation update in special aligned cases, but is generally nonzero under non-rigid motion. Since each increment is O(Δt), the accumulated global defect is expected to be first order in Δt over a fixed time horizon, consistent with the measured 0.502–0.519 ratios.

The ablation runner now records this predicted increment and the per-step discrepancy between the measured total-angular-momentum change and the predicted orbital-update defect for the undamped baseline. A focused regression test checks that the accumulated measured change agrees with the predicted sum. This is a discrete balance identity for the stated equations, not a claim that backward Euler conserves angular momentum. The new diagnostic does not apply unchanged to the Rayleigh-damped ablation, external loads, or constrained rods, where additional torque/work terms must be included. The full-head CI artifact is required before treating the regression as verified.


## Gyroscopic term and configuration-dependent spatial inertia

For a node whose body-frame sectional inertia is constant, let the spatial inertia and spatial angular velocity be

    I(R) = R J_body Rᵀ,       ω = (Ṙ Rᵀ)∨.

Under the spatial (left-trivialized) kinematics Ṙ = [ω]× R, the inertia derivative is

    Ī = [ω]× I − I [ω]×.

Consequently,

    d(Iω)/dt = I ω̇ + Īω
             = I ω̇ + ω × (Iω).

The second term is the Euler gyroscopic term. It is not an additional external torque; it appears when the spatial angular momentum h = I(R)ω is differentiated while the body-frame inertia remains fixed. For isotropic sectional inertia, I commutes with every rotation and the term vanishes. For anisotropic sections or a general non-principal-axis angular velocity, it is generally nonzero.

The current configuration-dependent backward-Euler residual uses the endpoint momentum difference

    I(Rⁿ⁺¹) ωⁿ⁺¹ − I(Rⁿ) ωⁿ = Δt τⁿ⁺¹,

with Rⁿ⁺¹ = Exp(φ^)Rⁿ and ωⁿ⁺¹ = φ/Δt for this one-step exponential update. Therefore the gyroscopic contribution is represented implicitly by the change in spatial inertia; adding a separate ω × (Iω) term to this momentum-difference residual would double-count it. This statement applies to the configuration-dependent-inertia branch. The frozen-inertia ablation sets I(Rⁿ⁺¹) = I(Rⁿ), thereby removing this inertia-transport contribution and changing the discrete equations.

For a world-frame tangent perturbation η, the exact inertia derivative used in the Newton Jacobian is

    D I(R)[η] = [η]× I − I [η]×.

The Jacobian maps an increment-chart direction δφ to η = J_l(φ)δφ before applying this derivative. The existing rotational-inertia oracle tests check the directional derivative against a centered finite difference of Exp(±εη) I Exp(±εη)ᵀ, verify the gyroscopic torque and its angular-velocity Jacobian, and check the spatial angular-momentum-rate identity. The full spatial-momentum residual Jacobian is separately checked against centered differences with configuration-dependent anisotropic inertia. The momentum Jacobian now reuses the same spatial-inertia directional-derivative implementation as the rotational oracle, avoiding two independent copies of the same tensor identity.

These tests validate the inertia-transport/gyroscopic identity, its sign convention, and its integration into the residual Jacobian to the tested finite-difference tolerances. They do not, by themselves, establish the accuracy of the full nonlinear time integrator, the elastic torque discretization, or a general conservation property. The discrete angular-momentum balance experiment above remains a separate test of the complete accepted-step equations.


## Independent planar DER transient reference

The earlier analytical Euler–Bernoulli/Kirchhoff comparison is a continuum-limit check, not an independent discrete-rod code comparison. To close that validation gap, `experiments/strand_dynamics/der_dynamic_reference.py` adds a separate centerline-only planar discrete elastic rod (DER) reference. It does not call the Cosserat strain, energy, Hessian, mass assembly, or nonlinear residual routines when constructing or advancing the DER reference.

For a straight, uniform rod with segment length h, small transverse displacement qᵢ, bending rigidity EI, and lumped translational masses mᵢ, the planar small-slope discrete curvature-binormal is the centered second difference divided by h². With the first two centerline vertices fixed to impose the clamped position and tangent, the DER bending energy is

    E_b(q) = (EI / (2 h³)) ||D₂ q||²,
    K_DER = (EI / h³) D₂ᵀ D₂.

The free-node mass matrix is diagonal with the consistent lumped line mass ρAh (half weight at the free tip). The first bending frequency and mode are computed from the independent symmetric generalized eigenproblem

    K_DER φ = ω_DER² M_DER φ.

The DER transient is advanced with its own linear backward-Euler update, obtained from M(q̇ⁿ⁺¹−q̇ⁿ)+Δt Kqⁿ⁺¹=0 and qⁿ⁺¹−qⁿ=Δt q̇ⁿ⁺¹:

    (M + Δt² K) qⁿ⁺¹ = M(qⁿ + Δt q̇ⁿ),
    q̇ⁿ⁺¹ = (qⁿ⁺¹−qⁿ)/Δt.

The Cosserat model uses the same E, radius, density, length, initial DER first-mode centerline displacement, root position/orientation clamp, zero initial velocity, and zero external loads/damping. Its directors are initialized from the local segment chords. The DER imposes the clamped centerline position and tangent directly; the Cosserat model represents the same root clamp through the root director and finite shear stiffness. Therefore the finite-shear response and sectional rotary inertia are intentionally retained as model differences, rather than suppressed by parameter fitting. The reference is restricted to small-amplitude planar bending of a straight cantilever; it does not validate twist, large rotations, self-contact, or general curved/twisted DER dynamics.

The CI experiment runs 5, 9, and 17 nodes at 20 ms and 10 ms over 0.5 s. It records both models' modal projections and tip histories, their RMS and maximum differences, Newton residuals, and solver failures. The Cosserat Newton settings are 30 iterations, relative tolerance 2e−9, and absolute tolerance 1e−13; these are included in each case and the study metadata. The initialization is deterministic and has no stochastic input, so a random seed is not applicable and is recorded as null. The DER eigenfrequency is independently checked to approach the Euler–Bernoulli cantilever frequency under spatial refinement. These reference differences quantify agreement in the stated overlap regime; they are not a formal convergence-order claim and do not imply the two discrete models are identical.


### Conservative and damped momentum/energy accounting

The long-horizon 72-case artifact separates the conservative baseline from the Rayleigh-damped ablation. Across the 18 configuration-dependent-inertia/exact-Hessian cases, the mechanical-energy change is −1.8547% to −2.9715%, relative linear-momentum drift is at most 1.6689e−14, and relative angular-momentum drift is 1.7004e−4 to 4.5286e−4. The nonzero energy decrease is consistent with backward-Euler numerical dissipation; the angular-momentum defect is accounted for separately by the discrete orbital-update balance above.

The 18 Rayleigh cases use mass-proportional damping 0.5 and stiffness-proportional damping 2e−4 with the frozen initial Gauss–Newton stiffness operator. Their mechanical-energy change is −40.4457% to −41.0549%; relative linear-momentum drift is 0.221078 and relative angular-momentum drift is 0.221159–0.221234. The mass-proportional term acts on absolute nodal velocity and therefore behaves as drag relative to the world frame, not as a purely internal momentum-conserving rod dissipation. Consequently, momentum drift in this Rayleigh ablation is expected from the chosen dissipative model and must not be interpreted as a violation of the conservative baseline's rotational invariance. This ablation is a model-change sensitivity measurement, not evidence that the chosen Rayleigh operator is an appropriate intrinsic material damping law.

Across the tested envelope, frozen inertia changes the accepted residual and produces maximum position RMS difference 1.9453e−6 relative to rod length, orientation RMS difference 1.7428e−5 rad, and angular-velocity RMS difference 1.3256e−4. Gauss–Newton leaves the residual unchanged and changes only the Jacobian; its maximum position RMS difference is 4.3053e−10 relative to rod length, orientation RMS difference 1.0431e−6 rad, and angular-velocity RMS difference 4.4520e−6. These measured bounds apply only to the stated free-rod initial conditions, geometries, node counts, time steps, and 0.5 s horizon.


## Measured independent DER transient results (workflow 48186091941)

The latest-head workflow passed on Python 3.10 and 3.12, including the DER unit tests, all six paired DER/Cosserat transients, output checks, and artifact uploads. Each case completed the full 0.5 s horizon (25 steps at 20 ms or 50 steps at 10 ms) with zero solver failures. The study metadata records 5/9/17 nodes, both time steps, 1 mm initial amplitude, 30 Newton iterations, relative tolerance 2e−9, absolute tolerance 1e−13, and deterministic generalized-eigenmode initialization with `random_seed: null`.

The independent DER first-bending frequencies are 1.4320875, 1.2614404, and 1.1839699 rad/s for 5/9/17 nodes. Relative to the Euler–Bernoulli/Kirchhoff continuum frequency 1.11186165 rad/s, the differences are approximately 28.80%, 13.45%, and 6.49%. The corresponding previously computed Cosserat discrete frequencies are 1.43024, 1.26012, and 1.18286 rad/s; the DER/Cosserat frequency differences are approximately 0.129%, 0.105%, and 0.094%. The decreasing gaps with spatial refinement are consistent with both discrete models approaching the same slender-beam limit, but do not establish an asymptotic convergence order.

Across all six paired transients, modal RMS differences are 0.145–0.295 µm, modal maximum absolute differences are 0.313–0.618 µm, tip RMS differences are 0.219–0.293 µm, and tip maximum differences are 0.364–0.482 µm. These small differences quantify close agreement for the specified planar, small-amplitude, straight-cantilever overlap regime. They do not imply equivalence of the full nonlinear 3D models: the DER reference has centerline-only translational inertia and no twist or sectional rotary inertia, whereas the Cosserat rod retains finite shear compliance and sectional inertia.

The Cosserat Newton solve required at most two iterations. Maximum absolute residuals are approximately 4.8e−16 to 8.3e−14 across the six cases. Maximum relative residuals are approximately 2.2e−9 to 5.6e−7; in the 10 ms cases, the absolute stopping tolerance is dominant, so the relative residual alone must not be read as failure to meet the configured mixed stopping criterion. Python 3.10 and 3.12 artifacts agree to roundoff scale: the largest cross-version difference among the reported modal/tip RMS and maximum errors is below 8.5e−17 m.

This DER comparison closes the independent discrete-reference requirement only within its stated planar small-slope regime. It does not cover twist, large rotations, curved rest configurations, contact, or nonlinear DER dynamics. The separate curved/twisted momentum and objectivity diagnostics and the conservative/damped ablation results retain their own scopes and limitations. No result here establishes exact angular-momentum conservation, a general error bound, or production C++ validity.
