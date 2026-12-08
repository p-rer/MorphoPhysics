# Independent Kirchhoff cantilever frequency benchmark

## Purpose

This benchmark compares the linearized nodal shearable Cosserat rod with the independent Euler--Bernoulli/Kirchhoff cantilever frequency in the slender, small-amplitude bending regime. It is a continuum-limit spectral reference, not a claim that the current nodal model is identical to the Discrete Elastic Rods (DER) algorithm.

Bergou et al. formulate Kirchhoff rods using an adapted centerline/material frame, discrete parallel transport and curvature-binormal bending. Their DER dynamics evolve the centerline while treating the material frame quasistatically. In contrast, this project retains nodal cross-section rotations and their sectional rotary inertia. The comparison is therefore restricted to bending-dominated modes for which shear deformation and rotary inertia are small, and uses the Euler--Bernoulli limit as an independent analytical reference. Giusteri et al. provide a geometrically exact Cosserat dynamic formulation on a staggered grid with momenta at nodes and strains/stresses at segment midpoints; that grid placement differs from the present nodal energy discretization. These distinctions prohibit treating either paper as a drop-in numerical oracle for the current equations.

## Continuum reference

For a uniform, isotropic, slender beam of length \(L\), area \(A\), second area moment \(I\), density \(\rho\), and Young's modulus \(E\), the linear Euler--Bernoulli equation is
\[
\rho A\,\ddot w + EI\,w''''=0.
\]
For a cantilever with clamped-free boundary conditions, the dimensionless wavenumber \(\beta_1\) is the first positive root of
\[
\cosh\beta\cos\beta=-1,
\qquad \beta_1=1.875104068711961.
\]
The first angular natural frequency is
\[
\omega_{\rm EB}
=\beta_1^2\sqrt{\frac{EI}{\rho A L^4}}.
\]
This reference assumes small transverse motion, an inextensible centerline, negligible shear deformation, and negligible cross-sectional rotary inertia. It is independent of the code's discrete energy Hessian and mass assembly.

## Discrete Cosserat system

The numerical model uses a straight rest centerline along the material third axis, identity rest directors, and nodal configurations \((x_i,R_i)\). The isotropic section matrices are
\[
K_s=\operatorname{diag}(\kappa_s GA,\kappa_s GA,EA),
\qquad
K_b=\operatorname{diag}(EI,EI,GJ_p),
\]
where \(G=E/(2(1+\nu))\), \(J_p=I_1+I_2\), and the circular section has \(I_1=I_2=\pi r^4/4\), \(A=\pi r^2\). The shear correction is an explicit dimensionless input and is set to one in the baseline study; the limit is controlled by high shear stiffness, not by silently changing the material constants.

The mass matrix is diagonal under the straight, unrotated reference configuration. Translational mass and sectional rotary inertia are lumped with nodal dual lengths:
\[
m_i=\rho A\,\ell_i^*,
\qquad
J_i=\rho\operatorname{diag}(I_1,I_2,J_p)\,\ell_i^*.
\]
The exact discrete energy Hessian at zero strain equals the Gauss--Newton matrix, so the small-amplitude eigenproblem is
\[
K_h u=\omega_h^2 M_hu.
\]
The first node's six displacement/director degrees of freedom are eliminated to impose the clamped boundary exactly. The numerical eigenfrequencies are computed from the symmetric mass-scaled matrix \(M_h^{-1/2}K_hM_h^{-1/2}\) using a dense symmetric eigensolver.

## Refinement and interpretation

The reproducible default experiment uses 5, 9, 17, and 33 nodes with fixed physical beam length, radius, density, Young's modulus, Poisson ratio, and shear correction. Only the spatial discretization changes. The reported metric is
\[
e_\omega(N)=\frac{\omega_h(N)-\omega_{\rm EB}}{\omega_{\rm EB}}.
\]
This is an independent continuum-limit spectral comparison. Monotone reduction of \(|e_\omega|\) with mesh refinement is evidence of consistency for this regime; it is not, by itself, a proof of a convergence order. The code also records the minimum eigenvalue of the mass-scaled stiffness to detect a loss of positive definiteness after applying the clamp.

The physical model includes finite shear stiffness and sectional rotary inertia, whereas Euler--Bernoulli theory omits both. A residual fine-grid difference is therefore not automatically a discretization error: it can be a genuine model difference. The radius-to-length ratio and the shear stiffness are held fixed across refinements so this model discrepancy is not confused with a changing material parameter.

This benchmark validates only the first small-amplitude bending frequency of a straight isotropic clamped-free rod. It does not validate nonlinear curved/twisted dynamics, contact, large-amplitude trajectories, the material-frame twist law, or a time integrator. Those remain separate Issue #55 acceptance gates.

## Reproduction

Run:

    python -m experiments.strand_dynamics.run_kirchhoff_beam_reference --nodes 5 9 17 33 --length 1.0 --radius 0.02 --density 1000 --young-modulus 1000000 --poisson-ratio 0.3 --output build/kirchhoff-cantilever.json

The Python CI runs this command in both supported Python environments and uploads the resulting JSON artifact. The source parameters, all numerical frequencies, and relative errors are stored in the JSON; no hand-copied result table is required.


## Measured result (CI artifact)

The Python 3.10 artifact from workflow run \`48052509635\` reports the following values for the fixed parameters \(L=1\,\mathrm{m}\), \(r=0.02\,\mathrm{m}\), \(\rho=1000\,\mathrm{kg/m^3}\), \(E=1\,\mathrm{MPa}\), and \(\nu=0.3\). Frequencies are angular frequencies in rad/s.

| Nodes | Elements | Cosserat \(\omega_h\) (rad/s) | Euler--Bernoulli \(\omega_{\rm EB}\) (rad/s) | Relative difference |
|---:|---:|---:|---:|---:|
| 5 | 4 | 1.43024246 | 1.11186165 | 28.6349% |
| 9 | 8 | 1.26012175 | 1.11186165 | 13.3344% |
| 17 | 16 | 1.18286263 | 1.11186165 | 6.3858% |
| 33 | 32 | 1.14624209 | 1.11186165 | 3.0922% |

The relative discrepancy decreases monotonically across the four spatial resolutions. Its reduction is consistent with the expected bending-spectrum limit, but the remaining 3.09% at 33 nodes is not negligible. This single refinement sequence does not identify a convergence order, and it does not separate all discretization error from the finite-shear and rotary-inertia model differences. The minimum eigenvalue of the mass-scaled clamped stiffness is positive at all four resolutions (2.0456, 1.5879, 1.3992, 1.3139 respectively), so the reported first frequency is not a negative/unstable mode caused by an unclamped rigid-body degree of freedom.

The numerical values above are from the recorded CI artifact, not hand-estimated values. Python 3.10 and 3.12 execute the same deterministic benchmark in CI; the 3.12 artifact is expected to match within floating-point precision.
