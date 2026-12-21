# XPBD strand compliance calibration

## Reference method and scope

The solver in \`experiments/strand_dynamics/strand.py\` is an XPBD point-mass
strand with distance constraints for stretch and vector second-difference
constraints for bending. Its compliant-constraint update follows the XPBD
formulation of Macklin, Müller, and Chentanez (2016), recorded as
\`macklin2016xpbd\` in \`research/rod_cosserat/references.bib\`.

This is a separate real-time reference model. It is not the dynamic Cosserat
rod model: particles have translational point masses only, and the bend
constraint is a discrete centerline second difference. It has no nodal
material frames, sectional rotary inertia, shear/twist constitutive coupling,
or contact. XPBD results therefore serve as a comparison for resolution-aware
compliance and iteration/substep sensitivity, not as validation of the
Cosserat constitutive model.

## Resolution scaling derived for the implemented constraints

Let the uniform particle spacing be \(h=L/(N-1)\), with fixed physical
length \(L\).

For the distance constraint
\[
C_i^{s}=\|x_{i+1}-x_i\|-h,
\]
a linear axial rod energy has the local scaling
\[
E_i^{s}\simeq \frac{EA}{2h}(C_i^{s})^2.
\]
Since XPBD compliance is the inverse constraint stiffness, the corresponding
continuum-consistent scaling is
\[
\alpha_s(h)\propto h/(EA).
\]
With material and cross-section held fixed, stretch compliance therefore
scales linearly with \(h\).

For the implemented unnormalized vector second-difference constraint
\[
C_i^{b}=x_{i-1}-2x_i+x_{i+1}-C_{i,0}^{b},
\]
a smooth centerline has \(C_i^{b}=O(h^2\kappa)\). The discrete bending energy
\[
\int_0^L \frac12 EI\kappa^2\,ds
\]
is consequently approximated by terms with stiffness proportional to
\(EI/h^3\) multiplying \(\|C_i^b\|^2/2\). Thus
\[
\alpha_b(h)\propto h^3/(EI).
\]
This cubic law applies to this unnormalized second-difference constraint.
It must not be transferred unchanged to a normalized curvature constraint,
an angle constraint, or a different stencil.

The experiment fixes reference compliances at 16 nodes and scales them by
\[
\alpha_s(N)=\alpha_{s,16}
\left(\frac{h}{h_{16}}\right),\qquad
\alpha_b(N)=\alpha_{b,16}
\left(\frac{h}{h_{16}}\right)^3.
\]
These are numerical XPBD parameters calibrated to the discrete constraint
definitions. They are not Young's modulus, shear modulus, bending modulus,
or Cosserat material constants.

## Mass discretization and experiment

The line mass is kept fixed as the mesh changes. Nodal dual lengths assign
half an adjacent segment to each endpoint and a full segment to interior
nodes; their sum is \(L\). The XPBD experiment therefore does not change total
mass merely by changing node count.

\`run_xpbd_resolution_study.py\` measures:
- mesh-dependent versus fixed-reference compliance;
- time-step, substep, and iteration-count sensitivity;
- trajectory error against a finer discrete reference;
- response to several initial lateral-velocity amplitudes;
- constraint residuals and the corresponding quadratic constraint-energy
  diagnostics.

The finest-computed trajectory and highest-iteration trajectory are discrete
references, not exact continuum solutions. Errors relative to them measure
consistency with those selected references. The experiment does not claim a
continuum convergence order.

## Interpretation boundary

Macklin et al. introduce XPBD to reduce the dependence of apparent constraint
stiffness on time step and iteration count by using compliant constraints and
a total Lagrange multiplier. The present study uses that algorithmic
framework, then derives the mesh scaling above from the specific discrete
stretch and bend energies implemented here.

The derivation is an asymptotic mesh-scaling argument for a uniform,
small-strain strand with fixed material properties. The numerical study is a
finite-resolution sensitivity experiment. Neither establishes that the
point-mass XPBD strand is physically equivalent to a shearable Cosserat rod,
nor that its compliance values can be used directly as material constants in
the Cosserat solver.
