# Block Hessian support for local Cosserat rods and contact

## Scope

This note records the correspondence between the abstract block-locality results in
`MorphoPhysics/Rods/BlockLocalEnergyDerivatives.lean` and the current dynamic
Cosserat reference/native implementation. It distinguishes a mathematical support
argument from a proof of the SO(3) differential implementation or of floating-point
assembly.

## Node state and local chart

A dynamic node stores a world position \(x_i\in\mathbb R^3\) and an orientation
\(R_i\in SO(3)\). Around a fixed configuration, the six local coordinates are
translation and a world-frame left rotation increment,

\[
x_i(\delta_i)=x_i+\delta x_i,\qquad
R_i(\delta_i)=\operatorname{Exp}(\delta\theta_i)R_i.
\]

The Lean alias `CosseratRodBlockState n` is `BlockState n 6`. It represents
the six scalar coordinates at each node, not the global SO(3) manifold. For any
fixed base configuration, composing the physical energy with the above local
retraction gives a real-valued function of these local coordinates. The formal
pair-local theorem applies when that composed function depends only on the two
endpoint node blocks. The theorem does not itself define or prove properties of
`Exp`, `Log`, the left Jacobian, or the retraction.

## Actual edge constitutive energy

For edge \(i\) with rest length \(L_i\), the current implementation forms
shear/stretch and curvature/twist strains from the two endpoint states. In the
notation used by the Python and C++ references,

\[
\gamma_i =
\frac{R_i^T(x_{i+1}-x_i)}{L_i}-\gamma_i^0,
\qquad
\kappa_i =
\frac{1}{L_i}
\operatorname{Log}\!\left(
R_i^TR_{i+1}(R_i^0{}^TR_{i+1}^0)^T
\right).
\]

The edge energy is

\[
E_i=\frac{L_i}{2}
\left(
\gamma_i^T K_{s,i}\gamma_i+
\kappa_i^T K_{b,i}\kappa_i
\right),
\qquad E_{\mathrm{rod}}=\sum_i E_i.
\]

Thus each edge term depends on \((x_i,R_i,x_{i+1},R_{i+1})\), and no other
node state. This is the physical factorization premise represented by
`blockPathEdgeEnergyTerm`. The exact mixed second derivatives between node
blocks separated by more than one edge therefore vanish, provided the local
coordinate energy is twice differentiable at the configuration and along the
coordinate lines used by the formal derivative definitions.

The source implementations are
`experiments/strand_dynamics/cosserat_analytic.py`,
`experiments/strand_dynamics/cosserat_dynamics.py`, and
`cpp/include/morphophysics/rod/cosserat_analytic.hpp`. The dynamic step applies
a node-local chart map to the element tangent blocks before assembly. Since this
map acts independently at each node, it changes values within node blocks but
does not add new node-pair couplings. The Lean file currently proves the support
result for the abstract pair-local chart energy; a separate formalization of the
SO(3) retraction differential and its relation to the implementation remains
open.

## Contact support graph

`BlockContactGraphSupported contacts A` treats `contacts` as a graph of
off-diagonal node-block couplings in the assembled Hessian. Diagonal node blocks
are always allowed. An off-diagonal block may be nonzero only when its node pair
is present in the graph, in either orientation. The new theorem
`blockPairSupported_contactGraph` derives this graph support from a pair-local
block energy, and `blockContactGraphSupported_add` proves closure under
addition.

The graph is a **Hessian coupling graph**, not a raw broad-phase collision-pair
list. A point-node interaction supported on nodes \\(a,b\\) adds the edge
\\((a,b)\\). A segment-segment interaction can depend on up to four endpoint
nodes; its Hessian may couple every pair of nodes in that support. Such an
interaction must therefore be represented by the clique on its node support
(or by a more precise sparsity graph proved from its actual dependence). The
Lean predicate `BlockInteractionHessianSupported` expresses the premise that
an interaction Hessian vanishes outside a finite node support, and
`BlockSupportClique` states that the contact graph contains every off-diagonal
pair in that support. The theorem
`blockInteractionHessianSupported_contactGraph` derives the resulting graph
support. For a four-endpoint segment-segment interaction, the conservative
clique has six undirected node pairs. Merely recording one segment-pair
identifier as one graph edge would understate the possible Hessian fill.

The theorem `blockPathBanded_add_blockContactGraphSupported` gives the
combined support bound: the rod contribution may couple adjacent path nodes,
and the contact contribution may couple declared contact-graph neighbors;
all other off-diagonal node blocks vanish. This is a structural statement only.
It does not prescribe a particular sparse ordering, prove a fill bound for
factorization, or guarantee that the current block-tridiagonal LDLT remains
applicable after contacts are introduced.

## Numerical oracle and its limitations

PR #46 added a centered finite-difference Hessian oracle in
`experiments/strand_dynamics/cosserat_derivatives.py`. Its test constructs a
perturbed curved four-node rod, checks Hessian symmetry, and verifies that
off-stencil 6x6 node blocks are numerically small. This is useful evidence that
the current edge energy and local-coordinate convention exhibit the expected
path stencil for that fixture.

A finite-difference Hessian is not an exact sparsity proof: truncation and
roundoff leave small nonzero values, and one configuration does not cover all
states. The Lean theorem proves the abstract implication for all finite node
counts and block dimensions under its stated pair-locality and differentiability
assumptions. The correspondence between the actual implementation and those
assumptions is supported by the explicit strain formulas above and the existing
finite-difference oracle, but the SO(3) chart differential and native assembly
are not formally verified by this theorem.

A future contact oracle should use small systems and compare (1) a dense
finite-difference Hessian of the total rod-plus-contact energy, (2) the predicted
path-plus-contact support graph, and (3) the assembled sparse matrix. It should
include point-point and segment-segment interactions, degenerate closest-feature
transitions, active-set changes, and contact persistence. At nonsmooth feature
switches, classical second differentiability may fail; the smooth-region theorem
must not be extended across such switches without an appropriate generalized
derivative or piecewise-smooth formulation.

## Solver implications

Without contact, the local rod Hessian is block tridiagonal in node ordering,
which is the structure used by the current 6x6 block LDLT. With contact, the
combined graph generally contains nonlocal edges. A block-tridiagonal solver is
then valid only if the contact coupling is absent, eliminated, lagged by an
explicit approximation, or otherwise proven not to enter the coupled Newton
matrix. A fully coupled solve requires a solver that supports the resulting
sparse graph, or a justified approximation such as a Schur-complement or
operator-splitting method. The support theorem alone does not establish SPD,
conditioning, convergence, or runtime superiority.

## Validation boundary

The Lean statements concern exact real-valued derivatives and structural zeros.
The block formalization includes explicit one-node, two-node, three-node, and
four-node path instances, together with first-edge and last-edge boundary
identities. The Python finite-difference oracle is a numerical diagnostic. The C++ tests
check implementation-level assembly and linear residuals for the current
contact-free model. These are complementary but distinct levels of evidence;
none should be reported as a proof of the others.


## Node-local chart support theorem (2026-12-10)

`MorphoPhysics/Rods/BlockLocalCharts.lean` introduces
`NodeLocalChart` and `CosseratNodeChart`. A chart is a map applied
independently to each node's local scalar coordinates. Its codomain is abstract,
so it can represent a physical node configuration containing both a position
and an orientation without imposing a particular matrix or manifold encoding.

The theorem
`chartedBlockPairPotentialHessian_pairSupported` proves that composing a
pair-local physical potential with any node-local chart preserves the
two-endpoint Hessian support. The specialized theorem
`chartedCosseratPathEdgeHessian_edgeSupported` therefore preserves the
nearest-neighbor path stencil for six-coordinate Cosserat nodes. The contact
variant `chartedCosseratPairHessian_contactGraph` connects the same
property to the declared contact graph.

The proof uses exact invariance: perturbing a node outside the pair leaves both
charted endpoint values unchanged, so the physical pair energy is constant
along that coordinate line. Consequently, the corresponding remote iterated
derivative is zero. This argument does not require differentiability or
invertibility of the chart to establish remote zero entries. Differentiability
is still required when interpreting all entries as a classical Hessian rather
than Lean's totalized derivative operator.

This is a support-preservation theorem for arbitrary node-local maps. It is
applicable to the local update `R_i(δθ_i) = Exp(δθ_i) R_i` because that
update is node-local, but it does not prove the SO(3) exponential's analytic
Jacobian, the inverse-left-Jacobian formulas, their branch behavior near angle
pi, or equality with the C++ implementation. Those remain separate
differential-correctness obligations.

## Segment-contact numerical support oracle

PR #72 adds `segment_contact_support_edges`, which returns the conservative
six-edge clique over four distinct segment endpoints. The contact tests compare
the dense centered finite-difference Hessian against this support: every block
with a row or column outside the four endpoint nodes is exactly zero in the
tested fixture. The Gauss-Newton contact tangent is also checked for symmetry,
positive semidefiniteness within numerical tolerance, and four-node support.
The tests exercise the translational contact energy only; they do not establish
a six-DOF rotational contact model or verify a native C++ contact assembly.

The finite-difference oracle is valid only away from closest-feature and
activation transitions and under a unique stable closest feature. The exact
penalty Hessian may be indefinite; the PSD property tested for the Gauss-Newton
tangent belongs to that approximation, not to the exact contact Hessian.
Neither numerical fixture is a universal proof of the support theorem.


## Finite-support contact energy theorem (2026-12-10)

`MorphoPhysics/Rods/BlockLocalHypergraph.lean` strengthens the abstract
interaction-support premise with an energy-level construction.
`blockLocalPotential` accepts its state only as a function on the declared
finite node support. Consequently, dependence on nodes outside that support
is excluded by construction rather than supplied as a separate Hessian
assumption.

The theorem
`blockLocalPotential_mixedDerivative_eq_zero_of_remote` proves that a mixed
node-component derivative vanishes whenever either differentiated node is
outside the declared support. The resulting Hessian satisfies
`BlockLocalSupported`. The theorem
`blockLocalPotential_contactHypergraphSupported` then places every possible
off-diagonal block coupling inside the clique of a declared contact hyperedge.
This gives a direct formal chain:

`finite-support energy -> remote derivative zero -> Hessian support -> contact hypergraph clique`.

For a segment-segment contact, the declared support can contain the four
segment endpoint nodes. The theorem therefore allows all six undirected
off-diagonal node pairs among four distinct endpoints, while diagonal blocks
remain unrestricted. It does not assert that all six couplings are nonzero;
it establishes a conservative upper bound on possible nonzero blocks.

The existing `BlockInteractionHessianSupported` and
`blockInteractionHessianSupported_contactGraph` remain useful for
interactions whose support is established by another derivation. The new
energy-level theorem supplies one such derivation for a potential represented
as a function of only its support-restricted state.

This is still an abstract contact-energy model. It does not prove that a
particular closest-point segment distance, activation function, friction law,
or contact persistence state is differentiable. At closest-feature changes,
activation boundaries, or nonsmooth friction transitions, a classical Hessian
may fail to exist. The theorem also does not verify the support metadata used
by a runtime broad/narrow-phase implementation, nor the correctness of a
native C++ assembly.


## Node-indexed Cosserat chart family (2026-12-10)

The shared `NodeLocalChart` abstraction is sufficient for proving that one
common node-local map cannot introduce remote couplings. A Cosserat retraction,
however, normally uses a node-specific base orientation. A single shared map
does not make that reference-frame dependence explicit.

The follow-up `NodeLocalChartFamily` abstraction therefore assigns a chart to
each node. Each chart may close over node-specific reference data, including
the base orientation used by a local update such as
`R_i(δθ_i) = Exp(δθ_i) R_i`. The theorems
`nodeChartedCosseratPairHessian_pairSupported` and
`nodeChartedCosseratPathEdgeHessian_edgeSupported` prove that different
endpoint charts preserve pair and nearest-neighbor support. The corresponding
contact-graph theorem preserves the declared pair support as well.

This closes the structural gap between a shared abstract chart and a family
of per-node local frames. It still does not prove the differential of the
SO(3) exponential, logarithm, or retraction, nor establish the correctness of
the left/right Jacobian convention or its floating-point implementation.
Those require a separate analytic correspondence proof and implementation
tests against the chosen C++ convention.


## Finite contact-energy assembly and path/contact union (2026-12-10)

The single-interaction theorem is now extended to a finite family of
interactions with independent supports. `blockContactLocalEnergySum` defines
the total contact energy as a finite sum of support-restricted potentials.
Under explicit termwise differentiability assumptions,
`mixedBlockCoordinateDerivative_blockContactLocalEnergySum` identifies the
Hessian entries of the total energy with the sum of local interaction
Hessian entries.

If every interaction support is a member of the declared contact hypergraph,
`blockContactLocalEnergySum_contactHypergraphSupported` proves that the
assembled contact Hessian has no off-diagonal node block unless both nodes
occur together in at least one declared contact support. This is the
energy-level assembly result; it does not require reducing each multi-node
interaction to an arbitrary list of pairwise forces.

The theorem `blockPathBanded_add_blockContactHypergraphSupported` then
combines this contact result with the path-banded rod Hessian. The total
Hessian can couple adjacent rod nodes and nodes co-occurring in a contact
support, while all other off-diagonal node blocks vanish. This is the
hypergraph form of the path-plus-contact sparsity union.

The differentiability assumptions are sufficient conditions for exchanging
the finite sum and iterated coordinate derivatives. They do not prove that a
specific contact energy is smooth across closest-feature switches, activation
boundaries, or friction transitions. The resulting support theorem does not
imply symmetry, positive definiteness, solver convergence, or a sparse
factorization fill bound.


## Quadratic Cosserat constitutive energy in Lean (2026-12-10)

`MorphoPhysics/Rods/CosseratConstitutiveEnergy.lean` now records the
constitutive energy form used by the current discrete Cosserat reference and
native implementation. `CosseratEdgeConstitutiveEnergy` contains an edge rest
length, endpoint-pair shear/stretch and curvature/twist strain maps, and the
two 3x3 material stiffness matrices. Its energy is defined as

`L/2 * (gammaᵀ Ks gamma + kappaᵀ Kb kappa)`.

The strain maps are functions of exactly the two endpoint configurations.
Fixed rest data, including rest shear and rest relative rotation, can be
captured by those edge-specific functions. `CosseratEdgeConstitutiveFamily`
provides one such model per path edge.

The theorem
`nodeChartedCosseratConstitutiveEdgeHessian_edgeSupported` instantiates the
node-indexed chart support theorem for this quadratic constitutive form.
`nodeChartedCosseratConstitutiveHessianSum_pathBanded` proves that the sum of
the local constitutive edge Hessians has the block-tridiagonal path stencil.
No symmetry or positive-definiteness condition is required for these support
results.

The remaining abstraction boundary is deliberate: the strain maps are still
parameters. The Lean module does not yet define the actual matrix expression
`R_i^T (x_{i+1}-x_i)/L_i - gamma_i^0` or the SO(3) logarithmic curvature
strain, nor prove the analytic differential of that logarithm under the
world-frame left retraction. The repository's Python/C++ formulas and
finite-difference tests provide the implementation correspondence evidence;
the next formalization increment must encode those maps and prove their
coordinate convention, while retaining the explicit branch exclusion near
the logarithm cut locus.


## Explicit matrix-level Cosserat strain maps (2026-12-10)

`MorphoPhysics/Rods/CosseratStrainMaps.lean` now defines the node
configuration as a world position and a 3x3 orientation matrix, and writes
the current edge strain formulas explicitly. The shear/stretch strain is

`gamma_i = R_iᵀ (x_{i+1} - x_i) / L_i - gamma_i⁰`,

and the curvature/twist strain is

`kappa_i = Log(R_iᵀ R_{i+1} (R_i⁰ᵀ R_{i+1}⁰)ᵀ) / L_i`.

The file defines the transpose, matrix multiplication, and matrix-vector
products used by these expressions, then evaluates the same quadratic
constitutive energy with the edge material tensors. It composes the formulas
with the node-indexed chart family and proves the resulting edge Hessian is
supported on its two endpoint node blocks; the assembled path Hessian remains
block tridiagonal.

The matrix-level formalization intentionally does not assert that arbitrary
orientation matrices are elements of SO(3). The `logSO3` map is still an
explicit parameter, and its principal-domain restrictions and differential
are not yet formalized. This is the next mathematical boundary: prove that
the chart outputs are proper rotations, encode the selected world-frame left
retraction, and establish the differential of the relative-rotation logarithm
with the repository's left-Jacobian convention. Near the pi cut locus, the
current implementation rejects ill-conditioned inputs; the formal domain
must reflect that restriction rather than silently extending the logarithm.


The module also defines the total node-charted constitutive path energy as the
finite sum of edge terms. Under explicit termwise differentiability
assumptions, `nodeChartedCosseratDiscretePathEnergySum_hessian_eq_assembled`
identifies its mixed coordinate derivative with the corresponding entry of
the assembled edge Hessian. This separates the energy-to-assembly calculus
obligation from the independent edge-support theorem.


## SO(3) node-chart domain (2026-12-10)

`MorphoPhysics/Rods/CosseratSO3Geometry.lean` introduces the real
three-dimensional matrix special orthogonal group using Mathlib's
`Matrix.specialOrthogonalGroup (Fin 3) ℝ`. A Cosserat node orientation is
now representable as an element of this subtype, whose invariant includes
orthogonality and determinant one.

The `CosseratSO3Retraction` interface maps a three-component rotation
coordinate to an SO(3) element and records the zero-increment identity.
`cosseratWorldLeftRotationUpdate` multiplies this increment on the left of
the base orientation. Its matrix representation and preservation of
orthogonality/determinant one are proved directly from the group structure.
The six-coordinate node chart combines world translation with this
node-specific left rotation update; its zero-coordinate identity and
proper-rotation output are formalized.

The relative edge rotation is also constructed within SO(3), including the
rest-relative rotation inverse. The principal logarithm is now typed as a
partial mathematical operation over an explicit admissible subset of SO(3),
rather than an unconstrained function on arbitrary 3x3 matrices. The domain
predicate remains model-supplied: this increment does not yet prove a
numerical angle bound, construct the matrix exponential, or establish the
logarithm's differential. In particular, the inverse-left-Jacobian formula
used by Python and C++ remains a separate analytic correspondence task.

This formalization is an exact-real algebraic domain guarantee. It does not
verify floating-point orthogonality tolerances, the Rodrigues implementation,
or runtime branch rejection. The Python/C++ references use finite-value and
orthogonality/determinant checks and reject inputs within 1e-6 radians of the
pi cut locus; these numerical policies remain implementation-level evidence.

## World-frame left-perturbation convention (2026-12-10)

The SO(3) geometry module now proves the group identity for the relative edge
rotation under independent world-frame left increments. With
`R_i' = Δ_i R_i` and `R_{i+1}' = Δ_{i+1} R_{i+1}`, the relative rotation
used by the discrete strain map becomes

\[
Q' = R_i^{-1} Δ_i^{-1} Δ_{i+1} R_{i+1}
     (R_i^0{}^{-1} R_{i+1}^0)^{-1}.
\]

This is an exact group identity and fixes the multiplication order of the
left-increment convention. It does not differentiate the logarithm or
identify `Δ` with the matrix exponential.

The Python and C++ analytic implementations both use the same convention:
`R_i(δθ_i) = Exp(δθ_i) R_i`, and both form the rotational strain Jacobian
with `J_l(φ)^{-1} R_i^T` (with opposite signs for the two endpoints).
The Python test
`test_left_jacobian_inverse_matches_exp_log_differential` checks the
directional differential of `Log(Exp(εv) Exp(φ))` against
`J_l(φ)^{-1}v`; its element-Jacobian test compares all endpoint
coordinates against centered differences. The C++ analytic test independently
checks element strain Jacobians and the inverse-left-Jacobian directional
derivative against centered differences. These are numerical correspondence
tests, not formal proofs of the analytic identities.

The remaining formal obligation is to define the exponential/retraction
differential and derive the principal logarithm differential on an explicit
open domain excluding the π cut locus. Runtime validation tolerances and
native assembly correspondence remain implementation-level checks.

## Concrete SO(3) exponential retraction (2026-12-10)

`CosseratSO3Geometry.lean` now defines the hat map from a rotation vector to
a skew-symmetric 3x3 matrix and defines the node increment by the matrix
exponential of that skew matrix. The proof that the result lies in SO(3)
uses two separate arguments: transpose/negation of the exponential proves
orthogonality, while continuity of `det(exp(t A))` along `t ∈ [0,1]`
selects determinant +1 from the two possible orthogonal determinant values.
The zero-increment identity is then derived from `exp(0) = I`; the chart no
longer needs an arbitrary user-supplied increment function for its standard
concrete instance.

This establishes the exact-real matrix-exponential retraction and its
SO(3) codomain. It does not yet identify the matrix exponential with the
Rodrigues closed form used by Python/C++, nor derive the Fréchet derivative
of the exponential or the principal-logarithm differential.

## Concrete exponential chart composed with discrete Cosserat energy (2026-12-10)

`CosseratSO3EnergyBridge.lean` now provides
`cosseratSO3ExponentialNodeChartFamily`, which fixes every node's retraction
to the proved matrix-exponential map rather than leaving it model-supplied.
The bridge proves the zero-coordinate identity and transfers both the
per-edge endpoint-support theorem and the assembled path-banded Hessian
theorem to this concrete chart family and the existing explicit discrete
Cosserat strain/constitutive energy definitions.

The curvature logarithm in `CosseratDiscreteEdgeKinematics` remains a
model-supplied total matrix function. The separate proof-carrying
`CosseratSO3PrincipalLog` interface has an explicit admissible domain but is
not yet wired into that energy constructor. The logarithm's local
differentiability and its derivative formula remain unproved; therefore
the structural Hessian support result must not be read as a proof that the
physical principal-log energy is twice differentiable at every state.

## Open principal-log domain and typed edge adapter (2026-12-10)

`CosseratSO3PrincipalLog` now carries an explicit open-domain proof. Its
matrix adapter agrees with the proof-carrying principal value on SO(3)
rotations inside that domain and uses zero only as a total extension outside
it. `CosseratSO3DiscreteEdgeKinematics` stores the rest-relative rotation as
an SO(3) element and retains the typed logarithm object; its conversion to
the existing matrix-level edge energy preserves the principal-log value
whenever the relative matrix is in the declared domain.

The adapter is a compatibility layer, not a proof of smoothness across the
domain boundary. The physical curvature energy is only represented by the
principal-log formula where the relative rotation is SO(3) and lies in the
declared domain. A remaining proof obligation is to show that the existing
matrix relative-rotation expression agrees with the typed SO(3) group
expression, and to derive local differentiability and the inverse-left-
Jacobian formula there.

## Typed/matrix relative-rotation identity (2026-12-10)

The SO(3) energy bridge now proves that the legacy matrix-level relative
rotation `R_i^T R_{i+1} (R_i^0{}^T R_{i+1}^0)^T` is exactly the matrix
representation of the typed group expression
`R_i^{-1} R_{i+1} (R_i^0{}^{-1} R_{i+1}^0)^{-1}` for SO(3)-typed node
orientations and rest-relative rotations. Consequently, the matrix relative
rotation is itself in SO(3), so the principal-log adapter does not take its
non-SO(3) fallback on these typed states.

On the declared principal-log domain, a further theorem equates the
legacy explicit curvature strain to the typed SO(3) curvature strain.
This closes the representation-conversion gap for the relative rotation
and the value of the curvature strain. It does not yet establish the
differentiability of that strain or the inverse-left-Jacobian formula.

## Matrix-exponential derivative at the identity (2026-12-10)

`CosseratSO3Geometry.lean` now imports the matrix-exponential differential
theory and proves that the Fréchet derivative of the matrix exponential at
the zero matrix is the identity continuous-linear map. This is the exact
ambient-matrix base-point derivative needed for the SO(3) left-Jacobian
development.

This result is only at the identity/zero algebra element. It does not yet
derive the derivative at a general rotation vector, restrict the derivative
to the three-dimensional skew subspace, or establish the principal-log
differential away from the identity.

## SO(3) left-trivialized logarithm differential and implementation convention (2026-12-11)

The world-frame rotational retraction used by the Python and C++ rod implementations is

`R_i(\delta_i)=\operatorname{Exp}(\widehat{\delta_i})R_i`.

For one edge, define the relative rotation and its principal rotation vector by

`Q=R_i^T R_{i+1}(R_i^0{}^T R_{i+1}^0)^T`, `\phi=\operatorname{Log}(Q)`.

To first order in simultaneous world-frame increments `\delta_i,\delta_{i+1}`,

`Q(\epsilon)=\operatorname{Exp}(\epsilon R_i^T(\delta_{i+1}-\delta_i))Q+O(\epsilon^2)`.

The perturbation is therefore a **left** perturbation of the relative rotation, expressed in the body coordinates of node `i`. With the convention

`\operatorname{Exp}(\phi+\epsilon\dot\phi)=\operatorname{Exp}(\epsilon\eta)\operatorname{Exp}(\phi)+O(\epsilon^2)`

the differential is

`\dot\phi=J_l(\phi)^{-1}\eta
=J_l(\phi)^{-1}R_i^T(\delta_{i+1}-\delta_i)`.

Consequently the two rotational endpoint blocks of the curvature-strain Jacobian are

`D_{\theta_i}\kappa_i=-J_l(\phi)^{-1}R_i^T/L_i`,
`D_{\theta_{i+1}}\kappa_i=+J_l(\phi)^{-1}R_i^T/L_i`.

This establishes the sign and multiplication order used in
`experiments/strand_dynamics/cosserat_analytic.py` and
`cpp/include/morphophysics/rod/cosserat_analytic.hpp`. The inverse left
Jacobian used by both implementations is

`J_l(\phi)^{-1}=I-\tfrac12\widehat\phi+c(\theta)\widehat\phi^2`,
`c(\theta)=\theta^{-2}-\frac{1+\cos\theta}{2\theta\sin\theta}
=\theta^{-2}-\frac{\cot(\theta/2)}{2\theta}`,
`\theta=\|\phi\|`.

At the removable singularity `\theta=0`, the coefficient has the series

`c(\theta)=\tfrac1{12}+\tfrac{\theta^2}{720}
+\tfrac{\theta^4}{30240}+O(\theta^6)`.

The production reference code uses this series for small angles and rejects a
neighborhood of the principal-log cut locus near `\theta=\pi`; the current
numerical rejection threshold is `\pi-\theta<10^{-6}`. The mathematical
principal chart excludes the cut locus itself, while this finite-width guard
is an implementation conditioning policy, not a redefinition of the exact
analytic domain.

Evidence in the repository is complementary:
- `tests/test_cosserat_analytic.py::test_left_jacobian_inverse_matches_exp_log_differential` checks the left-perturbation logarithm differential against centered differences at a representative nonzero rotation.
- `test_element_strain_jacobians_match_centered_differences` checks every endpoint degree of freedom for a curved four-node fixture.
- `test_inverse_left_jacobian_directional_derivative_matches_centered_difference` checks 102 seeded directions spanning small and moderate rotation magnitudes.
- `tests/test_cosserat_so3_edge_cases.py` checks multiple rotation scales and the small-angle limit.
- The C++ implementation uses the same half-angle coefficient and the same `-1/2 [phi]` sign.

These tests support the implemented convention numerically; they are not an exact-real proof. The Lean development now proves only the exponential-chart derivative at zero (PR #105). The next analytic formalization must prove the general derivative with this precise left-trivialized convention, then derive the inverse-left-Jacobian differential on an explicit branch domain. A right-trivialized derivation must not be substituted without also changing the multiplication order and Jacobian sign convention.

