# Conservative-advancement segment contact reference

## Scope

This note defines a narrow CCD reference for two capsule-like line segments whose endpoints move linearly during one normalized time interval. It complements the static/swept AABB broad phase in 'contact_broadphase.py' and reuses the segment closest-point query in 'cosserat_contact.py'.

The method returns a conservative lower bound on the earliest possible contact time or an explicit unresolved status. It does not resolve contact, calculate friction, update persistent contact state, or provide a general rigid/deformable CCD pipeline.

## Relative-distance bound

Let the two segment endpoint trajectories be

\[
x_i(t)=x_i^0+t v_i,\qquad t\in[0,1].
\]

A point on a linearly interpolated segment is a convex combination of its endpoint trajectories. Its speed is therefore bounded by the maximum endpoint speed of that segment. The Hausdorff distance between the segment at two times is consequently no greater than that maximum speed times the time difference.

For two segments \(A(t)\) and \(B(t)\), the distance between the sets is Lipschitz continuous with bound

\[
V_{\mathrm{rel}}
=
\max_{i\in A}\|v_i\|
+
\max_{j\in B}\|v_j\|.
\]

If the current centerline distance is \(d(t)\) and the contact threshold is \(r\), a separated pair with gap \(g=d-r>0\) cannot reach the threshold in less than

\[
\Delta t_{\min}=g/V_{\mathrm{rel}}.
\]

This is a **lower bound** on the remaining time to first contact, not an upper bound and not a time-of-impact bracket. The implementation advances by 90% of this safe-time bound, recomputes the exact segment distance, and repeats. When the lower bound is no greater than the requested tolerance, it returns 'possible_contact': contact cannot occur sooner than the reported bound, but it may occur later or may not occur at all.

If \(\Delta t_{\min}\) exceeds the remaining simulation interval, the speed bound proves 'no_hit'. A maximum-iteration limit, degenerate intermediate segment, or non-finite query produces 'unresolved', never a false 'no_hit' result. If the speed bound is zero and the initial gap is positive, the pair is stationary and is classified as 'no_hit'.

## Result semantics

- 'initial_contact': the initial centerline distance is at or below the specified effective radius.
- 'possible_contact': the lower bound on remaining time to contact is no greater than 'time_tolerance'. This is not a guarantee that contact occurs.
- 'no_hit': the speed bound proves that the threshold cannot be reached during the normalized interval.
- 'unresolved': the iteration budget or a degenerate/non-finite intermediate query prevented a sufficiently informative result.

The result records the time at which its distance was evaluated and the lower bound on additional time before contact. Their sum is a lower bound on the earliest possible contact time, not an upper bracket for the true impact time. The result is a CCD query, not a non-penetration guarantee or contact response.

## Verification and experiment

'tests/test_cosserat_contact_ccd.py' covers a fast mid-step crossing whose endpoint-only discrete check misses, a spatial-hash AABB candidate rejected by the exact distance query as a geometric near miss, a moving no-hit case, initial overlap, iteration exhaustion, and invalid inputs.

Run the deterministic cases with:

\`\`\`bash
python -m experiments.strand_dynamics.run_contact_ccd --repeats 101 \\
  --output build/contact-ccd.json
\`\`\`

The runner reports endpoint-only detection, CCD classification, evaluation time, minimum remaining time-to-contact bound, iterations, relative speed bound, and median query time for each case. The crossing fixture has an analytic centerline threshold time of 0.49 for effective radius 0.02. For this fixture the speed bound is tight, so the reported lower bound approaches the analytic time. The benchmark evaluates query behavior only; there is no contact response or penetration correction in this experiment.

## Limitations

- The motion model linearly interpolates segment endpoints. It does not bound curved trajectories, angularly rotating cross-sections, or director motion outside the centerline endpoints.
- The isotropic capsule radius is a simplified contact geometry, not a director-dependent Cosserat cross-section.
- Closest-feature changes are handled through repeated distance queries, but degenerate intermediate segments return 'unresolved'.
- Floating-point evaluation and the iteration limit mean the implementation is not a formal proof of zero tunnelling.
- A 'possible_contact' status is deliberately conservative and may precede a true collision by more than the requested tolerance if the global endpoint-speed bound is loose.
- Persistent contacts, friction, contact stabilization, coupled contact solves, and native C++ integration remain separate tasks.
