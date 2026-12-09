# Conservative-advancement segment contact reference

## Scope

This note defines a narrow CCD reference for two capsule-like line segments whose endpoints move linearly during one normalized time interval. It complements the static/swept AABB broad phase in `contact_broadphase.py` and reuses the segment closest-point query in `cosserat_contact.py`.

The method returns a conservative possible-contact time interval or an explicit unresolved status. It does not resolve contact, calculate friction, update persistent contact state, or provide a general rigid/deformable CCD pipeline.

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

If the current centerline distance is \(d(t)\) and the contact threshold is \(r\), a separated pair with gap \(g=d-r>0\) cannot reach the threshold earlier than

\[
\Delta t_{\mathrm{safe}}=g/V_{\mathrm{rel}}.
\]

The implementation advances by 90% of this bound, recomputes the exact segment distance, and repeats. When the remaining conservative time bound is no greater than the requested tolerance, it returns the interval

\[
[t,\min(1,t+g/V_{\mathrm{rel}})].
\]

This interval contains any first threshold crossing under the stated linear endpoint-motion assumption. A maximum-iteration limit, degenerate intermediate segment, or non-finite query produces `unresolved`, never a false `no_hit` result. If the speed bound is zero and the initial gap is positive, the pair is stationary and is classified as `no_hit`.

## Result semantics

- `initial_contact`: the initial centerline distance is at or below the specified effective radius.
- `possible_contact`: a conservative time interval of width no greater than `time_tolerance` remains.
- `no_hit`: the speed bound proves that the threshold cannot be reached during the interval.
- `unresolved`: the iteration budget or a degenerate/non-finite intermediate query prevented a sufficiently narrow interval.

The returned interval is not an exact root and can be conservative for a near miss. The result separately records the time at which its reported distance was evaluated; for an ordinary bracket this is the lower bound, except when numerical overlap is sampled inside the bracket. It is a CCD query result, not a non-penetration guarantee or contact response.

## Verification and experiment

`tests/test_cosserat_contact_ccd.py` covers a fast mid-step crossing whose endpoint-only discrete check misses, an AABB false positive rejected by the exact distance query, initial overlap, iteration exhaustion, and invalid inputs.

Run the deterministic cases with:

```bash
python -m experiments.strand_dynamics.run_contact_ccd --repeats 101 \
  --output build/contact-ccd.json
```

The runner reports endpoint-only detection, CCD classification, conservative interval, iterations, relative speed bound, and median query time for each case. The crossing fixture has an analytic centerline threshold time of 0.49 for effective radius 0.02. The benchmark evaluates query behavior only; there is no contact response or penetration correction in this experiment.

## Limitations

- The motion model linearly interpolates segment endpoints. It does not bound curved trajectories, angularly rotating cross-sections, or director motion outside the centerline endpoints.
- The isotropic capsule radius is a simplified contact geometry, not a director-dependent Cosserat cross-section.
- Closest-feature changes are handled through repeated distance queries, but degenerate intermediate segments return `unresolved`.
- Floating-point evaluation and the iteration limit mean the implementation is not a formal proof of zero tunnelling.
- A possible-contact interval can be a false positive; a narrow-phase refinement or conservative response stage must consume it.
- Persistent contacts, friction, contact stabilization, coupled contact solves, and native C++ integration remain separate tasks.
