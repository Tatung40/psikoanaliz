# Phase 2B exact computation DAG (local candidate; not a parity certificate)

Base remote commit: 338ebc5962061dc9daf2e6f70be22963b52395a2.
One optimization round only. No fit, response draw, bootstrap, pilot or public activation.

1. Re-read complete source roster/bytes, dependency RECORD bytes and runtime identity. Exact full-key comparison may reuse their computed hashes; never trust mtimes, lengths or digest equality alone.
2. Form lossless typed physical-point/design keys: arrays retain dtype, shape and exact bytes; include original data, pattern frequencies, equality maps, physical coefficients, original latent variances, domain bounds, actual native/common quadrature arrays, model and semantic node role. Same-call and exact engine/source identity prefix all numerical caches.
3. For each independent group and objective, retain both registered finite-difference scales and every physical direction. Item-only perturbations change one item: unchanged node-score exponential factors are bitwise reusable. Updated factors use the original expressions and original arithmetic order. Posterior normalization and all cross-score products are recomputed for every distinct stencil point.
4. Assemble full information as sum_g S_g' I_g S_g, with no dropped cross-information. Reuse identical full physical point matrices; independent-group primitive reuse does not certify a fit or hypothesis. H0/H1 role remains bound in the fit/receipt nodes.
5. For each contrast construct the exact full-rank H1 chart at embedded H0, transform T'I T and profile phi with solve. Keep all 12/24 gamma coordinates. This contrast-specific work is never replaced by own-point or inactive-face information.
6. Reuse native/common own-point value/score in physical KKT. Cache outputs only behind full byte keys; return detached containers and immutable numerical buffers.
7. Bind fresh pair/hypothesis/call/source identities and emit the unchanged immutable receipt payload. No CI certificate means no inference release.

## Baseline CPU attribution
Measured on unchanged source; Windows process CPU clock has 15.625 ms granularity. Entries are nested and must not be summed as disjoint costs.

| Node | CPU seconds | Calls |
|---|---:|---:|
| Source/engine hashing | 0.28125 | 9 |
| Canonical serialization/binding (`packed`) | 0.046875 | 328 |
| Native likelihood/score (includes KKT recomputations) | 0.015625 | 40 |
| Common likelihood/score (includes KKT recomputations) | 0.1875 | 40 |
| Own-point information, native/common | 0.953125 / 2.765625 | 28 / 28 |
| Group derivative construction, native/common | 2.5625 / 8.578125 | 36 / 36 |
| Embedded-H0 group derivatives (direct cProfile caller edge) | 5.859375 | 16 |
| Own-point group derivatives (direct cProfile caller edge) | 3.109375 | 56 |
| Both finite-difference stability stencils | 8.953125 | 54 dual-scale builds in separate cProfile baseline |
| Matrix assembly | 0.03125 | 72 |
| Stability/eigenchecks | below clock resolution | 40 |
| Schur profiling | below clock resolution | 16 |

The detailed breakdown total was 11.828125 CPU seconds. The separate cProfile total was 10.484375 CPU seconds; host/frequency variability precludes treating these as one additive timing run. The last two caller-edge entries and the dual-scale build time come from the cProfile run, not the second objective-split timing run. They must not be added to its native/common totals. No stability direction or calculation was assigned an invented independent cost.

Repeated work: 56 own-point information requests for 24 distinct point/objective matrices; 72 group requests for 54 distinct group-point/objective derivative blocks. Eight contrasts contain 12 distinct archived fits. Source bytes must still be verified on every pair. Existing group-point memoization already removes most reusable expensive work; remaining distinct posterior/stencil evaluations dominate.

## Preserved scope
Native quadrature is GH61 for archived 3PL and GH201 for archived 4PL. Common is moving GH201. These measurements do not establish default GH61 4PL or Render half-CPU deployment performance. Warm runs use fresh numerical caches after an uncached reference call in a separate process. No earlier-call receipt/information is accepted; the repeated engineering call identity is solely for exact byte comparison.
