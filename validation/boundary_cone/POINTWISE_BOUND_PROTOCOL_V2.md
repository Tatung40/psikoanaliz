# Prospective joint-DIF production receipts, version 2

Parent: Tatung40/psikoanaliz PR #307, b8b1f7d3d2c8d4a9bb62c3afa1dd5e169930e6ad.
Branch: codex/joint-dif-production-receipt-v2.
Stacked target: codex/joint-dif-pointwise-conservative-lr.

This is a protocol-only change, before production implementation. V1, PR #307,
historical evidence, recovery V4/V6, all 699 statuses and the stopped pilot are
unchanged. No response generation, bootstrap, recovery refit or campaign is
authorized. Engineering evaluations use committed deterministic data/points.

## 1. Mathematical claim and prospective operational change

Retain the conditional pointwise cone-domination theorem in
POINTWISE_BOUND_PROTOCOL.md. At each fixed identifiable regular null point,
with positive-definite efficient information, accepted likelihood maximizers
and negligible numerical approximation error, the registered envelope gives
pointwise asymptotically conservative inference. There is no uniform,
finite-sample, exact-mixture, least-favourability or optimality claim.

Convergence, physical KKT and positive observed information do not prove a
global maximum, population information or population LAN. V2 must not emit or
require a GLOBAL/accepted_optimum Boolean as evidence of globality. Record
only factual optimizer termination, iterations, registered default cold-start
policy, achieved logLik and feasibility. An unexposed optimizer message is
recorded as unexposed, never invented. Accepted likelihood maximization remains
a mathematical assumption, explicitly explained in reports.

Per-fit Python diagnostics remain mandatory. Independent R becomes an
engine/source/runtime-bound CI assurance, prospectively, rather than a
per-request fit or evaluation. No V1 receipt is converted or grandfathered.
V2 may reuse the isolated p_boundary_upper_bound arithmetic primitive, but
must not weaken or modify the V1 receipt checker or historical gates.

Scope: 12 binary items, three groups, two prespecified studied items and all
remaining items as anchors. Retain reference N(0,1), free focal means/variances,
original equality constraints, production bounds and production quadrature.
Pairwise scopes retain all 12 items. Shared g is estimated for every item;
3PL fixes u=1; 4PL estimates all 12 shared u coordinates as well.

## 2. Physical objective, score and KKT

Port the binary physical likelihood/analytic score logic from
validation/python_mirt_dif_joint/recovery.py and the objective definitions from
common.py and v3_evaluate.py. Production core must not import validation/.
Retain stable log probabilities, normalized quadrature masses, frequency
compression and exact shared-slot accumulation. No probability clipping,
pseudocounts, epsilon movement or changed optimizer is permitted.

Coordinates are physical a,b,g,u, focal mean and focal standard deviation.
R uses d=-a*b; it must not be mistaken for difficulty. Native Python quadrature
uses the actual fixed Hermite grid and fitted-normal reweighted masses;
common quadrature uses the registered moving GH201 rule. The independent R
evaluator must implement these same objectives explicitly, not substitute
R's default equispaced quadrature. Cache immutable base nodes/masses without
altering their values. Record every actual native setting, including absence
of an additional theta truncation; never silently introduce [-6,6].

Do not port recovery.py's convenience sd box [exp(-7),exp(7)] to production.
Use the actual library latent domain and retain its covariance-ridge refusal.
All item bounds remain a=[.1,5], b=[-6,6], g=[0,.5], u=[.5,1].

For a maximized log likelihood with physical score s, the projected component
is max(s,0) at a lower bound, min(s,0) at an upper bound and s in the interior.
Use the existing activity diagnostic 1e-6 and max(abs(component))/N <=1e-5.
This activity tolerance is not a uniform separation constant. Exact genuine
g=0/u=1 directions stay physical; a vanishing logit gradient is never KKT.
Missing/nonfinite scores, infeasibility, computational a/b/g/u walls, native
covariance-ridge activity, unequal supposedly shared asymptotes or g>=u refuse.
No negative LR is clipped; every nonfinite or negative signed LR refuses.

## 3. Embedded-H0 information and profiling map

Use H1's physical chart and embed the actual H0 point by replicating every
tested H0 shared a/b value into its corresponding H1 group slots. Preserve
all other H0 coefficients and latent distributions. The embedded objective
must reproduce H0 logLik under the same quadrature without optimizing.

For each tested coefficient let delta_g=x_g-x_reference. Let gamma contain
all 12 shared g, plus all 12 shared u for 4PL, including interior and genuine
boundary coordinates. Phi contains the remaining interior nuisance coordinates,
including tested coefficients' common reference levels and free latent terms.
For x=T*(delta,gamma,phi), T has identity columns and adds each common reference
phi column to the associated tested group rows. This is an invertible linear
chart. Holding delta=0 and changing that phi column moves all tied groups,
not just the reference. A raw coordinate-submatrix shortcut is not equivalent.

Expected dimensions (phi is the same for both models):

| Scope/family | d | m: 3PL/4PL | dim H1: 3PL/4PL | dim phi |
|---|---:|---:|---:|---:|
| Three-group omnibus | 4 | 12/24 | 48/60 | 32 |
| Three-group uniform | 2 | 12/24 | 44/56 | 30 |
| Three-group nonuniform | 2 | 12/24 | 48/60 | 34 |
| Pairwise omnibus | 2 | 12/24 | 42/54 | 28 |
| Pairwise uniform | 1 | 12/24 | 40/52 | 27 |
| Pairwise nonuniform | 1 | 12/24 | 42/54 | 29 |

Verify d against stored H1-H0 parameter counts, T's rank and the complete slot
roster. No gamma coordinate may disappear according to observed activity.

At embedded H0, compute H1's full physical observed information for native
and common objectives. Apply T' I T. Profile phi using stable linear solves:

    J_eta|phi = J_eta_eta - J_eta_phi * solve(J_phi_phi,J_phi_eta)

Never form an explicit inverse. Require residual dimension d+m exactly.
Genuine boundary directions remain in the information. Neither a transformed
Hessian nor the old inactive-face Hessian may be labelled residual information.
Nonfinite, singular or indefinite required blocks refuse. Require positive
numerical eigenvalues, condition <=1e8 and registered stability <=.001.
Do not add a ridge, eigenvalue floor or pseudoinverse to obtain a pass.

Retain registered physical-score finite-difference scales 1e-4 and 5e-5 for
information stability. Use feasible central stencils in the interior and
second-order one-sided stencils at genuine faces. This evaluates neighboring
points; it does not nudge the fitted point. If a valid finite stencil or
positive normalization diagonal is unavailable, refuse rather than floor it.
Independent finite differences must verify analytic physical scores.

Own-point native/common curvature, embedded-H0 full information and its
Schur complement have distinct scopes and hashes. Store those distinctions.
For both H0/H1 receipts bind residual diagnostics to the contrast pair, exact
embedded-H0 coefficient point and profiling map. A change to either fit must
invalidate those diagnostics, even if the other fit is unchanged.

## 4. Immutable receipt and binding

Implement core/joint_dif_receipt.py after preflight clears. Schema:

    schema: joint_dif_receipt/2
    receipt_id, fit_binding, hypothesis: H0|H1
    contrast: model, family, scope, item, groups, d, m
    inputs: data_sha256, group_vector_sha256, original_levels, category_labels,
            reference_group, anchor_map, equality_map, bounds_spec,
            quadrature: scheme, n_quadpts, nodes_hash, weights_hash, theta_limits
    engine: python, numpy, scipy, mirt versions, source_sha256, parity_manifest_id
    fit: coefficient_hash_physical, latent_hash, loglik, n_parameters,
         converged, iterations, feasible, computational_walls, genuine_faces
    diagnostics: native_loglik_recalculated, common_loglik_python,
                 native_mapping_error, kkt_physical_per_person,
                 lambda_min_native, condition_native, stability_native,
                 lambda_min_common, condition_common,
                 lambda_min_residual, condition_residual, residual_dimension

Also record factual termination/start-policy descriptors, pair binding,
information-point identity, chart hash and separate native/common residual
diagnostics. Scalars must not conceal missing matrices or incorrect dimensions.
Preserve existing mapping <=1e-5 and curvature/condition/KKT limits; reference
likelihood/LR limits remain .001 and latent-mapping limit remains .005.

Construct recursively immutable data or immutable serialized bytes with copied
views. Hash typed shapes, exact array bytes and canonical metadata, preserving
original input/group/level/category order. Bind original consumed inputs as well
as normalized responses; do not claim to hash upload bytes the API never receives.
Bind coefficients without rounding, latent distributions, both designs, logLik,
counts, every quadrature setting, bounds, current source and engine certificate.
A per-call identity prevents acceptance of a receipt from a previous invocation.
Operational identifiers are not response-generation seeds.

Quadrature rule/settings must match across H0/H1. Effective fitted-normal
weights (and moving-grid physical nodes) may legitimately differ with latent
estimates; record and bind each exact array. Do not incorrectly demand equality
of fitted effective weights. Any alteration inconsistent with the recorded
point/rule invalidates its receipt. H0/H1 receipt swaps must refuse.

## 5. Source/runtime-bound CI parity certificate

A committed parity manifest must be generated only by successful CI, never by
editing a PASS record. Bind the production source/import closure and ported
engine, dependency lock and actual runtime/platform, R 4.6.1/mirt 1.48,
parameterization, bounds, quadrature, physical KKT definition, tolerances,
registered interior/genuine-boundary/adversarial fixtures and CI provenance.
The initial archive environment is Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1,
mirt 1.2.0 and pandas 3.1.2. Other runtime/build entries need their own executed
CI assurance; version similarity is not equivalence. Include relevant package
source/build identities, not only friendly version labels.

Use the previously specified engineering limits: probabilities <=1e-10,
logLik <=1e-8, LR <=1e-7, physical KKT parity <=1e-5/person and p/Holm <=1e-12.
Compare identical physical points/objectives; this is not a new optimizer
recovery or a sampling-calibration campaign. Any failed fixture remains failed.

The certificate records source commit, workflow identity, run/attempt and
artifact digest. Its ID hashes its canonical payload. Exclude only the
certificate payload itself from source hashing to avoid self-reference;
include producer, verifier, protocol and complete declared production source.
No certificate created for one source/runtime may authorize another.
Any relevant source/dependency change invalidates it; missing/stale assurance
refuses p before expensive work where feasible. There is no per-request R call.

The workflow/manifest generator precedes final engineering integration.
If later end-to-end source changes invalidate its certificate, CI must issue
and commit a new certificate-only seal after the final source is frozen.
No manual checksum repair, certificate reuse or inferred CI pass is permitted.

## 6. Dispatcher, Holm and public contract

Keep fit estimates, native LR and stored df unchanged. V2 emits receipts
automatically from actual fits. Only eligible pairs with a current certificate
reach p_boundary_upper_bound. Use fixed m=12/24, never active-set reduction.
No R, chi-square, bootstrap, clipping or other fallback follows refusal.
Retain the explicit planned roster: M=2 per three-group family, M=6 per pooled
pairwise family. Missing members occupy internal p=1 slots; public p/Holm stay
empty. Cross-check observed Holm members against R p.adjust(...,'holm',n=M).

UI/report/CSV/XLSX must agree using the real public result path. Keep the natural
refusal wording and omit development-status labels. Distinguish unavailable
software diagnostics from actual data/model failures in detailed explanations.
Preserve historical APIs/statuses, all 699 records, licences and provenance.

## 7. Verification, performance and stop rules

Negative tests change one response, group, reference, level order, category,
anchor/equality map, quadrature setting/node/weight, coefficient by 1e-12,
source/version or H0/H1 role. Reject transformed KKT, computational/genuine
boundary confusion, wrong information scope/dimension, singular/indefinite
blocks, settings mismatch, negative-LR clipping, Holm shrinkage and export drift.

Regression checks use original coefficient points and their recorded native
schemes, not similarly named substitutes. Reconcile physical scores and common
information with reconstructible archived points; preserve V4/V6 bytes and
the 3PL 10/9 and 4PL 6/4 arithmetic anchors without promoting them to release
eligibility. Verify the 699 inventory and stopped ledger unchanged.

### Prospective deterministic 4PL fixtures

Register seven engineering classes: interior; g=0 only; u=1 only; simultaneous
g=0/u=1; computational wall; flat/singular information; H0/H1 binding mismatch.
They use committed binary response data without response generation. Declare
each physical coefficient point and design before executing the future checks;
do not select fixtures after observing their acceptance or timings.

Interior point family: item j=0..11 has a_j=1+.02*j, b_j=-1.1+.2*j,
g_j=.1, u_j=.9; group means (0,-.4,.4), standard deviations (1,1.1,.9).
All item parameters are shared at the null; use the same three-group and
pairwise H0/H1 maps in the dimension table. Boundary variants set all g to
zero, all u to one, or both, respectively, without epsilon movement.
Computational-wall variants change one declared item a to .1/5, b to -6/6,
g to .5 or u to .5. The flat variant sets g=u=.5. A singular-information
algebra fixture tests a zero eigenvalue separately. Binding-mismatch fixtures
alter only one recorded H0/H1 input/design/point after receipt construction.

These are prospective probability/score/information/binding checks, not
maximum-likelihood fits, sampling calibration or recovery of historical
vectors. They must never inject eligibility or receipts into production.
Physical KKT or positive information is not asserted at an arbitrary engineering
point. Only the separate real production path can demonstrate eligible p/Holm.
For 3PL, u=1 is structurally fixed and is not an additional free boundary.

End-to-end engineering calls use the committed binary baseline, default starts,
unchanged production settings and actual receipt construction/certificate.
No mocked eligibility, manual receipts, archived p or test-only path may enable
inference. Compare estimates/LR/df, automatic receipts, eligible p/Holm and
failed-wall/information refusal, with public/export consistency. Zero eligible
contrasts is reported honestly, never declared a usable-feature success.

Measure receipt CPU, total CPU/wall, process peak RSS and incremental peak RSS
without rerunning a fit solely for timing. Instrument fit and receipt phases in
the same engineering call. Target Render: 0.5 CPU and 512 MB RAM.

| Engineering limit | 3PL | 4PL |
|---|---:|---:|
| Incremental receipt CPU, hard ceiling | 5 seconds | 45 seconds |
| Total call wall, hard ceiling | 65 seconds | 600 seconds |
| Preferred receipt/fit CPU ratio | <=20% | <=20% |
| Incremental peak RSS, hard ceiling | 96 MiB | 96 MiB |
| Total process peak RSS, hard ceiling | 400 MiB | 400 MiB |

These are engineering limits, not scientific thresholds. Report the preferred
20% target separately from the hard ceilings. Measure host allocation and do
not present unrestricted ASUS timings as validation of a 0.5-CPU deployment.
No scientific calculation, coordinate, information direction, stability check
or gate may be weakened to meet these limits. A budget failure blocks progress
or refuses an incomplete receipt; it cannot produce a partial/fallback p.

The earlier Uniform audit measured fit-path CPU 16.109375s (3PL) and
217.78125s (4PL), wall 47.0005583s and 445.140914s. These remain historical
engineering context, not substitutes for V2 or Render measurements.

Stop before implementation if physical-score reconciliation, profiling
dimensions, numerical-floor avoidance, source-bound CI assurance or practical
budget feasibility cannot be established. Do not repair a failed gate by
changing thresholds, estimates, seeds, old evidence or the registered estimand.

## 8. Executed Phase 0: Outcome A, all 28 original vectors recovered

No fits, draws, optimization or new data were used. Existing validation-only
objectives/scores were evaluated at recovered archived points.

### Safe sources and provenance

| Source checked | Exact identity | Result |
|---|---|---|
| Parent and recovery Git trees | parent b8b1f7d3d2c8d4a9bb62c3afa1dd5e169930e6ad; V4 b641c5264e702d28af883d596f9f6a57c57e1e4f; V5 3053623b698601281e8b3dce094aafdf8b0eb961 | No tracked original V3 GH201 vector file; V5 contains its four distinct frozen reference points |
| Original V3 run | 50538772033, attempt 1; job 155941587183, recovery (4PL) | Complete V3ARCHIVE payload recovered from retained job log |
| Original head/source | 24f6ecbf047a0a9dd68f86ec7997f8b3ba462c1e | Exact run head, research/dif-joint-multigroup |
| Actual checked-out CI merge | 9883aec7dce3b816b5eb46b434d2669114beb27a | Source identity read directly from original job log |
| V4 runs | 50650547174 / 7d27e4820c79339dfd100ce07cb93fcdcb6ba5d9; 50651608154 / 779eae771791cad9385e6fd05caef3daf261c4a6 | Recovery history checked; not substitutes for original coefficients |
| Frozen V5 references | run 50654198786, 8164fcd335c19338a91cc707ca6b8c84ec05bd79 | Original four reference points 77,80,93,102 retained |
| V5/V6 recovery | 50654971034 / 54b54c45d4d687d978217c1e32fc235858cf2fdb; 50658990246 / 708843727e6d9d0328b47c6b1380848a65e3ef63 | Reconciliation/manifests checked; later R candidates are not original Python vectors |
| Downloadable workflow artifacts | V3 and all five listed V4/V5/V6 runs | Artifact lists empty; no ZIP artifact ID is invented for the log archive |
| Local immutable outputs/source copies | workspace validation-output and retained tool copies | No standalone original GH201 JSON found; no files changed |
| Source-bound local Git archive | tools/pr305-590e856.tar.gz, SHA256 d75ce04763fb488a48a29fd2cfb7a0652af52c6ecb358e4ed9f6f10c0fc238d2 | 4,177 members inspected without extraction; baseline manifest present, original generated GH201 output absent |
| Baseline and referenced manifests | BASELINE_MANIFEST.json SHA256 e87d0817ac28e3d5c358b18e4663036613b86778791cca9371292f950a6e1cae | Baseline GH61 coefficients explicitly excluded as GH201 substitutes |

The original run asserts Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1,
mirt 1.2.0 and pandas 3.1.2 before fitting. The recovered member contains 32
unique row IDs 76..107, each quadpts=201, with recorded convergence, native
logLik, parameter count, iterations and full native Python coefficients.
Model/scope/equality maps and family membership were checked against the
source-bound fit roster and original LR table, including stored dimensions.
Every coefficient is from the original member, never rounded-table recovery.

Integrity chain (SHA256):
- decoded V3ARCHIVE gzip bytes (58,905 bytes):
  b0f0cbda6d7913f156631ceaa8f7764d349ee00e99e001f85e620227b74fa86e
- decompressed tar (358,400 bytes):
  ad699f22e81294bc4493ea4637850efd9f792673e7507357ccdcac688035bcb3
- original member out/python_v3_4pl_201.json (121,258 bytes):
  f1d6bf31bf367773a1cc059ee17b29abd51ead68e2e985fd1e822538d7ed4480
- original out/v3_4PL_rows.csv:
  84400928a81ef7d46d16381da8a5c3efbe2cd70fd3840eed93c5aa646cedb69c
- original out/v3_4PL_lr.csv:
  6f6802de8de8f7be085b2fe79a9c15a080c63a4a10c4853e5dfe8f5015bb9fc1

Gzip CRC/length and every tar header checksum passed. The original row table
is byte-identical to the committed table after excluding trailing whitespace;
the committed table has one additional final blank line. No historical file
was normalized, replaced or repaired. The retained V3 RUN.md statement about
a truncated archive remains untouched: the complete API job-log payload is
now independently recovered, superseding availability only, not any status.

Source Git blob references at the original checked-out merge:
- v3_python_4pl.py: 44bd8cdfeca68998120420d283b52013f1915801
- v3_run.py: 7aaec959163f7c24e5459840fae5fc3246797c7c
- PROTOCOL.json: 13af355f55de0dc2042a509478327ded16ec3a36
- BASELINE_MANIFEST.json: 50925c70a5a6a1e87c1d6100c7d241bea1a810c8

### Executed reconciliation (not new recovery fits)

All 32 original GH201 records reproduce native logLik to 3.637978807091713e-12,
native physical KKT to 1.332267417791951e-16/person, common physical
KKT to 9.103825413794495e-17/person and common logLik to
1.8189894035458565e-12. All 24 original recorded LRs reconcile to
3.637978807091713e-12. The 28 additional rows' old-scope common information
was re-evaluated: maximum lambda difference
2.4738655568512513e-11; maximum relative
condition difference 1.7469765995792906e-9.
This is reconciliation of existing inactive-face information, not a claim
that it is the new full residual information.

3PL: all 32 native/common KKT records reconcile (maximum differences
6.67e-17/8.89e-17 per person); maximum common-logLik difference 1.82e-12.
Row 44 common inactive-face lambda/condition differences are 2.44e-12 and
9.30e-8. The four V5 4PL references separately reconcile on their recorded
python201/common objectives to <8.9e-18/person KKT and <=1.82e-12 native logLik.

### Exact prospective historical regression scope

| Model/source | Count | Row IDs |
|---|---:|---|
| Verified 3PL baseline points with V4 summaries | 32 | 44..75 |
| Verified frozen V5 4PL reference points | 4 | 77,80,93,102 |
| Additionally recovered original V3 4PL GH201 points | 28 | 76,78..79,81..92,94..101,103..107 |
| Historical vector unavailable within the requested scope | 0 | none |

Verified retained source hashes (SHA256):
- baseline/python_coefficients.json, 3PL rows 44..75:
  c72a2beeff27b62f8018eabdc492be9407f4e75810eb7a96e8c7bba038c5bb2b
- recovery_v5/reference/reference.json, rows 77,80,93,102:
  b1cc031791c3f41c54dabcdb4305e10cfa426c19e24882e6dc911816732c9dd8
- recovery_v5/reference/REFERENCE_MANIFEST.json:
  d5c256bd5300aa7679ca16de1f2c46a1141c2eb2bfdb9fca99f1f5d74589a390
- baseline/data_binary.csv:
  34e5d2a75906dbe5078af3f7481b60aeba3d3bc912cc4959f0ef70e042fa56cb

Thus 64 historical reference points enter the V2 regression scope: 32 3PL and
32 4PL. Do not replace the four frozen V5 references with their earlier V3
counterparts. The recovered member also retains those four earlier records
for provenance only; their availability does not change their superseded role.
All 699 statuses and the 3PL 10/9, 4PL 6/4 arithmetic anchors remain unchanged.

The source member, original run/job/head/checkout identities and the following
28 vector hashes must enter the prospective V2 regression-source manifest.
Any parity certificate remains CI-generated only after implementation/tests.
After protocol-only commit approval, retain the source member byte-for-byte
under a new V2-only path; never add it into or overwrite frozen V3/V6 paths.

### Per-vector identity and physical ordering

Vector hash codec: SHA256 of UTF-8 compact JSON physical slot-order array,
one NUL byte, then the original native values as little-endian float64.
Visit groups in scope order. Within each group visit items in item order and
fields a,b,c,u, appending each unique shared/group-specific slot only on its
first occurrence. After each non-reference group's items append mu and
sd=sqrt(var). Slot labels remain the scope labels; the source JSON stores the
first scope group as reference. Reference mu=0/sd=1 and 3PL fixed u are model
constants. Here c denotes physical g; scope R below denotes reference.
The original source JSON remains authoritative. The legacy evaluator's
a,b -> a,d=-ab -> b roundtrip changes some b by <=2.220446049250313e-16;
vector hashes preserve the original b, not the roundtripped value.

| Row | Scope | Families using fit | Free a / b | Dimension | Physical vector SHA256 |
|---:|---|---|---|---:|---|
| 76 | R/F0/F1 | Nonuniform, Omnibus | M3,M7 / M3,M7 | 60 | `0d612da03b19c399ae0735f5241a337ca8eb9657da29137cb2653a4161cf35a2` |
| 78 | R/F0/F1 | Omnibus | M3 / M3 | 56 | `bc7038e636ba6ebaaf04c32ea9d67b93ae2200cc63183adba48b8f536303a0bc` |
| 79 | R/F0/F1 | Uniform | none / M3,M7 | 56 | `d44ad276768c49bf21553fa355ae28cb54154242d74b5017196db4e3740584e6` |
| 81 | R/F0/F1 | Uniform | none / M3 | 54 | `abbe6852e992d52348f8ceb141380ddb5b07157f1a56e80e091d4a38d7bd4613` |
| 82 | R/F0/F1 | Nonuniform | M7 / M3,M7 | 58 | `362930822eb046c4d1995b73192861e96d1872bb117f4cc7680537ce9b21333e` |
| 83 | R/F0/F1 | Nonuniform | M3 / M3,M7 | 58 | `4e142c1f5a193ea3fdb387f50281be20822f4315c1a480769fa16aa6b70d18ff` |
| 84 | R/F0 | Nonuniform, Omnibus | M3,M7 / M3,M7 | 54 | `06aec2a9c19a782fb9328bcb8a411828152b50be8a2cda61d92dfdb517182b52` |
| 85 | R/F0 | Omnibus | M7 / M7 | 52 | `d383b404fec85ee725685043d1ee32b4623b9cb82e7a2786215fbffec0f65588` |
| 86 | R/F0 | Omnibus | M3 / M3 | 52 | `9ca67e2555e85165697d3ada7d71ee48dd788307924f198849c9d136121a1a96` |
| 87 | R/F0 | Uniform | none / M3,M7 | 52 | `bdd64c76c6306be5f3bbb1fd03054c2dfe3d1d46ef6f1c0de1cb91d4a74c6802` |
| 88 | R/F0 | Uniform | none / M7 | 51 | `b3f4b6474a1d0f23c11c719654bbeaada97570be3bb9b07db3b3034ae1992fc1` |
| 89 | R/F0 | Uniform | none / M3 | 51 | `dec82dc0e96693665d601c4e80887886d9c408f91c937b2a20822cfe144896b4` |
| 90 | R/F0 | Nonuniform | M7 / M3,M7 | 53 | `3038bc1f18b7c1bb77e4610af375193f4c65d03023871595ab23eccc3e91a28c` |
| 91 | R/F0 | Nonuniform | M3 / M3,M7 | 53 | `56e0f74fcf163ca0ed0f9355087163e26232ea3ba22687ef47f5b9125de8f191` |
| 92 | R/F1 | Nonuniform, Omnibus | M3,M7 / M3,M7 | 54 | `bf8a7a59388b51938c4cb15fe5c75f13d68655a9531dd0584c81b67a1fc7f812` |
| 94 | R/F1 | Omnibus | M3 / M3 | 52 | `2c9a5f71eeba0b0d105d4d127047c7d3eb49822a05b89edf174b8b1ca3927f86` |
| 95 | R/F1 | Uniform | none / M3,M7 | 52 | `42ffc3136e483b5f096d1e908ff0287d9e8da4e717b7e650e344a057f6d0910c` |
| 96 | R/F1 | Uniform | none / M7 | 51 | `dfa43b38cab3d30687707225fe1be82d2354be0724efcabdec1e3c764322d1b6` |
| 97 | R/F1 | Uniform | none / M3 | 51 | `d4c945272605634096f7461449da1f9dae51ce7d4683f63c637525f8e3b71275` |
| 98 | R/F1 | Nonuniform | M7 / M3,M7 | 53 | `9131ccaa443260cd0d390485bac7caead5b106a49260fae0f2dce773dc49e144` |
| 99 | R/F1 | Nonuniform | M3 / M3,M7 | 53 | `b29824cceaabb213d25f9138c830c4d8b48f57b4a1e4c6ca36ee47fd808de778` |
| 100 | F0/F1 | Nonuniform, Omnibus | M3,M7 / M3,M7 | 54 | `9bba8f98a2e646257caf58cc69b55588102b9e6036653befa5307be1c6d3a62c` |
| 101 | F0/F1 | Omnibus | M7 / M7 | 52 | `8cefdaaf5f532a3213b060d48b40f185c8a4ad85a1cc9031c8d9efe3c421c396` |
| 103 | F0/F1 | Uniform | none / M3,M7 | 52 | `3c08d581771265d773545ae2901b483fe0c42406566cdd3689489bd5639f0806` |
| 104 | F0/F1 | Uniform | none / M7 | 51 | `39d4865ab39aeb62dd060a97e79bafe99ccc02315a42d3550e7d26f1608dd9b8` |
| 105 | F0/F1 | Uniform | none / M3 | 51 | `635c0e80a92bc898aa412fab21903d958899619c956dbb628d9284315405cc0e` |
| 106 | F0/F1 | Nonuniform | M7 / M3,M7 | 53 | `5d8e807136a57900a1fe4d412c80cfbeae59e77786539e07a1e0a5c69fc4c4dd` |
| 107 | F0/F1 | Nonuniform | M3 / M3,M7 | 53 | `ac967c052f29c28a661e40f75020e270623b0691c29e3c0f8bbfc1f387405830` |

The omnibus profiling map was established without fitting: 3PL H1 rank 48,
d+m=16, phi=32; 4PL H1 rank 60, d+m=28, phi=32. Both checked embeddings
reproduce H0 logLik exactly. Dimension/rank does not establish positive
information.

CURRENT STATE: Phase 0 is complete, Outcome A. The former availability blocker
is resolved by direct original-byte recovery. The engineering budget is now
specified in section 7. Implementation still awaits review of this diff and
explicit one-time protocol-only commit permission, followed by a successful
commit. No producer, parity manifest or V2 end-to-end result exists yet.

## 9. Commit order and review

1. This V2 protocol only.
2. Immutable schema/binding and deterministic negative tests.
3. Ported physical likelihood/analytic score and archive/FD reconciliation.
4. Full information, H0 embedding and residual profiling.
5. CI parity workflow and source-bound manifest (CI-generated only).
6. Executed production/export tests, measured costs and detailed guide;
   certificate-only resealing if the final source changed.

Open a draft stacked PR against the named parent branch. PR #307 remains
unchanged, draft and unmerged. Do not merge either PR automatically, rewrite
historical records, or add attribution/co-author metadata.
