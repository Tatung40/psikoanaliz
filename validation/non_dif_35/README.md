# Non-DIF validation on the unmerged release branch

This draft depends on #319 at c81ec1e4304fae975b91d2b91ee7c3bf52eeb54b.
The audit baseline e1e4fbf is historical. [baseline.json](baseline.json)
lists each exact h699 ID, cell and existing status, the protocol and fixture
hashes, and the protected blobs on this parent. All 699 records stand.
No UI, export, calibration API, inference or release change.

## How to inspect

Read [PROTOCOL.md](PROTOCOL.md), [INCREMENTS.md](INCREMENTS.md),
[SAMPLING.md](SAMPLING.md) and [RETAINED.md](RETAINED.md) in order.
Source history for the numerical work is as follows.

| Commit | Role |
|---|---|
| d37736b8 | Before data, scopes, acceptance and budget |
| d28e8dd9 | A executable, including original increment |
| cf21c4ee | B and C incremental arithmetic, prospective only |
| 87121310, feca6bbd | C count screen and pre-generation Decimal fix |
| 0dd4582a | Separately authorized deterministic retained-point comparison |

Use [summary.json](summary.json) for all gaps, failures, time and memory.
The verifier reads the archive without making any random draws or fits.

```sh
python -m pytest -q tests/test_non_dif_35.py tests/test_master_inventory_guards.py tests/test_non_dif_irt_closure.py
```

In Python use `validation.non_dif_35.archive.read(path)` with a Path to
a record under records/. It verifies each SHA-256 and returns a dictionary
of file bytes. The JSON stores gzip/base64 for byte streams and packs
separate one and missing indicators for response CSVs. Log home paths
are redacted with the pre-redaction digest retained. Every case includes
its resource reservations as settled .cost records. An absent fit result
after timeout means no admissible estimate. Never resume by invoking this
screen on an empty ledger.

## Interpretation

Every number is for the specified fixture or single parity dataset only.
The native path uses unmodified Python mirt EM, then the validation-only
full physical Newton correction. Both tails are evaluated directly.
The fixed-point R mirt check never supplies independent convergence.
Independent calibration uses cold R SLSQP followed by gated Newton on
the same physical objective. MAP uses the normalized Python priors.
The Oakes transformation includes score times second coordinate derivatives
and the physical prior curvature. No ordinary covariance at a face.
No proof of a global maximum or of inferential validity.

The only original A comparison passing all numerical gates was 3PL ML.
LL was −22596.2901796382. The two starts differed by 1.42e−14.
The 88-digit masked check had maximum relative-to-scale error 1.23e−15
or less. For MAP the independent direct covariance alone was insufficient.
The original 4PL ML negative control stopped at 40 steps. Its reported
eleven active bounds were not reproduced, so that claim remains open.
No independent reference is inferred from missing output.

## Numerical comparison

The two SE columns are maximum absolute gaps versus independent R and
fixed-point mirt Oakes. Last column uses the standardized Oakes covariance.
C numbers in run names index the seven profiles. Profiles 1–5 belong to
stage C1, profiles 6–7 to C2.

| Case | max parameter gap | objective gap | SE direct | SE Oakes | covariance |
|---|---:|---:|---:|---:|---:|
| A 3PL ML | 4.85e-13 | 2.55e-11 | 1.02e-10 | 5.38e-9 | 6.76e-9 |
| A 3PL MAP tight only | 1.77e-13 | 2.78e-11 | 3.67e-11 | unavailable | unavailable |
| 1 ML complete | 6.54e-7 | 0 | 9.98e-8 | 5.43e-11 | 9.62e-10 |
| 2 ML masked | 6.98e-12 | 4.37e-11 | 3.88e-11 | 4.91e-10 | 3.90e-9 |
| 3 X | 1.93e-11 | 4.37e-11 | 6.44e-11 | 2.61e-10 | 1.74e-9 |
| 3 Y | 2.66e-8 | 2.91e-11 | 5.63e-9 | 3.65e-10 | 2.95e-9 |
| 4 MAP complete | 3.64e-8 | 3.23e-10 | 8.20e-9 | 5.56e-11 | 1.13e-9 |

Independent R used 4.6.1, mirt 1.48 and nloptr 2.2.1. The Windows
equateIRT 2.5.2 and statmod 1.5.3 binaries were built under R 4.6.2
and loaded into 4.6.1. SHA-256 for their CRAN archives in the same order

```
035efa94ab08ffac6adad46ca9c6c49b36548b5ac9fc78631640130199ceb471
9920a9d39e9faf558ada16774fb3cc45d62bb5e30c0b1a333910a40c6373f68b
```

## Disposition for all 35 candidates

Prefixes refer to the full, unique keys in baseline.json.
Numeric agreement in a parity dataset does not qualify an interval.

| Stage | ID prefixes | Outcome |
|---|---|---|
| A | ab8c44 6da8bf 25952c | 3PL ML agreement, already limited evidence |
| A | 270abe 6ffe06 c672e5 | 3PL MAP loose reached 40 steps. Tight Oakes information could not be inverted |
| A | 647f69 94a6d4 95d7b2 66a042 | 4PL MAP both starts reached 40 steps |
| B | cad188 732125 cc3b5b e5b139 | T2 ML masked native timeout, 479.078125 CPU-s of 480. No R comparison |
| C1 | b5bcf8 bde432 304054 | 3PL ML complete parity only |
| C1 | a614c6 f7f778 7b2162 | 3PL ML masked parity only |
| C1 | 2f2e86 0733b7 | Both forms and both link comparisons passed. No ellipse coverage claim |
| C1 | d8d4e8 9fa38b | 3PL MAP complete b and c parity only |
| C1 | 0a6d90 0027ce 3b42af | Masked MAP independent R score/N 1.3531e-9 exceeds 1e-9. Next step failed objective monotonicity |
| C2 | eacac7 e37f68 978443 cc6736 | Complete native timeout at 119.0625 CPU-s of 120 |
| C2 | c96f23 2f985a c76e72 e374b0 | Masked native timeout at 119.046875 CPU-s of 120 |

The timeout guard initiates termination one CPU-second before the cap.
No replacement or alternate-start rescue. Both 4PL MAP Oakes comparisons
remain untested here. This cannot resolve earlier reports of excessive
covariance gaps. There is no identified upstream defect.

For the retained forms the initial input path error is archived separately
from the authorized verification. Both comparisons use all eight anchors
and full within-form ML covariance. Across Haebara and Stocking–Lord,
max point discrepancy was 2.58e-8, max SE discrepancy 1.94e-10,
max standardized covariance discrepancy 1.50e-8. The equateIRT API does
not retain the optimizer code. Stationarity was checked independently.
The permission covers no inference or estimator rerun.

Across all eight C forms the largest independent R atom discrepancy was
2.09e-17 or less. On six completed native forms, reversed expanded
versus counted maximum absolute differences were 5.33e-11 in objective,
6.64e-12 in score, 2.00e-14 in SE and 3.96e-14 in endpoints. All checked
Wald membership decisions agreed. These are same-estimate diagnostics.
Native starts and stopping use the original rows restored exactly from
counts and inverse indices. Independent optimizer invariance across
permutations and failure paths remains unverified.

Charged 987.046875 CPU-s including R and failures. Peak observed process
RSS 315.504 MiB. The 3600 CPU-s limit left 2612.953125. Even the cheapest
completed profile projects to 21213.75 CPU-s under the frozen admission
rule. This uses the end-to-end native process including generation, imports,
serialization and diagnostics. EM-only CPU is not the admission metric.
Projections for timed-out profiles are incomplete. No confirmation-start
commit or coverage draws. No claim about a redesigned persistent runner.
Zero original promotions, zero qualified scopes. Further work requires
separate authorization.
