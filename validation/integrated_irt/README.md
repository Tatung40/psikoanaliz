# Integrated IRT closure

Base [#321](https://github.com/Tatung40/psikoanaliz/pull/321) at 84a18f365d719912415fc2161e1972a1c993e1fb. See [protocol](PROTOCOL.md), [measurements and failures](RESULTS.json), [original IDs](IDS.md) and [B5 amendment](B5_AMENDMENT.md). No new qualified scope or change to any of the 699 decisions.

| Work | Result | Limits |
|---|---|---|
| B3 | Workbook and CSV text including headers and identifiers escaped on copies. Numeric types preserved. Word shows the first 80 with notice. | Source and replay retain raw identifiers. |
| B1 | New incomplete-response shapes for common-slope 1PL ML, 2PL ML, 3PL and 4PL MAP. Ignorable missingness assumed. | Exact advanced settings 500, 0.0001, 61 nodes. Historical shapes still require their own settings and evidence. Fixed 1PL MAP failed independent optimizer termination. No partial 4PL ML, new 3PL ML, common MAP, 2PL MAP, free-variance Rasch, bound SE or interval. |
| B5 | Analytic observed information and full covariance. Original partial MAP 3PL also verifies both legacy score and Hessian stencils by posterior reweighting. | Other registered routes unchanged. Failed checks refuse. |
| B4 | Only ML/MAP stationarity refusals with a unique interior maximum. On the steep-item probe 8 ML and 27 MAP recovered. All other rows unchanged. | ML expected-information SE and MAP inverse-curvature SD remain distinct. Max R root differences 3.62e-10 and 9.34e-10. The handoff's six-row example had no supplied steep-item matrix. |
| B2 | Opt-in complete 2PL ML, 3PL/4PL MAP. Distinct joint Newton solver, unchanged prior and physical scale, point-bound estimates, covariance and EAP. | No borrowing intervals, comparison pools, or fit tests. Local optimum only. |
| B6 | Two full ML packets with matching order, nine common items, X=700 and Y=500, explicit independence. Haebara and Stocking–Lord. | 900/700 source unavailable. No region. D=1 GH30. Native kernel untouched. |
| U1 | Chain rule and direct independent moment reconstruction reproduce the pinned 1.48 M2 defect with 2PL control. | Fixed evaluation only. No upstream or latest-version claim. |

The five supplied scratch checks reproduced. For the stricter independent check the first R summarizer shadowed its dimension with the metadata variable **after** storing the nine code-zero, positive-information optima and full matrices. The initial errors are retained. Only reporting and same-point checks were completed from these saved points, without optimizing again. The tenth profile (fixed 1PL MAP) had nonzero optimizer termination, even though the supplied script reached a small refined score. No production extension. The unspecified additional historical masks were not synthesized.

Across nine accepted profiles, maximum absolute physical difference 3.350e-8, log likelihood 8.632e-8, full objective 9.095e-13, relative SD 8.185e-8, standardized covariance 1.637e-7. Fixed-item mirt EAP and posterior SD within 8.22e-15. Independent equateIRT link coefficients within 5.04e-10 and standardized covariance within 2.16e-9. Both optimizer codes zero. R 4.6.1 reported that equateIRT 2.5.2 was built under 4.6.2. Same-point comparisons do not demonstrate independent estimation or coverage.

## Equal-work benchmark

Windows, one BLAS thread. One fresh process per revision including imports, registered native calibration, information, person refusal, report and DOCX/XLSX/CSV ZIP serialization on identical archived data. CPU 92.859 → 16.125 s (5.76×), information 86.141 → 3.313 s, wall 190.96 → 35.18 s, peak working set 148.27 → 174.86 MiB. Same LL, standardized covariance difference 3.553e-6 or less. Single runs under varying host load. No speed guarantee or extrapolation to coverage campaigns.

## Reproduction

In a fresh working directory, point PYTHONPATH to the checkout. Use Python 3.12.14 with mirt 1.2.0, R 4.6.1 with mirt 1.48, equateIRT 2.5.2 and jsonlite. Set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1. Set D to the absolute path of this folder. These are deterministic numerical checks only. Do not rerun the failed reference.

```sh
tags="c1ML s2ML s3MAP s4MAP b2ML b3MAP b4MAP x2ML y2ML"
python "$D/check.py" $tags
Rscript "$D/reference.R" $tags
python "$D/modes.py"
Rscript "$D/diagnostics.R"
Rscript "$D/link.R"
python "$D/link.py"
python "$D/archive.py"
```

For equal work, run python "$D/benchmark.py" /absolute/output-matrix from each checkout root separately. Preserve the matrices for comparison. The original measured runs used the same external benchmark harness. Existing polytomous coverage failures, blocked RSM scopes and unconfirmed inference remain as recorded in [the preceding study](../poly_recovery/README.md).
