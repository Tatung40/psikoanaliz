# Phase 3: independent 16-profile matrix

PASS denotes only the registered fixture-specific numerical outputs. It is not model-wide or inferential certification. Ten historical accepted reports were checked against their actual workflow head SHAs, recorded convergence/criteria and the input hashes verified in this audit; their original workflow artifacts are no longer listed. Two previously unarchived Python caches were necessarily reconstructed once and then frozen. Four original failed decisions remain withheld.

| Model | Dimensions | Structure | Asymptotes | Domain | R converged | Python convergence (reported/reconstructed) | Max parameter Δ | Max probability Δ | Common LL Δ | Decision |
|---|---:|---|---|---|---|---|---:|---:|---:|---|
| 3PL | 2 | between | fixed | sabit | true | true | 2.809e-5 | 1.846e-6 | 9.459e-10 | PASS — tarihsel sayısal |
| 3PL | 2 | within | fixed | sabit | true | true | 1.140e-4 | 6.892e-6 | 3.528e-9 | PASS — tarihsel sayısal |
| 3PL | 3 | between | fixed | sabit | true | true | 2.695e-5 | 1.825e-6 | 1.207e-9 | PASS — tarihsel sayısal |
| 3PL | 3 | within | fixed | sabit | true | true | 3.639e-5 | 1.781e-6 | 1.572e-9 | PASS — tarihsel sayısal |
| 3PL | 2 | between | c free | dar | true | true | 3.428e-4 | 3.049e-5 | 2.732e-8 | PASS — tarihsel sayısal |
| 3PL | 2 | within | c free | geniş | true | true | 1.680e-4 | 3.132e-5 | 1.974e-8 | PASS — cache doğrulandı |
| 3PL | 3 | between | c free | geniş | true | true | 1.110e-4 | 2.212e-5 | 4.673e-9 | PASS — cache doğrulandı |
| 3PL | 3 | within | c free | geniş | false | true | 2.135e-2 | 8.768e-4 | 1.965e-6 | FAIL — WITHHELD |
| 4PL | 2 | between | fixed | sabit | true | true | 2.170e-4 | 9.226e-6 | 2.423e-9 | PASS — tarihsel sayısal |
| 4PL | 2 | within | fixed | sabit | true | true | 1.611e-4 | 5.459e-6 | 8.868e-10 | PASS — tarihsel sayısal |
| 4PL | 3 | between | fixed | sabit | true | true | 7.491e-5 | 4.024e-6 | 2.023e-9 | PASS — tarihsel sayısal |
| 4PL | 3 | within | fixed | sabit | true | true | 5.186e-5 | 2.801e-6 | 1.941e-9 | PASS — tarihsel sayısal |
| 4PL | 2 | between | c/u free | dar | true | true | 1.569e-4 | 1.443e-5 | 7.457e-9 | PASS — tarihsel sayısal |
| 4PL | 2 | within | c/u free | geniş | true | true | 1.642e-3 | 3.652e-4 | 4.596e-7 | FAIL — WITHHELD |
| 4PL | 3 | between | c/u free | geniş | true | true | 1.731e-3 | 5.399e-5 | 5.569e-8 | FAIL — WITHHELD |
| 4PL | 3 | within | c/u free | geniş | false | true | 2.861e-3 | 2.265e-4 | 5.763e-8 | FAIL — WITHHELD |

- Fixed 3PL: c=.2, u=1. Fixed 4PL: c=.2, u=.95.
- Dar/tight: c∈[0,.5], u∈[.5,1]; the accepted free-4PL 2D between case is restricted to these original bounds and its recorded high-precision profile.
- Geniş/widened: c∈[0,.999], u∈[.001,1]; these are not the full physical [0,1] domain and do not themselves enforce c<u. All three widened joint-free 4PL profiles are unsupported by the box-only optimizer and fail closed before fitting.
- Two reconstructed 3PL results use original starts/data/GH15/tolerances; the 3D between reconstruction parameter gap is 1.11046e-4, whereas the original unavailable Python fit was reported as 2.50234e-5. Both are below the unchanged .001 numerical gate; original reports are unchanged.
- EAP/posterior SD comparisons use the common-grid posterior derived from actual R item probabilities/prior, not a new native R fscores execution or person-coverage certificate.
- TIF and full posterior covariance remain measured/unvalidated. MAP, item SE/CI/p and unsupported LR inference remain withheld. No UI scope promotion.

Failed-profile Python convergence/gaps above are the original reported values; their raw Python vectors were unavailable and were not refitted. Independently verified R results and unsupported-domain gates suffice to retain withholding. No raw replay of those Python fits is claimed.
