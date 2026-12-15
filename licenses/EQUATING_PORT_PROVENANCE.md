# Provenance of the two "ported" equating modules (facts; legal characterization reserved)

Upstream sources were checked at these exact versions (cran mirrors):
- **equate 2.0.9**: github.com/cran/equate tag 2.0.9. DESCRIPTION gives `License: GPL-3`, `Author: Anthony Albano [aut, cre]`, published 2026-02-24. The relevant R files carry no separate copyright header; `R/linear.R` says its standard-error helpers are "based on code by Zu (2012), copyright Educational Testing Service".
- **kequate 1.6.4**: github.com/cran/kequate tag 1.6.4. DESCRIPTION gives `License: GPL-2 | GPL-3` and authors Björn Andersson, Kenny Bränberg and Marie Wiberg (date 2022-04-11). `R/kernel.R` has no separate copyright header.

| Project code (first added) | Upstream function | Observation | Classification |
|---|---|---|---|
| `core/equating_ctt.py::equip_freq` (#216, 2026-11-28) | equate 2.0.9 `R/equipercentile.R::equip` | The algorithm steps appear in the same order with the same identifiers: `prank`, `fy`, `yx`, `yscale`, `sn`, `xnone`/`xone` → `none`/`one`, `xbot`/`xtop` → `bot`/`top`, `yu`, `round(…, 10)`. The zero-frequency averaging branch has the same structure. | **Code adaptation (translation of R source).** Not an independent reimplementation from the published method. |
| `core/equating_ctt.py::circle_arc` (#216) | equate 2.0.9 `R/circlearc.R::circlearc`, simple = TRUE path | Same variable names (`xp`, `yp`, `slope`, `intercept`) and the same closed-form centre expression for `cy`, term for term. | **Code adaptation (translation of R source).** |
| `core/equating_ctt.py` (other functions) | equate conventions (e.g. `sd.freqtab`, general-linear mean, `cb`) | Comments cite equate conventions. Function bodies were not compared line by line. | Not determined |
| `core/equating_kernel.py` (#218, 2026-11-29) | kequate 1.6.4 `R/kernel.R` | See the function-level comparison below. | **Non-literal adaptation.** The implementation choices and identifiers come from kequate; the code is not a line translation. |

## kequate 1.6.4: function-level comparison (cran/kequate tag 1.6.4, commit 4be8d734)

| Python (`core/equating_kernel.py`) | kequate `R/kernel.R` | Formula | Code-level relation |
|---|---|---|---|
| `_shrink` | `a`, `al`, `au` in `cdf` (l.397-405), `PEN` (l.5155-5163) and `eqinv` | a = sqrt(var/(var+c·h²)), with c = 1, π²slog²/3 or bunif²/3 (von Davier, Holland & Thayer 2004) | Same expressions, factored into one helper |
| `_K`, `_k` | `pnorm`/logistic/`punif` in `cdf`; `dnorm`/logistic density/`dunif` in `PEN` | Textbook kernels | Re-expressed (`norm.cdf`, `expit`, `clip`) |
| `moments` | `bandwidth.select` l.371-372; per-design `varx<-(N/(N-1))*(x^2%*%r-meanx^2)` | Mean and variance with **N/(N−1)**, a kequate convention | Same expression |
| `cdf_at` | `cdf` (l.397-430), double loop | Gaussian-kernel CDF, Rx = (x−a·xj−(1−a)μ)/(a·h) | Vectorized matrix form of the same expression; no loop structure retained |
| `pen` | `PEN` (l.5155-5204), PEN1 part only | PEN1 = Σ(r − f̂)² | Same formula; PEN2 (KPEN > 0) not implemented |
| `bandwidth` | `bandwidth.select` (l.363-395), `bandwidth == "PEN"`, KPEN = 0 | `optimize(PEN, c(0, ulimit), tol = .Machine$double.eps^0.5)`; uniform `ulimit = 1/(2*bunif*(1-0.61803))` | **Same kequate-specific choices**: interval, tolerance and the 0.61803 constant (`fminbound`, xtol = sqrt(eps)) |
| `invert` | `eqinv` (l.683-733), `uniroot(ggg, c(-50, 200), tol = 1e-6)` | Inverse continuized CDF | Different bracket ([min−1000, max+1000]) and tolerance (`brentq`, 1e-14) |
| `kernel_equate` EG/SG/CB | `kequateEG` (l.3388), `kequateSG` (l.4256), `kequateCB` (l.3129) | Defaults slog = 1, bunif = 0.5, wcb = 1/2; SG uses `M<-N`; CB `r<-wcb*r1+(1-wcb)*r2` | **Same defaults and the SG `M<-N` quirk** (comment "kequate uses N for both") |
| `kernel_equate` NEAT_PSE | `kequateNEAT_PSE` (l.3972-3975, 4094-4097) | `(w+(1-w)*(tQ[i]/tP[i]))*P[,i]` and `(1-w+w*(tP[i]/tQ[i]))*Q[,i]` | Same expressions and identifiers (`tP`, `tQ`, `w`), vectorized |
| `kernel_equate` NEAT_CE | `kequateNEAT_CE`, `cdfce`, `eqinvCE` | Chain X→A on P, A→Y on Q | Same composition, different decomposition |

**Finding:** no literal line translation was found. The module does reproduce kequate's non-textbook implementation decisions and identifiers: N/(N−1), the PEN1 search interval and tolerance, the 0.61803 uniform limit, `M<-N` in SG, and the `tP`/`tQ` PSE expressions. That makes it a non-literal adaptation of kequate source, not a reimplementation from the 2004 book alone. Whether this amounts to a derivative work is a legal question; this audit does not decide it. The conservative course is to apply kequate's attribution and GPL-2 | GPL-3 terms (see proposed headers).

## Proposed headers (prepared, NOT applied; owner and legal approval required)
- `licenses/proposed_headers/equating_ctt.py.header`
- `licenses/proposed_headers/equating_kernel.py.header`

Consequences, if the code is adapted (for legal review):
- The adapted parts are likely derivative works under GPL-3 (equate) and GPL-2 or GPL-3 (kequate).
- Conveying them requires GPL terms for those files and for any work they are combined with.
- Labelling them MIT would not be correct.

Remediation options are in OWNER_LICENSE_DECISIONS.md D4: GPL terms, permission from the authors, or a clean-room reimplementation validated prospectively. The code is unchanged, and no scientific status or threshold changed.
