# Provenance of the two "ported" equating modules (facts; legal characterization reserved)

Upstream sources were checked at these exact versions (cran mirrors):
- **equate 2.0.9**: github.com/cran/equate tag 2.0.9. DESCRIPTION gives `License: GPL-3`, `Author: Anthony Albano [aut, cre]`, published 2026-02-24. The relevant R files carry no separate copyright header; `R/linear.R` says its standard-error helpers are "based on code by Zu (2012), copyright Educational Testing Service".
- **kequate 1.6.4**: github.com/cran/kequate tag 1.6.4. DESCRIPTION gives `License: GPL-2 | GPL-3` and authors Björn Andersson, Kenny Bränberg and Marie Wiberg (date 2022-04-11). `R/kernel.R` has no separate copyright header.

| Project code (first added) | Upstream function | Observation | Classification |
|---|---|---|---|
| `core/equating_ctt.py::equip_freq` (#216, 2026-11-28) | equate 2.0.9 `R/equipercentile.R::equip` | The algorithm steps appear in the same order with the same identifiers: `prank`, `fy`, `yx`, `yscale`, `sn`, `xnone`/`xone` → `none`/`one`, `xbot`/`xtop` → `bot`/`top`, `yu`, `round(…, 10)`. The zero-frequency averaging branch has the same structure. | **Code adaptation (translation of R source).** Not an independent reimplementation from the published method. |
| `core/equating_ctt.py::circle_arc` (#216) | equate 2.0.9 `R/circlearc.R::circlearc`, simple = TRUE path | Same variable names (`xp`, `yp`, `slope`, `intercept`) and the same closed-form centre expression for `cy`, term for term. | **Code adaptation (translation of R source).** |
| `core/equating_ctt.py` (other functions) | equate conventions (e.g. `sd.freqtab`, general-linear mean, `cb`) | Comments cite equate conventions. Function bodies were not compared line by line. | Not determined |
| `core/equating_kernel.py` (#218, 2026-11-29) | kequate 1.6.4 `R/kernel.R` (smoothed = FALSE paths, bandwidth selection, PEN1) | The module states "ported from R kequate 1.6.4". The 34 shared identifiers are mostly option and argument names (KPEN, bunif, slog, bandwidth.select, eqYx). The function decomposition differs, and a line-level comparison was not completed. | **Declared port; derivation from source plausible, not excluded.** Treat as an adaptation until a function-by-function comparison or the author's account shows otherwise. |

Consequences, if the code is adapted (for legal review):
- The adapted parts are likely derivative works under GPL-3 (equate) and GPL-2 or GPL-3 (kequate).
- Conveying them requires GPL terms for those files and for any work they are combined with.
- Labelling them MIT would not be correct.

Remediation options are in OWNER_LICENSE_DECISIONS.md D4: GPL terms, permission from the authors, or a clean-room reimplementation validated prospectively. The code is unchanged, and no scientific status or threshold changed.
