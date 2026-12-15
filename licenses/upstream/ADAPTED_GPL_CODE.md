# GPL-licensed upstream material in files shipped by this project
The reproducible ZIP export ships every `core/*.py` file (core/reproducible.py `bundle()`), and the container image ships them too. Three of those files contain material adapted from GPL-licensed R packages. The upstream licences continue to govern that material, and the upstream copyright holders keep all their rights. This notice does not license the project's own code.

| File | Upstream (version, authors) | Upstream licence | Relation |
|---|---|---|---|
| core/equating_ctt.py (`equip_freq`, `circle_arc`) | equate 2.0.9: Anthony Albano | GPL-3 (version 3 only) | Translated from `equip` (R/equipercentile.R) and `circlearc` (R/circlearc.R) |
| core/equating_kernel.py | kequate 1.6.4: Björn Andersson, Kenny Bränberg, Marie Wiberg | GPL-2 \| GPL-3 | Non-literal adaptation of R/kernel.R |
| core/irt_itemfit.py | mirt 1.48: Phil Chalmers and contributors | GPL (>= 3) | S-X² logic adapted via an AI-written reference prototype |

The GNU GPL version 3 text is in `GPL-3.0.txt` in this folder. Sources: https://cran.r-project.org/package=equate, https://cran.r-project.org/package=kequate, https://cran.r-project.org/package=mirt. Evidence: licenses/EQUATING_PORT_PROVENANCE.md and licenses/IRT_ITEMFIT_PROVENANCE.md in the project repository. No ETS-copyrighted code (equate R/linear.R standard-error helpers based on Zu 2012) is present: core/equating_ctt.py implements no equating standard errors (grep for dlin/ds/dcl/dp/omeg/SE: no match).
