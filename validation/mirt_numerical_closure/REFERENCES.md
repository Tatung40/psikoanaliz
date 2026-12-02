# Verified scientific and implementation references
Reused verified bibliography; citations do not themselves certify these fixtures.
- Chalmers,R.P.(2012). mirt: A multidimensional item response theory package for the R environment. JSS48(6),1–29. https://doi.org/10.18637/jss.v048.i06
- Muraki,E.(1992). A generalized partial credit model. Applied Psychological Measurement16,159–176. https://doi.org/10.1177/014662169201600206
- Reckase,M.D.(2009). Multidimensional Item Response Theory. Springer. https://doi.org/10.1007/978-0-387-89976-3
Actual versioned implementation inspected:
- Python mirt1.2.0 cumulative adjacent logits/probabilities and floored generic likelihood: https://github.com/Cameron-Lyons/mirt/blob/v1.2.0/src/mirt/models/polytomous.py and https://github.com/Cameron-Lyons/mirt/blob/v1.2.0/src/mirt/models/base.py
- Native EAP posterior integration: https://github.com/Cameron-Lyons/mirt/blob/v1.2.0/src/mirt/scoring/eap.py
- Rmirt1.48 nominal defaults/freeak and native derivatives: https://github.com/cran/mirt/blob/1.48/R/06-LoadPars.R ; https://github.com/cran/mirt/blob/1.48/R/02b-item_methods.R ; https://github.com/cran/mirt/blob/1.48/src/dpars.cpp
- R native Ramsay interface/implementation and optimizer guards: https://github.com/cran/mirt/blob/1.48/R/mirt.R ; https://github.com/cran/mirt/blob/1.48/R/EMstep.group.R ; https://github.com/cran/mirt/blob/1.48/R/utils.R
Runtime package versions, actual numerical gates and limits are archived in EVIDENCE.json. Mathematical identity or a citation is not inferential certification.
