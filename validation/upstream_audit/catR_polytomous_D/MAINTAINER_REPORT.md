Subject: catR 3.16/3.17: PCM/GPCM derivatives omit the metric constant D

Dear Prof. Magis,

We believe there is an inconsistency in Pi() for the PCM and GPCM models (and, by the same construction, probably RSM; that model was not tested). The probabilities are computed with D, through dj += a * D * (th - b), but the derivative weights are v = a * t (GPCM) or v = t (PCM) instead of D * a * t (or D * t).

When D != 1, dPi is therefore 1/D times the derivative of the returned probabilities, and Ii() is 1/D^2 of the closed form D^2 a^2 Var(K). For example:

  it <- rbind(c(1.1, -0.6, 0.4, 1.1))
  Ii(0.37, it, model = "GPCM", D = 1.7)$Ii   # 0.717221; closed form 2.072768

With D = 1 the results are exact.

In a three-item GPCM example at D = 1.7:
- the ML estimate is unchanged, but its SE is 0.691 instead of 0.406;
- the BM estimate is 0.1657 instead of 0.1822, with SE 0.569 instead of 0.377.

We did not test WL, EAP, KL, the stopping rules or RSM, MGRM and MPCM. Our analysis suggests that EAP and MFI item ranking are unaffected.

The help pages also say that D is "ignored if model is not NULL", while Pi() applies D to these probabilities. A fix would be either to include D in v, or to drop D from the polytomous probabilities as the documentation describes.

This analysis was prepared with AI assistance (Claude, Anthropic) and verified by executing R code; the scripts are available on request.

Kind regards,
