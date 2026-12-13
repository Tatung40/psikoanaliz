Subject: lavaan robust CFI/TLI/RNI revert to ordinary indices when one scaling factor is exactly 1

Dear Prof. Rosseel,

In R/lav_fit_cfi.R (CRAN 0.7-4 and GitHub 5e80114, lines 48, 75 and 123), lav_fit_cfi(), lav_fit_rni() and lav_fit_tli() take the robust branch only if

  c_hat != 1 && c_hat_null != 1

If either scaling factor is exactly 1, both factors are dropped and the ordinary index is returned. The Brosseau-Liard & Savalei robust indices are continuous in (c, c_b), and at c = 1 they differ from the ordinary indices whenever c_b != 1:

  f <- lavaan:::lav_fit_cfi
  f(547.810, 9, 1436.251, 15, c_hat = 1,        c_hat_null = 32.630)  # 0.62089 (ordinary CFI)
  f(547.810, 9, 1436.251, 15, c_hat = 1 + 1e-9, c_hat_null = 32.630)  # 0.43092 (robust)

For the same inputs, TLI gives 0.36815 vs 0.05153. The case c = 32.630, c_b = 1 behaves the same way. This is reachable through fitMeasures(): with MLM, sample.cov and a positive-definite NACOV (a positive multiple of lavInspect(, "gamma")), chisq.scaling.factor is exactly 1 and tli.robust equals the ordinary TLI.

The only deliberate c_hat = 1 we found is for df == 0, which the existing df > 0 guard already covers, and ordinary indices are requested by omitting c_hat. So removing "&& c_hat != 1 && c_hat_null != 1" in the three functions appears sufficient. In our checks, fitMeasures() for ML, MLR, MLMV, FIML and saturated fits were identical() before and after.

A patch and regression script are available on request.

Best regards,
