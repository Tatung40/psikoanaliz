Subject: semTools htmt(): covariance matrix with a unit variance is used unstandardized

Dear semTools maintainers,

In htmt() (R/htmt.R, lines 111–116 in 0.5-10 and current GitHub HEAD ed95b61), sample.cov is standardized only if max(diag) != 1 & min(diag) != 1. A covariance matrix in which the largest or smallest variance is exactly 1 is therefore used as if it were a correlation matrix.

Minimal example: two factors with two indicators each, within-factor r = .9, between-factor r = .8, SDs (1, 10, 1, 10). The matrix is positive definite.

  v <- paste0("x", 1:4)
  R <- matrix(c(1,.9,.8,.8, .9,1,.8,.8, .8,.8,1,.9, .8,.8,.9,1), 4, dimnames = list(v, v))
  S <- diag(c(1,10,1,10)) %*% R %*% diag(c(1,10,1,10)); dimnames(S) <- dimnames(R)
  mod <- "A =~ x1 + x2 \n B =~ x3 + x4"
  htmt(mod, sample.cov = R, htmt2 = FALSE)  # 0.889 (= .8/.9)
  htmt(mod, sample.cov = S, htmt2 = FALSE)  # 2.689

In this example, geometric HTMT2 (htmt2 = TRUE) returns 0.889 for both inputs.

A one-line fix is to always use R <- cov2cor(sample.cov[varnames, varnames]). A correlation input is returned unchanged; we checked that the outputs are identical() for valid correlation matrices. The fix also avoids testing the diagonal of variables outside the model. Permanent evidence (report, patch, regression scripts and executed results):
https://github.com/Tatung40/psikoanaliz/blob/1dfa4dacb56a8dff767fe7695d6a34988c66adc6/validation/upstream_audit/semtools_htmt/README.md

Best regards,
