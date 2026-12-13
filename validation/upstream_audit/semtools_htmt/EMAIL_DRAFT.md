Subject: semTools htmt(): covariance matrix with a unit variance is used unstandardized

Dear semTools maintainers,

In htmt() (R/htmt.R, lines 111–116 in 0.5-10 and current GitHub HEAD ed95b61), sample.cov is standardized only if max(diag) != 1 & min(diag) != 1. A covariance matrix in which the largest or smallest variance is exactly 1 is therefore used as if it were a correlation matrix.

Minimal example: two factors with two indicators each, within-factor r = .9, between-factor r = .8, SDs (1, 10, 1, 10). The matrix is positive definite.

  v <- paste0("x", 1:4)
  R <- matrix(c(1,.9,.8,.8, .9,1,.8,.8, .8,.8,1,.9, .8,.8,.9,1), 4, dimnames = list(v, v))
  S <- diag(c(1,10,1,10)) %*% R %*% diag(c(1,10,1,10)); dimnames(S) <- dimnames(R)
  mod <- "A =~ x1 + x2 \n B =~ x3 + x4"
  htmt(mod, sample.cov = R)  # 0.889 (= .8/.9)
  htmt(mod, sample.cov = S)  # 2.689

htmt2 = TRUE returns 0.889 for both, because the geometric means cancel the scaling.

A one-line fix is to always use R <- cov2cor(sample.cov[varnames, varnames]). A correlation input is returned unchanged; we checked that the outputs are identical() for valid correlation matrices. The fix also avoids testing the diagonal of variables outside the model. A patch and regression script are available on request.

Best regards,
