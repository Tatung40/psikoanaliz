To: Wolfgang Viechtbauer (metafor maintainer)
Subject: metafor: transf.*.mode() returns length n^2 vector when tau2 = 0 (6-line fix)

Dear Wolfgang,

In R/transf.r (CRAN 5.2-1 and GitHub HEAD b4168dd), six predictive-mode transformations
(transf.ztor.mode, transf.ilogit.mode, transf.iarcsin.mode, transf.iprobit.mode,
transf.iahw.mode, transf.iabt.mode) contain, inside sapply(xi, function(x) ...),

    if (tau2 == 0) return(INV(xi))

which returns the inverse of the whole vector instead of the current element. For a
length-n input the result therefore has length n^2 (INV(xi) repeated n times), e.g.

    transf.ilogit.mode(c(-1, 0, 1), targs = list(tau2 = 0))   # length 9, expected plogis(c(-1, 0, 1))

Direct vector calls are affected; scalar inputs and the tested predict(), forest() and
summary.escalc() cases are unaffected. Results at tau2 = 0.04 were unchanged in the tests.

The fix is INV(xi) -> INV(x) on those six lines (patch, executable regression assertions and
output for CRAN 5.2-1, HEAD, and the patched HEAD):
https://github.com/Tatung40/psikoanaliz/blob/ef0153f0527c95f1605e8d107206bfcb71eb512e/audits/metafor/REPORT.md

I did not find an existing report of this. Thank you for metafor.

Best regards,
