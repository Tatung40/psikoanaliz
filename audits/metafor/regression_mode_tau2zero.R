# Regression assertions: transf.*.mode with tau2 = 0 must equal the plain inverse transformation elementwise.
# Usage: Rscript regression_mode_tau2zero.R <lib>   (exit status 1 on any failure)
lib <- commandArgs(TRUE)[1]; suppressMessages(library(metafor, lib.loc=lib))
cat("metafor", as.character(packageVersion("metafor", lib.loc=lib)), "from", lib, "\n")
F <- list(ztor=list(transf.ztor.mode, tanh, c(-.5,0,.5)), ilogit=list(transf.ilogit.mode, plogis, c(-1,0,1)),
          iarcsin=list(transf.iarcsin.mode, transf.iarcsin, c(.2,.6,1)), iprobit=list(transf.iprobit.mode, pnorm, c(-1,0,1)),
          iahw=list(transf.iahw.mode, transf.iahw, c(.1,.3,.5)), iabt=list(transf.iabt.mode, transf.iabt, c(.5,1,2)))
nfail <- 0; chk <- function(ok, msg) { cat(if (isTRUE(ok)) "PASS" else "FAIL", msg, "\n"); if (!isTRUE(ok)) nfail <<- nfail + 1 }
for (nm in names(F)) { f <- F[[nm]][[1]]; g <- F[[nm]][[2]]; x <- F[[nm]][[3]]
  y <- f(x, targs=list(tau2=0))
  chk(length(y) == length(x), sprintf("%-7s tau2=0 length %d (expected %d)", nm, length(y), length(x)))
  chk(isTRUE(all.equal(y, g(x), tolerance=0)), sprintf("%-7s tau2=0 elementwise == inverse(x)", nm))
  chk(identical(f(x[2], targs=0), g(x[2])), sprintf("%-7s scalar", nm))
  yn <- f(c(x[1], NA), targs=0); chk(length(yn) == 2 && is.na(yn[2]) && isTRUE(all.equal(yn[1], g(x[1]))), sprintf("%-7s NA input", nm))
  cat(sprintf("   %-7s tau2=.04 output: %s\n", nm, paste(signif(f(x, targs=list(tau2=.04)), 10), collapse=" "))) }
# downstream: predict() of an EE meta-regression with several predicted values
dat <- data.frame(yi=c(-.3,.1,.4,.2,.6), vi=c(.02,.03,.02,.04,.03), x=1:5)
res <- rma(yi, vi, mods=~x, data=dat, method="EE")
p <- try(predict(res, newmods=c(1,3,5), transf=transf.ilogit.mode, targs=list(tau2=0)), silent=TRUE)
chk(!inherits(p, "try-error") && isTRUE(all.equal(p$pred, plogis(predict(res, newmods=c(1,3,5))$pred))), "predict() EE meta-regression, 3 predictions")
if (inherits(p, "try-error")) cat("   predict error:", conditionMessage(attr(p, "condition")), "\n") else cat("   predict pred:", signif(p$pred, 8), "\n")
# reliability generalization (Bonett 2010 alphas, ABT and AHW scales), forest() with study-level back-transformation
for (m in c("ABT","AHW")) {
  d <- escalc(measure=m, ai=ai, mi=mi, ni=ni, data=dat.bonett2010); r <- rma(yi, vi, data=d, method="EE")
  fm <- if (m=="ABT") transf.iabt.mode else transf.iahw.mode; fi <- if (m=="ABT") transf.iabt else transf.iahw
  s <- try(summary(d, transf=fm, targs=list(tau2=0)), silent=TRUE)
  chk(!inherits(s, "try-error") && isTRUE(all.equal(as.numeric(s$yi), fi(as.numeric(d$yi)))), sprintf("summary.escalc %s back-transformed alphas", m))
  pdf(NULL); fo <- try(forest(r, transf=fm, targs=list(tau2=0)), silent=TRUE); dev.off()
  chk(!inherits(fo, "try-error"), sprintf("forest() %s reliability meta-analysis (k=%d)", m, r$k))
  if (inherits(fo, "try-error")) cat("   forest error:", conditionMessage(attr(fo, "condition")), "\n") }
cat("FAILURES:", nfail, "\n"); quit(status = nfail > 0)
