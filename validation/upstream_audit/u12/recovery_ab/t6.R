lib <- commandArgs(TRUE)[1]; .libPaths(c(lib, "/tmp/u12x/rlib")); library(lbfgsb3c, lib.loc=lib)
B <- 1e100
mk <- function(n) { C <- diag(n) + 0.5*(matrix(1,n,n)-diag(n))
  f <- function(x) { u <- x-.6; m <- mean(x); z <- min(1,max(0,4*(m-.75))); 10*drop(u%*%C%*%u) + B*z^2*(3-2*z) }
  g <- function(x) { u <- x-.6; m <- mean(x); w <- 4*(m-.75); z <- min(1,max(0,w)); dz <- if (w>0&&w<1) 4 else 0
    drop(20*C%*%u) + B*(6*z-6*z^2)*dz/n }; list(f=f,g=g) }
out <- NULL
for (n in c(1,2,5,10)) for (ctl in list(list(), list(reltol=0, factr=0))) { P <- mk(n)
  r <- lbfgsb3c(rep(.5,n), P$f, P$g, lower=0, upper=1, control=ctl)
  out <- rbind(out, data.frame(n=n, ctrl=if (length(ctl)) "factr=0,reltol=0" else "default", conv=r$convergence,
     msg=substr(r$message,1,42), xerr=signif(max(abs(r$par-.6)),3), f=signif(r$value,4), fn=r$counts[1])) }
print(out, row.names=FALSE)
## ordinary battery (archived problems, exact gradients, no bounds/active bounds) for bitwise comparison
src <- readLines("/tmp/u12x/battery_optim.R"); src <- src[3:18]; eval(parse(text=src))
res <- lapply(names(T), function(nm) { r <- tryCatch(lbfgsb3c(T[[nm]][[1]], T[[nm]][[2]], cs(T[[nm]][[2]])), error=function(e) list(par=NA,value=NA,convergence=NA))
  r[c("par","value","convergence","message","counts")] }); names(res) <- names(T)
saveRDS(list(out=out,res=res), commandArgs(TRUE)[2])
