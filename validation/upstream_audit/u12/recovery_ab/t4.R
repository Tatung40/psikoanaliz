source("run.R"); V5 <- c("O","A","B","S","ABS"); B <- 1e100
mk <- function(n) { C <- diag(n) + 0.5*(matrix(1,n,n)-diag(n))       # coupled SPD quadratic, barrier on the mean
  f <- function(x) { u <- x-.6; m <- mean(x); z <- min(1,max(0,4*(m-.75))); 10*drop(u%*%C%*%u) + B*z^2*(3-2*z) }
  g <- function(x) { u <- x-.6; m <- mean(x); w <- 4*(m-.75); z <- min(1,max(0,w)); dz <- if (w>0&&w<1) 4 else 0
    drop(20*C%*%u) + B*(6*z-6*z^2)*dz/n }
  list(f=f,g=g) }
pg <- function(x,g,lo,up) max(abs(pmin(pmax(x-g,lo),up)-x))
row <- function(case,v,r,P) data.frame(case=case,var=v,conv=r$convergence,msg=substr(r$message,1,40),fn=r$counts,
   xerr=max(abs(r$par-.6)),f=signif(r$value,6),projg=signif(pg(r$par,P$g(r$par),0,1),3))
out <- NULL
V5 <- c(V5,"AS"); for (n in c(1,2,5,10)) { P <- mk(n); for (fa in c(1e7, 0)) for (v in V5) {
  r <- lb(v, rep(.5,n), P$f, P$g, 0, 1, factr=fa); out <- rbind(out, row(sprintf("n=%d factr=%g",n,fa), v, r, P)) } }
P <- mk(1)
for (v in V5) out <- rbind(out, row("n=1 pgtol=1 (pgtol precedence)", v, lb(v,.5,P$f,P$g,0,1,pgtol=1), P),
                             row("n=1 maxit=0", v, lb(v,.5,P$f,P$g,0,1,maxit=0), P),
                             row("n=1 maxit=1", v, lb(v,.5,P$f,P$g,0,1,maxit=1), P))
## stock optim cross-check of the exact Nash example (R 4.3.3)
s <- optim(.5, P$f, P$g, method="L-BFGS-B", lower=0, upper=1); cat("stock optim:", s$par, s$convergence, s$message, "\n")
print(out, row.names=FALSE); saveRDS(out,"targeted.rds")
