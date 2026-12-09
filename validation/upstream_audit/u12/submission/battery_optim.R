## Deterministic legitimacy battery for optim(method="L-BFGS-B") (no randomness).
## Usage: Rscript battery_optim.R <out.rds>
cs <- function(f) function(x) { h <- 1e-20; vapply(seq_along(x), function(i) { z <- complex(real = x); z[i] <- z[i] + 1i*h; Im(f(z))/h }, 0) }
ss <- function(r) function(x) sum(r(x)^2)
T <- list(
 rosen=list(c(-1.2,1),ss(function(x)c(10*(x[2]-x[1]^2),1-x[1]))),
 freud=list(c(.5,-2),ss(function(x)c(-13+x[1]+((5-x[2])*x[2]-2)*x[2],-29+x[1]+((x[2]+1)*x[2]-14)*x[2]))),
 powbs=list(c(0,1),ss(function(x)c(1e4*x[1]*x[2]-1,exp(-x[1])+exp(-x[2])-1.0001))),
 brownbs=list(c(1,1),ss(function(x)c(x[1]-1e6,x[2]-2e-6,x[1]*x[2]-2))),
 beale=list(c(1,1),ss(function(x)c(1.5-x[1]*(1-x[2]),2.25-x[1]*(1-x[2]^2),2.625-x[1]*(1-x[2]^3)))),
 helical=list(c(-1,0,0),ss(function(x){th<-atan(x[2]/x[1])/(2*pi)+ifelse(Re(x[1])<0,.5,0);c(10*(x[3]-10*th),10*(sqrt(x[1]^2+x[2]^2)-1),x[3])})),
 box3d=list(c(0,10,20),ss(function(x){t<-.1*(1:10);exp(-t*x[1])-exp(-t*x[2])-x[3]*(exp(-t)-exp(-10*t))})),
 powsing=list(c(3,-1,0,1),ss(function(x)c(x[1]+10*x[2],sqrt(5)*(x[3]-x[4]),(x[2]-2*x[3])^2,sqrt(10)*(x[1]-x[4])^2))),
 wood=list(c(-3,-1,-3,-1),ss(function(x)c(10*(x[2]-x[1]^2),1-x[1],sqrt(90)*(x[4]-x[3]^2),1-x[3],sqrt(10)*(x[2]+x[4]-2),(x[2]-x[4])/sqrt(10)))),
 xrosen10=list(rep(c(-1.2,1),5),ss(function(x){o<-seq(1,10,2);c(10*(x[o+1]-x[o]^2),1-x[o])})),
 trig10=list(rep(.1,10),ss(function(x){n<-10;n-sum(cos(x))+(1:n)*(1-cos(x))-sin(x)})),
 vardim10=list(1-(1:10)/10,ss(function(x){n<-10;s<-sum((1:n)*(x-1));c(x-1,s,s^2)})),
 flb25=list(rep(3,25),function(x){p<-length(x);sum(c(1,rep(4,p-1))*(x-c(1,x[-p])^2)^2)}))
out <- list()
for (nm in names(T)) { x0 <- T[[nm]][[1]]; f <- T[[nm]][[2]]; n <- length(x0)
  p <- optim(x0, f, cs(f), method = "BFGS", control = list(reltol = 1e-14, maxit = 1e4))$par
  k <- seq_len(ceiling(n/2)); d <- .1*(1 + abs(p[k])); lo <- rep(-Inf, n); up <- rep(Inf, n)
  for (i in k) if (x0[i] <= p[i] - d[i]) up[i] <- p[i] - d[i] else if (x0[i] >= p[i] + d[i]) lo[i] <- p[i] + d[i]
  BB <- list(none = list(-Inf, Inf), inactive = list(pmin(x0, p) - 100, pmax(x0, p) + 100), active = list(lo, up))
  if (nm == "flb25") BB <- list(active = list(rep(2, 25), rep(4, 25)))
  for (bn in names(BB)) for (gt in c("exact", "fd")) for (fa in c(1e7, 1e2, 1, 0)) {
    r <- tryCatch(optim(x0, f, if (gt == "exact") cs(f), method = "L-BFGS-B",
               lower = BB[[bn]][[1]], upper = BB[[bn]][[2]], control = list(factr = fa)),
             error = function(e) list(par = NA, value = NA, counts = NA, convergence = NA, message = conditionMessage(e)))
    out[[length(out) + 1]] <- list(id = paste(nm, bn, gt, fa), par = r$par, value = r$value,
                                   counts = r$counts, convergence = r$convergence, message = r$message)
  }
}
saveRDS(list(R = R.version.string, res = out), commandArgs(TRUE)[1])
cat(R.version.string, ":", length(out), "runs; convergence table:\n"); print(table(sapply(out, `[[`, "convergence")))
