# Dense restricted likelihood of the four-facet case in base R; no contrasts, no lme4. Usage: Rscript case152.R data.csv
# data: cases.simulate('p x i x r x o', cases.layout('p x i x r x o', 2), 17011, {'p': 3.}) in validation/gtheory_rebuild
d <- read.csv(commandArgs(TRUE)[1]); y <- d$score; n <- length(y); f <- c("p","i","r","o"); T <- unlist(lapply(1:4,function(k)combn(f,k,paste,collapse=":")))
K <- c(lapply(T,function(t){g<-as.integer(interaction(d[strsplit(t,":")[[1]]],drop=TRUE)); outer(g,g,"==")*1}),list(diag(n)))
val <- function(v,grad=TRUE){ V<-Reduce(`+`,Map(`*`,v,K)); L<-chol(V); W<-chol2inv(L); s<-rowSums(W); x<-sum(s); Pm<-W-tcrossprod(s)/x; q<-drop(Pm%*%y)
  list(f=.5*((n-1)*log(2*pi)+2*sum(log(diag(L)))+log(x)+sum(y*q)), g=if(grad) sapply(K,function(k).5*(sum(Pm*k)-sum(q*(k%*%q)))), P=Pm,q=q) }
o <- optim(rep(1,16),function(v)val(v,FALSE)$f,function(v)val(v)$g,method="L-BFGS-B",lower=c(rep(0,15),1e-6),control=list(factr=10,pgtol=0,maxit=300)); v <- o$par; free <- v>1e-7; v[!free] <- 0
H <- function(z){Pk<-lapply(K,function(k)z$P%*%k); outer(1:16,1:16,Vectorize(function(a,b) -.5*sum(Pk[[a]]*t(Pk[[b]]))+sum(z$q*(K[[a]]%*%(z$P%*%(K[[b]]%*%z$q))))))}
for (it in 1:2) { z <- val(v); h <- H(z); v[free] <- v[free]-solve(h[free,free],z$g[free]) }
z <- val(v); h <- H(z)[free,free]; cat(sprintf("base R dense: occasion %.9f logLik %.10f  max |score| free %.1e  zero components: %s with d logLik %s  min curvature %.6f\n",v[4],-z$f,max(abs(z$g[free])),paste(T[!free],collapse=","),paste(format(-z$g[!free],digits=6),collapse=", "),min(eigen(h)$values)))
a <- v; a[4] <- 9.726232714; cat(sprintf("occasion fixed at the package value 9.726232714 (others at optimum): logLik loss %.2e, score %.2e\n", val(a)$f-z$f, val(a)$g[4]))
a[4] <- 9.728990286; cat(sprintf("at the application value 9.728990286: loss %.2e, score %.2e\n", val(a)$f-z$f, val(a)$g[4]))
