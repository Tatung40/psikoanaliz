# Independent check on the generator. Analytic TV bound in SAMPLING.md.
d <- commandArgs(TRUE)[1]
stopifnot(getRversion()=="4.6.1")
k <- as.integer(substr(basename(d),2,2))
a <- seq(0,.6,length.out=8)[c(1,3,5,7,2,4,6,8)] +
     (if(k<4) 2 else if(k<6) 1.2 else 1.8)
b <- if(k<4) seq(.5,1.5,length.out=8) else if(k<6) seq(0,1,length.out=8) else seq(-.3,.3,length.out=8)
g <- if(k<4) .25 else if(k<6) .2 else .15
u <- if(k<6) 1 else .87
if(endsWith(d,"_Y")) { a <- a/1.15; b <- 1.15*b+.25 }
p <- vapply(0:255,function(i){
  y <- as.integer(intToBits(i)[1:8])
  integrate(function(t){
    mass <- dnorm(t)
    for(j in 1:8){
      z <- a[j]*(t-b[j])
      mass <- mass * (if(y[j]) g+(u-g)*plogis(z) else 1-u+(u-g)*plogis(-z))
    }
    mass
  },-Inf,Inf,abs.tol=1e-14,rel.tol=1e-12)$value
},numeric(1))
gap <- abs(p-scan(file.path(d,"atoms.txt"),quiet=TRUE))
jsonlite::write_json(list(maximum=max(gap),L1=sum(gap),atoms=p),
                     file.path(d,"integral.json"),digits=NA,auto_unbox=TRUE)
stopifnot(max(gap)<=1e-10)
