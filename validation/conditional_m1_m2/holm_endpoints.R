for (M in c(2,6)) {
  adjust=function(a,b) {
    p=c(a,b,rep(NA_real_,M-2))/100
    z=p.adjust(p,"holm",n=M)
    stopifnot(identical(is.na(z),is.na(p)))
    z[1:2]
  }
  stopifnot(max(abs(adjust(0,1)-c(0,M-1)/100))<1e-12,
            max(abs(adjust(1,1)-c(M,M)/100))<1e-12,
            max(abs(adjust(4,2)-c(4*(M-1),2*M)/100))<1e-12)
  for (a in 0:4) for (b in 1:2) {
    z=adjust(a,b)
    stopifnot(all(z>=adjust(0,1)),all(z<=adjust(4,2)))
  }
}
cat("R Holm endpoint reversal, ties, zero and missing slots OK\n")
