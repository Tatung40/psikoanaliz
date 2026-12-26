stopifnot(packageVersion("irr")=="0.85")
rows <- jsonlite::read_json("support.json")
for(a in rows) {
  T <- do.call(rbind,lapply(a$t,unlist))
  n <- sum(T)
  if (a$method=="mcnemar") {
    r <- mcnemar.test(T)
    stopifnot(!is.finite(suppressWarnings(mcnemar.test(diag(c(12,9)))$p.value)))
    gap <- max(abs(c(a$chi2-r$statistic,a$p-r$p.value)))
    stopifnot(gap<=1e-12)
  } else {
    g <- seq_len(nrow(T))
    repeat {
      h <- sapply(seq_along(g),function(i)min(g[(T+t(T))[i,]>0 | seq_along(g)==i]))
      if(all(h==g))break
      g <- h
    }
    W <- 0
    df <- 0
    for (k in unique(g)) {
      s <- which(g==k)
      if(length(s)<2)next
      B <- T[s,s]
      ix <- seq_len(length(s)-1)
      D <- (rowSums(B)-colSums(B))[ix]
      S <- (diag(rowSums(B)+colSums(B))-B-t(B))[ix,ix,drop=FALSE]
      W <- W+drop(crossprod(D,solve(S,D)))
      df <- df+length(ix)
    }
    gap <- 0
    if(a$method=="bhapkar") {
      W <- W/(1-W/n)
      m <- ifelse(!duplicated(g),1,seq_along(g))
      ix <- arrayInd(rep(seq_along(T),T),dim(T))
      q <- irr::bhapkar(cbind(m[ix[,1]],m[ix[,2]]))
      gap <- max(abs(c(W-q$statistic,a$p-q$p.value)))
    }
    gap <- max(gap,abs(c(W-a$chi2,df-a$df,a$p-pchisq(W,df,lower.tail=FALSE))))
    stopifnot(gap<=1e-10)
  }
  cat(a$method,a$df,format(gap,digits=17),"\n")
}
