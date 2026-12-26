# Fixed point agreement only. Covariance blocks retain cross-dimension terms.
a <- jsonlite::read_json("mv.json",simplifyVector=FALSE)
out <- lapply(a,function(row) {
  d <- read.csv(sprintf("mv%d.csv",length(row$mask)))
  S <- lapply(row$matrices,function(m)do.call(rbind,lapply(m,unlist)))
  X <- model.matrix(~0+factor(Dimension),d)
  person <- outer(d$p,d$p,"==")
  item <- outer(d$i,d$i,"==")
  # Multiple dimensions at the same observed event share its residual block.
  kernels <- list(person,item,person & item)
  V <- Reduce("+",Map(function(M,K)K*(X%*%M%*%t(X)),S,kernels))
  i <- chol2inv(chol(V))
  P <- i-i%*%X%*%solve(crossprod(X,i%*%X))%*%t(X)%*%i
  py <- P%*%d$score
  score <- max(abs(unlist(lapply(kernels,function(K)crossprod(X, (K*(tcrossprod(py)-P))%*%X)))))
  w <- rep(.5,2)
  v <- sapply(S,function(M)sum(w*(M%*%w)))
  variance <- v["universe"]
  test <- variance/(variance+c(v["residual"],v["residual"]+v["facet"])/length(unique(d$i)))
  list(n=nrow(d),score=score,composite_gap=max(abs(test-unlist(row$coefficients))))
})
jsonlite::write_json(out,"mv_event_reference.json",auto_unbox=TRUE,pretty=TRUE,digits=16)
