.libPaths(c("/tmp/pslib", .libPaths())); e <- new.env(); for (f in list.files("/tmp/psych/R", full.names=TRUE)) try(sys.source(f, e), silent=TRUE)
attach(e, warn.conflicts=FALSE)
chk <- function(B, Phi, lab) {
  s <- suppressMessages(suppressWarnings(schmid(B, nfactors=ncol(B), Phi=Phi)))
  k <- ncol(B); Fm <- s$sl[, 1:(k+1)]; g <- drop(s$gloading)
  E <- Phi - g %*% t(g); diag(E) <- 0 ; Ed <- 1 - diag(Phi - (Phi - diag(1 - g^2 , k)) )   # placeholder
  E <- Phi - (g %*% t(g) + diag(pmax(1 - g^2, 0), k))   # second-order residual incl. Heywood clamp
  gap <- diag(B %*% Phi %*% t(B)) - rowSums(Fm^2)
  pred <- diag(B %*% E %*% t(B))                         # theorem: gap = diag(B E B')
  cat(sprintf("%-10s max|h2 - diag(BPhiB')|=%.2e  max|gap - diag(BEB')|=%.2e  max|gap|=%.3f  max|FF' - BPhiB'|=%.3f  max|E|=%.3f  g=%s\n",
      lab, max(abs(s$sl[, "h2"] - diag(B %*% Phi %*% t(B)))), max(abs(gap - pred)), max(abs(gap)),
      max(abs(Fm %*% t(Fm) - B %*% Phi %*% t(B))), max(abs(E)), paste(round(g, 3), collapse=",")))
  invisible(list(s=s, gap=gap, E=E))
}
B3 <- kronecker(diag(3), matrix(c(.8,.7,.6),3)); P3 <- matrix(c(1,.6,.5,.6,1,.4,.5,.4,1),3)
chk(B3, P3, "k=3 exact")
B4 <- kronecker(diag(4), matrix(c(.8,.7),2)); P4 <- matrix(c(1,.6,.5,.2, .6,1,.4,.6, .5,.4,1,.3, .2,.6,.3,1),4)
r4 <- chk(B4, P4, "k=4 misfit")
Bc <- B4; Bc[1,2] <- .4                                  # cross-loading
chk(Bc, P4, "k=4 cross")
P2 <- matrix(c(1,.5,.5,1),2); B2 <- kronecker(diag(2), matrix(c(.8,.7,.6),3))
chk(B2, P2, "k=2 equal")
Ph <- matrix(c(1,.95,.9,.95,1,.97,.9,.97,1),3)          # Heywood-prone
rh <- chk(B3, Ph, "k=3 Heywood")
# Grok-type case: worst row
i <- which.max(abs(r4$gap)); cat("worst row k=4: h2", r4$s$sl[i,"h2"], " sum sl^2", sum(r4$s$sl[i,1:5]^2), "\n")
