# How many parameters does S-X2 use up for an item of the rating scale model (RSM)? Base R; mirt only for its own count.
# Usage: Rscript rsm_df.R [MIRT_LIBRARY or -] [REPLICATIONS]
#
# The model (Andrich, 1978): P(x = k | t) is proportional to exp(k t - sum_{h <= k} (delta_i + tau_h)), t ~ N(0, sd^2).
# The tau are common to all items, so item i depends on delta_i and tau only through the K - 1 sums delta_i + tau_h, and on sd.
#
# 1. rank : rank of the derivative of the response function of item i in the parameters that mirt counts for that item
#           (K - 1 steps, item location, latent variance).
# 2. used : the exact large-sample mean of S-X2 with maximum likelihood estimates is  cells - score groups - used,
#           used = trace(I^-1 I_i).  I is the information of the whole response pattern, I_i the information of the response to
#           item i given the total score (Chernoff and Lehmann, 1954, applied to the S-X2 table). All patterns are enumerated.
#           From the same matrices: the exact large-sample probability that S-X2 exceeds the 5% point of the chi-square distribution
#           with  cells - score groups - m  degrees of freedom (Imhof, 1961).
# 3. mirt : S-X2 and df from mirt at the same parameter values, as RSM, as RSM with another reference item, and as PCM.
# 4. REPLICATIONS (optional): simulation of the RSM with very large samples, a check of the calculation in 2.
K <- 4; J <- 5; sd <- 1.2; tau <- c(-1, .1, .9); delta <- c(0, -.8, -.3, .4, 1)
z <- seq(-6, 6, length.out = 61); w <- dnorm(z); w <- w / sum(w)
pattern <- as.matrix(expand.grid(rep(list(0:(K - 1)), J)))
prob <- function(b, s) { e <- exp(outer(s * z, 0:(K - 1)) - rep(c(0, cumsum(b)), each = length(z))); e / rowSums(e) }
joint <- function(b, s) { L <- matrix(1, nrow(pattern), length(z)); s <- rep(s, length.out = J)     # b: J x (K - 1) step difficulties
  for (j in 1:J) L <- L * t(prob(b[j, ], s[j]))[pattern[, j] + 1, ]; as.vector(L %*% w) }
slope <- function(f, v, h = 1e-4) sapply(seq_along(v), function(i) { u <- function(m) f(replace(v, i, v[i] + m * h))
  (8 * (u(1) - u(-1)) - (u(2) - u(-2))) / (12 * h) })
rank <- function(m) { d <- svd(m)$d; sum(d > 1e-7 * d[1]) }
above <- function(x, l) .5 + integrate(function(u) sapply(u, function(u) sin(.5 * sum(atan(l * u)) - .5 * x * u) / (u * prod(1 + (l * u)^2)^.25)),
                                       0, Inf, rel.tol = 1e-9, subdivisions = 2000)$value / pi            # P(sum of l * chi-square(1) > x)
score <- rowSums(pattern); cells <- lapply(1:J, function(i) interaction(score, pattern[, i], drop = TRUE))
group <- lapply(cells, function(g) as.numeric(sub("[.].*", "", levels(g))) + 1)
used <- function(free, v) {                                                   # free: parameter vector -> step difficulties and sd
  f <- function(v) { q <- free(v); joint(q$b, q$s) }; p <- f(v); D <- slope(f, v); I <- crossprod(D / sqrt(p))
  stopifnot(rank(I) == length(v))                                             # identified
  sapply(1:J, function(i) { g <- group[[i]]; pc <- rowsum(p, cells[[i]])[, 1]; ps <- rowsum(p, score)[, 1]; cond <- pc / ps[g]
    change <- rowsum(D, cells[[i]]) - cond * rowsum(D, score)[g, ]             # derivative of the expected cell proportions, times ps
    V <- diag(pc) - outer(pc, cond) * outer(g, g, "==") - change %*% solve(I, t(change)); l <- eigen(V / sqrt(outer(pc, pc)), symmetric = TRUE)$values
    df <- length(pc) - length(ps); l <- l[abs(l) > 1e-9]; stopifnot(l > 0, l < 1 + 1e-9)
    c(used = df - sum(l), size_K = above(qchisq(.95, df - K), l), size_K1 = above(qchisq(.95, df - K - 1), l)) })
}
rsm <- function(v) list(b = outer(c(0, v[1:(J - 1)]), v[J - 1 + 1:(K - 1)], "+"), s = v[J + K - 1])
pcm <- function(v) list(b = matrix(v[1:(J * (K - 1))], J), s = v[J * (K - 1) + 1])
gpc <- function(v) list(b = matrix(v[1:(J * (K - 1))], J), s = v[J * (K - 1) + 1:J])
b <- outer(delta, tau, "+"); at <- c(delta[-1], tau, sd)
r <- list(RSM = used(rsm, at), PCM = used(pcm, c(b, sd)), GPCM = used(gpc, c(b, c(.8, 1.2, 1, 1.5, 1.1))))
own <- slope(function(v) as.vector(prob(v[1] + v[1 + 1:(K - 1)], v[K + 1])), c(delta[2], tau, sd))
cat("Response function of one RSM item: parameters counted by mirt", ncol(own), " rank", rank(own), "\n")
cat("Direction without any effect (location, steps, sd):", sprintf("%.3f", { n <- svd(own)$v[, K + 1]; n / n[1] }), "\n\n")
show <- function(title, what) { m <- t(sapply(r, function(q) q[what, ])); colnames(m) <- paste("item", 1:J); cat(title, "\n"); print(round(m, 4)); cat("\n") }
show(paste("Parameters used up in the large-sample mean of S-X2 (the application subtracts K =", K, "for every item)"), "used")
show("Large-sample probability of p < .05 for a true model, m = K", "size_K")
show("Large-sample probability of p < .05 for a true model, m = K + 1 (mirt's count for RSM items 2 to J)", "size_K1")

lib <- commandArgs(TRUE)
if (length(lib) && lib[1] != "-") {
  .libPaths(c(lib[1], .libPaths())); suppressPackageStartupMessages(library(mirt))
  N <- 4000; n <- round(N * joint(b, sd)); x <- pattern[rep(seq_along(n), n), ]; colnames(x) <- paste0("i", 1:J)     # no random numbers
  run <- function(x, type, steps) {
    sv <- mirt(x, 1, type, pars = "values", verbose = FALSE)
    put <- function(item, name, value) sv$value[sv$item == item & sv$name == name] <<- value
    for (j in 1:J) { s <- steps[[colnames(x)[j]]]
      if (type == "rsm") { for (k in 1:(K - 1)) put(colnames(x)[j], paste0("b", k), steps[[colnames(x)[1]]][k]); put(colnames(x)[j], "c", steps[[colnames(x)[1]]][1] - s[1]) }
      else for (k in 1:(K - 1)) put(colnames(x)[j], paste0("d", k), -cumsum(s)[k]) }
    sv$value[sv$name == "COV_11"] <- sd^2; lim <- c(-6, 6) * sd
    m <- mirt(x, 1, type, pars = sv, TOL = NaN, verbose = FALSE, quadpts = 61, technical = list(theta_lim = lim))
    f <- itemfit(m, "S_X2", theta_lim = lim, quadpts = 61); f[match(paste0("i", 1:J), f$item), c("S_X2", "df.S_X2", "p.S_X2")]
  }
  steps <- setNames(lapply(1:J, function(j) b[j, ]), colnames(x))
  a <- run(x, "rsm", steps); d <- run(x[, J:1], "rsm", steps); e <- run(x, "Rasch", steps)
  cat("\nmirt", as.character(packageVersion("mirt")), "- same data, same response functions\n")
  print(data.frame(item = 1:J, S_X2 = a$S_X2, S_X2_reversed = d$S_X2, S_X2_as_PCM = e$S_X2, df = a$df.S_X2, df_reversed = d$df.S_X2, df_as_PCM = e$df.S_X2), digits = 8, row.names = FALSE)
}
if (length(lib) > 1) {
  N <- 1e6; f <- function(v) { q <- rsm(v); joint(q$b, q$s) }
  one <- function(r) { set.seed(r); n <- as.vector(rmultinom(1, N, f(at))); v <- at
    for (it in 1:3) { p <- f(v); if (it == 1) D <- slope(f, v); step <- as.vector(solve(N * crossprod(D / sqrt(p)), crossprod(D, n / p))); v <- v + step }
    stopifnot(max(abs(step)) < 1e-4); p <- f(v); Ns <- rowsum(n, score)[, 1]; Ps <- rowsum(p, score)[, 1]
    sapply(1:J, function(i) { O <- rowsum(n, cells[[i]])[, 1]; E <- (Ns / Ps)[group[[i]]] * rowsum(p, cells[[i]])[, 1]; ok <- E > 0
      df <- sum(ok) - sum(Ns > 0); X <- sum((O - E)[ok]^2 / E[ok]); c(df - X, X > qchisq(.95, df - K), X > qchisq(.95, df - K - 1)) }) }
  a <- simplify2array(parallel::mclapply(1:as.numeric(lib[2]), one, mc.cores = parallel::detectCores())); m <- apply(a, c(1, 3), mean)
  cat("\nSimulation of the RSM,", lib[2], "samples of", format(N, big.mark = ",", scientific = FALSE), "persons, average over the items (standard error)\n")
  cat(sprintf("%s %.4f (%.4f)\n", c("used", "P(p < .05), m = K", "P(p < .05), m = K + 1"), rowMeans(m), apply(m, 1, stats::sd) / sqrt(ncol(m))), sep = "")
}
