# Independent reference in base R. Reads only the data and the declared design of each case.
# Usage: Rscript reference.R CASE_DIR [PART PARTS]. Packages used where available: lme4, VCA, jsonlite (input/output).
suppressPackageStartupMessages({library(jsonlite); library(lme4)})
arg <- commandArgs(TRUE); part <- if (length(arg) > 1) as.integer(arg[2]) else 0L; parts <- if (length(arg) > 2) as.integer(arg[3]) else 1L
options(digits = 17, contrasts = c("contr.sum", "contr.poly"))
has_vca <- requireNamespace("VCA", quietly = TRUE)

closed_sets <- function(facets, parents) {          # facet sets that contain every ancestor of their members
  up <- function(f) unique(c(f, unlist(lapply(unlist(parents[[f]]), up))))
  sets <- list()
  for (m in seq_len(2^length(facets) - 1)) {
    s <- facets[bitwAnd(m, 2^(seq_along(facets) - 1)) > 0]
    if (setequal(s, unique(unlist(lapply(s, up))))) sets[[length(sets) + 1]] <- s
  }
  sets[order(lengths(sets), vapply(sets, function(s) paste(match(s, facets), collapse = ""), ""))]
}
key <- function(s) paste(s, collapse = ":")
Z_of <- function(d, s) { g <- interaction(d[s], drop = TRUE); model.matrix(~ 0 + g) }

# Coefficients from their definition: two persons observed on two randomly parallel forms of the D design.
definition <- function(sigma, sets, case, sizes) {
  facets <- unlist(case$facets); fixed <- unlist(case$fixed); person <- unlist(case$closure$p)
  free <- setdiff(facets, person); same <- case$scope == "within"
  grid <- expand.grid(c(list(p = 1:2, form = 1:2), lapply(setNames(free, free), function(f) seq_len(sizes[[f]])),
                        list(rep = seq_len(if (isTRUE(case$replicated)) sizes$rep else 1))))
  for (f in setdiff(person, "p")) grid[[f]] <- if (same) 1 else grid$p
  tag <- lapply(setNames(facets, facets), function(f)       # random facets are sampled anew for every form
    if (f %in% free && !(f %in% fixed)) paste(grid$form, grid[[f]]) else paste(grid[[f]]))
  V <- matrix(0, nrow(grid), nrow(grid))
  for (s in sets) if (!is.null(sigma[[key(s)]])) { g <- do.call(paste, c(tag[s], sep = "|")); V <- V + sigma[[key(s)]] * outer(g, g, "==") }
  if (isTRUE(case$replicated)) V <- V + sigma[["residual"]] * diag(nrow(grid))
  w <- function(p, form) { v <- as.numeric(grid$p == p & grid$form == form); v / sum(v) }
  cv <- function(a, b) sum(a * (V %*% b))
  a1 <- w(1, 1); a2 <- w(1, 2); b1 <- w(2, 1); b2 <- w(2, 2)
  universe <- cv(a1, a2) - cv(a1, b2)
  relative <- cv(a1 - b1, a1 - b1) / 2 - universe
  absolute <- cv(a1, a1) - cv(a1, a2)
  list(universe = universe, relative_error = relative, absolute_error = absolute, relative_sem = sqrt(max(relative, 0)),
       absolute_sem = sqrt(max(absolute, 0)), g = universe / (universe + relative), phi = universe / (universe + absolute))
}

reference <- function(file) {
  case <- fromJSON(file, simplifyVector = FALSE); d <- read.csv(sub("json$", "csv", file))
  facets <- unlist(case$facets); fixed <- unlist(case$fixed); y0 <- d$score
  sets <- closed_sets(facets, case$parents); full <- key(facets)
  is_fixed <- vapply(sets, function(s) all(s %in% fixed), NA)
  fitted <- if (isTRUE(case$replicated)) sets else sets[vapply(sets, key, "") != full]
  fixed_sets <- Filter(function(s) all(s %in% fixed), fitted); random <- Filter(function(s) !all(s %in% fixed), fitted)
  residual <- if (isTRUE(case$replicated)) "residual" else full
  n <- nrow(d); y <- (y0 - mean(y0)) / sd(y0); unit <- var(y0)
  Zs <- setNames(lapply(random, Z_of, d = d), vapply(random, key, "")); K <- lapply(Zs, tcrossprod); K[[residual]] <- diag(n)
  J <- matrix(1 / n, n, n); out <- list(id = case$id)
  proj <- function(Z) Z %*% (t(Z) / colSums(Z))             # orthogonal projector on cell means
  tr <- function(A, B) sum(A * B)

  # ---- moment estimators -------------------------------------------------------------------------------
  sequential <- identical(case$method, "henderson3")
  A <- list()
  if (!sequential) {                                        # differences of cell-mean quadratic forms
    for (s in fitted) { a <- proj(Z_of(d, s)) - J
      for (b in names(A)) if (all(strsplit(b, ":")[[1]] %in% s) && b != key(s)) a <- a - A[[b]]
      A[[key(s)]] <- a }
  } else {                                                  # reductions in sum of squares
    basis <- matrix(1, n, 1); P0 <- J
    for (s in c(fixed_sets, random)) { basis <- cbind(basis, Z_of(d, s)); q <- qr(basis, tol = 1e-9)
      Q <- qr.Q(q)[, seq_len(q$rank), drop = FALSE]; P1 <- tcrossprod(Q); A[[key(s)]] <- P1 - P0; P0 <- P1 }
  }
  A[[residual]] <- diag(n) - J - Reduce(`+`, A)
  ss <- vapply(A, function(a) sum(y * (a %*% y)), 0); df <- vapply(A, function(a) sum(diag(a)), 0)
  E <- t(vapply(names(A), function(a) vapply(K, function(k) tr(A[[a]], k), 0), numeric(length(K))))
  use <- names(K); sigma <- solve(E[use, use, drop = FALSE], ss[use])
  v <- pmax(sigma, 0); V <- Reduce(`+`, Map(`*`, K, v[names(K)]))
  if (isTRUE(case$balanced)) { covariance <- diag(2 * ss[use]^2 / (df[use] + 2)); naive <- diag(2 * ss[use]^2 / df[use])
  } else { AV <- lapply(A[use], function(a) a %*% V)
    covariance <- naive <- outer(seq_along(use), seq_along(use), Vectorize(function(i, j) 2 * sum(AV[[i]] * t(AV[[j]])))) }
  B <- solve(E[use, use, drop = FALSE]); covariance <- B %*% covariance %*% t(B); naive <- B %*% naive %*% t(B)
  nu <- 2 * sigma^2 / diag(naive); lower <- nu * sigma / qchisq(.975, nu); upper <- nu * sigma / qchisq(.025, nu)
  nu_e <- df[[residual]]; if (isTRUE(case$balanced) || sequential) { lower[residual] <- ss[[residual]] / qchisq(.975, nu_e); upper[residual] <- ss[[residual]] / qchisq(.025, nu_e) }
  list_of <- function(x) as.list(setNames(as.numeric(x), names(x)))
  moment <- list(ss = list_of(ss * unit), df = list_of(df), ms = list_of(ss / df * unit),
                 ems = setNames(lapply(names(A), function(a) list_of(E[a, ] / df[[a]])), names(A)),
                 raw = list_of(sigma * unit), se = list_of(setNames(sqrt(diag(covariance)), use) * unit),
                 lower = list_of(lower * unit), upper = list_of(upper * unit), total = sum((y0 - mean(y0))^2))
  # sums of squares from aov()/anova(lm()) as a second, unrelated computation
  fd <- d; fd[facets] <- lapply(fd[facets], factor)
  if (length(fitted) <= 8 && n <= 260) {
    f <- terms(as.formula(paste("score ~", paste(vapply(c(fixed_sets, random), key, ""), collapse = "+"))), keep.order = TRUE)
    fd$score <- y; tab <- anova(lm(f, fd)); rownames(tab) <- trimws(rownames(tab))
    canonical <- vapply(rownames(tab), function(t) if (t == "Residuals") residual else key(facets[facets %in% strsplit(t, ":")[[1]]]), "")
    moment$lm_ss <- as.list(setNames(tab[["Sum Sq"]] * unit, canonical)); moment$lm_df <- as.list(setNames(tab$Df, canonical))
  }
  if (has_vca && !length(fixed_sets) && (sequential || isTRUE(case$balanced)) && length(fitted) <= 8) {
    vd <- fd; vd$score <- y
    a <- tryCatch({
      f <- as.formula(paste("score ~", paste(vapply(random, key, ""), collapse = "+")))
      m <- VCA::anovaVCA(f, vd, NegVC = TRUE); tab <- m$aov.tab
      nm <- vapply(rownames(tab), function(t) if (t == "total") "total" else if (t == "error") residual else key(facets[facets %in% strsplit(t, ":")[[1]]]), "")
      list(raw = as.list(setNames(tab[, "VC"] * unit, nm)), ss = as.list(setNames(tab[, "SS"] * unit, nm)),
           se = tryCatch({ cv <- VCA::vcovVC(m, method = "scm")
             list_of(setNames(sqrt(diag(cv)) * unit, vapply(rownames(cv), function(t) if (t == "error") residual else key(facets[facets %in% strsplit(t, ":")[[1]]]), ""))) }, error = function(e) NULL))
    }, error = function(e) list(error = conditionMessage(e)))
    moment$vca <- a
  }

  # ---- REML: dense Newton iterations with an active set, and lme4 with a formula written here ------------
  X <- matrix(1, n, 1); for (s in fixed_sets) X <- cbind(X, Z_of(d, s))
  q <- qr(X); X <- qr.Q(q)[, seq_len(q$rank), drop = FALSE]
  state <- function(s) { V <- Reduce(`+`, Map(`*`, K, s)); W <- chol2inv(chol(V)); WX <- W %*% X
    P <- W - WX %*% solve(crossprod(X, WX), t(WX)); Py <- P %*% y; PK <- lapply(K, function(k) P %*% k)
    list(g = vapply(seq_along(K), function(j) (sum(Py * (K[[j]] %*% Py)) - sum(diag(PK[[j]]))) / 2, 0),
         I = outer(seq_along(K), seq_along(K), Vectorize(function(i, j) sum(PK[[i]] * t(PK[[j]])) / 2)),
         ll = -(2 * sum(log(diag(chol(V)))) + determinant(crossprod(X, WX))$modulus + sum(y * Py)) / 2) }
  s <- pmax(as.numeric(v[names(K)]), .02); now <- state(s)
  for (step in 1:200) {
    active <- s <= 0 & now$g <= 0; move <- numeric(length(s))
    move[!active] <- solve(now$I[!active, !active, drop = FALSE], now$g[!active])
    size <- 1; repeat { new <- pmax(s + size * move, 0); new[length(new)] <- max(new[length(new)], 1e-8); nx <- state(new)
      if (nx$ll >= now$ll - 1e-13 || size < 1e-10) break; size <- size / 2 }
    done <- max(abs(new - s)) < 1e-13; s <- new; now <- nx; if (done) break
  }
  names(s) <- names(K); free <- s > 0; I <- solve(now$I[free, free, drop = FALSE])
  one <- rep(1, n); W <- solve(Reduce(`+`, Map(`*`, K, s))); mv <- 1 / sum(W)
  reml <- list(raw = list_of(s * unit), se = list_of(setNames(sqrt(diag(I)), names(s)[free]) * unit),
               mean = mean(y0) + sd(y0) * sum(W %*% y) * mv, mean_variance = mv * unit, score = max(abs(now$g[free])))
  fd$score <- y
  f <- as.formula(paste("score ~ 1 +", paste(c(vapply(fixed_sets, key, ""), sprintf("(1|%s)", vapply(random, key, ""))), collapse = "+")))
  # The restricted log-likelihood contains log|X'X|: the coding of fixed effects is lme4's default, as in the application.
  coding <- sapply(unique(unlist(fixed_sets)), function(f) "contr.treatment", simplify = FALSE)
  m <- suppressMessages(suppressWarnings(lmer(f, fd, REML = TRUE, contrasts = if (length(coding)) coding, control = lmerControl(optimizer = "nloptwrap",
       optCtrl = list(xtol_abs = 1e-10, ftol_abs = 1e-14, maxeval = 5000), check.conv.singular = "ignore"))))
  reml$loglik <- as.numeric(logLik(m)) - (n - q$rank) * log(unit) / 2       # on the scale of the original scores
  vc <- as.data.frame(VarCorr(m))
  reml$lme4 <- as.list(setNames(vc$vcov * unit, vapply(vc$grp, function(g) if (g == "Residual") residual else key(facets[facets %in% strsplit(g, ":")[[1]]]), "")))

  # ---- coefficients from the definition ----------------------------------------------------------------
  derive <- function(raw) { sigma <- lapply(raw, function(z) max(z, 0)); total <- sum(unlist(sigma))
    if (is.null(sigma[[residual]])) stop("residual")
    free <- setdiff(facets, unlist(case$closure$p)); grid <- case$grid
    res <- list(percent = lapply(sigma, function(z) 100 * z / total), base = definition(sigma, sets, case, case$sizes),
                alternative = definition(sigma, sets, case, case$alternative))
    cand <- expand.grid(rev(lapply(grid, unlist))); cand <- cand[, names(grid), drop = FALSE]
    val <- t(vapply(seq_len(nrow(cand)), function(j) { z <- case$sizes; z[names(cand)] <- cand[j, ]
      per <- prod(unlist(z[setdiff(names(z), character())]))
      fixed_n <- unlist(z); cost <- 20 * per
      for (f in setdiff(names(cand), "rep")) { above <- unlist(case$closure[[f]])
        cost <- cost + 5 * prod(vapply(above, function(a) if (a == "p") 20 else if (a %in% names(z)) as.numeric(z[[a]]) else 1, 0)) }
      c(definition(sigma, sets, case, z)$g, cost) }, numeric(2)))
    ok <- which(val[, 1] >= .7 - 1e-12); ordered <- function(idx, first) idx[do.call(order, c(first, unname(as.list(cand[idx, , drop = FALSE]))))][1]
    row <- function(j) if (length(j) && !is.na(j)) as.integer(unlist(cand[j, ])) else NULL
    m <- as.matrix(cand); mini <- Filter(function(j) !any(vapply(ok, function(k) all(m[k, ] <= m[j, ]) && any(m[k, ] < m[j, ]), NA)), ok)
    within <- which(val[, 2] <= 400 * (1 + 1e-12)); r <- function(x) round(x, 11)
    res$optimum <- list(cheapest = if (length(ok)) row(ordered(ok, list(r(val[ok, 2]), -r(val[ok, 1])))) else NULL,
      budget = if (length(within)) row(ordered(within, list(-r(val[within, 1]), r(val[within, 2])))) else NULL,
      minimal = lapply(mini, row))
    res }
  safe <- function(raw) tryCatch(derive(raw), error = function(e) list(error = conditionMessage(e)))
  engine <- lapply(case$estimates, function(e) e$raw)       # derived quantities are checked at the engine's own components
  out$ANOVA <- c(moment, list(derived = if (!is.null(engine$ANOVA)) safe(engine$ANOVA)))
  out$REML <- c(reml, list(derived = if (!is.null(engine$REML)) safe(engine$REML)))
  write(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null", na = "null"), sub("json$", "ref", file))
}
files <- list.files(arg[1], "^[0-9]+[.]json$", full.names = TRUE); id <- as.integer(sub("[.]json$", "", basename(files)))
for (f in files[id %% parts == part]) tryCatch(reference(f), error = function(e) cat("FAILED", f, conditionMessage(e), "\n"))
writeLines(c(R.version.string, paste("lme4", packageVersion("lme4")), if (has_vca) paste("VCA", packageVersion("VCA"))), file.path(arg[1], "versions.txt"))
