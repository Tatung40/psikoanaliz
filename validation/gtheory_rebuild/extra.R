# Independent references for multivariate results, exact intervals and cut scores, and package comparisons. Usage: Rscript extra.R DIR
suppressPackageStartupMessages(library(jsonlite)); dir <- commandArgs(TRUE)[1]; options(digits = 17)
x <- fromJSON(file.path(dir, "extra.json"), simplifyVector = FALSE); num <- function(l) unlist(l)
tr <- function(A, B) sum(A * B); key <- function(s) paste(s, collapse = ":")

# Covariance components from bilinear forms y1' A y2 of the linked cell means; expectations tr(A Z Z') are evaluated explicitly.
mv <- function(m) {
  d <- read.csv(file.path(dir, m$file)); dims <- sort(unique(d$dim)); nd <- length(dims); facets <- num(m$facets); linked <- num(m$linked)
  comps <- num(m$components); sets <- lapply(m$sets, num); raw <- lapply(setNames(comps, comps), function(t) matrix(0, nd, nd)); products <- list()
  Z_of <- function(d, s) { g <- interaction(d[s], drop = TRUE); model.matrix(~ 0 + g) }; proj <- function(Z) Z %*% (t(Z) / colSums(Z))
  forms <- function(d, terms) { n <- nrow(d); A <- list()                      # orthogonal effect projectors of a balanced layout
    for (s in terms[order(lengths(terms))]) { a <- (if (length(s) == length(names(d)[names(d) %in% facets])) diag(n) else proj(Z_of(d, s))) - 1 / n
      for (b in names(A)) if (all(strsplit(b, ":")[[1]] %in% s)) a <- a - A[[b]]; A[[key(s)]] <- a }
    A }
  solve_components <- function(d, terms, y1, y2) { A <- forms(d, terms); K <- lapply(terms, function(s) tcrossprod(Z_of(d, s))); names(K) <- vapply(terms, key, "")
    q <- vapply(A, function(a) sum(y1 * (a %*% y2)), 0); E <- t(vapply(A, function(a) vapply(K, function(k) tr(a, k), 0), numeric(length(K))))
    list(sigma = setNames(solve(E, q), names(K)), ms = q / vapply(A, function(a) sum(diag(a)), 0)) }
  order_of <- function(s) facets[facets %in% s]
  for (v in seq_len(nd)) { dv <- d[d$dim == dims[v], ]; r <- solve_components(dv[c(facets, "score")], lapply(sets, order_of), dv$score, dv$score)
    for (t in comps) raw[[t]][v, v] <- r$sigma[[key(order_of(sets[[t]]))]] }
  common <- Filter(function(t) all(sets[[t]] %in% linked), comps)
  cell <- lapply(dims, function(v) { a <- aggregate(d$score[d$dim == v], d[d$dim == v, linked, drop = FALSE], mean); a[do.call(order, unname(a[linked])), ] })
  if (length(linked) == 1) { S <- cov(sapply(cell, function(a) a$x)); products$p <- S; for (i in 1:nd) for (j in 1:nd) if (i != j) raw$p[i, j] <- S[i, j]
  } else for (i in 1:nd) for (j in 1:nd) { r <- solve_components(cell[[i]][linked], lapply(sets[common], order_of), cell[[i]]$x, cell[[j]]$x)
    for (t in common) { k <- key(order_of(sets[[t]])); if (is.null(products[[t]])) products[[t]] <- matrix(0, nd, nd); products[[t]][i, j] <- r$ms[[k]]; if (i != j) raw[[t]][i, j] <- r$sigma[[k]] } }
  used <- lapply(raw, function(M) { z <- diag(M) < 0; M[z, ] <- 0; M[, z] <- 0; M })
  size <- lapply(m$sizes, function(s) unlist(s)); share <- function(t) outer(1:nd, 1:nd, Vectorize(function(i, j) { f <- setdiff(sets[[t]], num(m$closure))
    used[[t]][i, j] / sqrt(prod(size[[i]][f]) * prod(size[[j]][f])) }))
  role <- unlist(m$roles); add <- function(kind) Reduce(`+`, lapply(names(role)[role %in% kind], share), matrix(0, nd, nd))
  U <- add("universe"); R <- add("relative"); D <- add(c("relative", "absolute")); w <- num(m$weights); f <- function(M) as.numeric(t(w) %*% M %*% w)
  # With linked facets only, the composite is itself a score that can be analysed with one dimension.
  direct <- NULL; if (length(linked) == length(facets)) { comp <- Reduce(`+`, Map(function(a, z) z * a$x, cell, w))
    r <- solve_components(cell[[1]][linked], lapply(sets, order_of), comp, comp)$sigma
    if (all(r >= 0)) { s <- size[[1]]; val <- function(kind) sum(vapply(names(role)[role %in% kind], function(t) r[[key(order_of(sets[[t]]))]] / prod(s[setdiff(sets[[t]], num(m$closure))]), 0))
      direct <- c(val("universe") / (val("universe") + val("relative")), val("universe") / (val("universe") + val(c("relative", "absolute")))) } }
  list(raw = raw, products = products, universe = U, relative = R, absolute = D, correlation = suppressWarnings(U / sqrt(outer(diag(U), diag(U)))),
       g = diag(U) / (diag(U) + diag(R)), phi = diag(U) / (diag(U) + diag(D)), direct = direct,
       composite = list(universe = f(U), relative_error = f(R), absolute_error = f(D), g = f(U) / (f(U) + f(R)), phi = f(U) / (f(U) + f(D))))
}
# Exact limits at the observed sizes: rho = 1 - E(MS_error)/E(MS_person), F = MS_person/MS_error.
interval <- function(i) c(max(0, 1 - qf(.975, i$df1, i$df2) / i$f), max(0, 1 - qf(.025, i$df1, i$df2) / i$f))
cuts <- function(k) {
  d <- read.csv(file.path(dir, k$file)); s <- unlist(k$used); facets <- num(k$facets); n <- unlist(k$sizes); N <- nrow(d)
  sets <- strsplit(names(s), ":"); V <- Reduce(`+`, Map(function(v, t) v * tcrossprod(model.matrix(~ 0 + g, data.frame(g = interaction(d[t], drop = TRUE)))), s, sets))
  if (k$estimator == "ANOVA") { m <- mean(d$score); vm <- sum(V) / N^2 } else { W <- solve(V); vm <- 1 / sum(W); m <- sum(W %*% d$score) * vm }
  absolute <- sum(vapply(seq_along(s), function(j) if (identical(sets[[j]], "p")) 0 else s[[j]] / prod(n[setdiff(sets[[j]], "p")]), 0))
  value <- vapply(num(k$cuts), function(cut) { top <- s[["p"]] + (m - cut)^2 - vm; top / (top + absolute) }, 0); list(value = value, mean = m)
}
out <- list(multivariate = lapply(x$multivariate, mv), intervals = lapply(x$intervals, interval), cuts = lapply(x$cuts, cuts), versions = R.version.string)
write(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null", na = "null"), file.path(dir, "extra_reference.json"))

read <- function(k) { d <- read.csv(file.path(dir, sprintf("pkg_%s.csv", k))); for (f in setdiff(names(d), "score")) d[[f]] <- factor(paste0(f, d[[f]])); d }
pack <- list()
# gtheory 0.1.2 finds D-study divisors with grepl(facet, source). A column called "i" also matches the "i" in "Residual", so the
# residual is divided twice. The comparison therefore uses names that are not part of that word; the affected call is kept as "collision".
if (requireNamespace("gtheory", quietly = TRUE)) { suppressPackageStartupMessages(library(gtheory))
  run <- function(k, terms, safe = TRUE) { d <- read(k); map <- if (safe) c(p = "P", i = "J", r = "K") else c(p = "p", i = "i", r = "r")
    names(d) <- ifelse(names(d) %in% names(map), map[names(d)], names(d)); rename <- function(t) paste(map[strsplit(t, ":")[[1]]], collapse = ":")
    f <- as.formula(paste("score ~", paste(sprintf("(1 | %s)", vapply(terms[-length(terms)], rename, "")), collapse = "+")))
    g <- gstudy(d, f, control = lme4::lmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-10)))
    back <- setNames(terms, c(vapply(terms[-length(terms)], rename, ""), "Residual"))
    s <- dstudy(g, colname.objects = map[["p"]], data = d, colname.scores = "score")
    list(raw = as.list(setNames(g$components$var, back[as.character(g$components$source)])), g = s$generalizability, phi = s$dependability) }
  sets <- list(pi = c("p", "i", "p:i"), pir = c("p", "i", "r", "p:i", "p:r", "i:r", "p:i:r"), pri = c("p", "i", "i:r", "p:i", "p:i:r"))
  for (k in names(sets)) { pack[[k]]$gtheory <- run(k, sets[[k]]); collision <- run(k, sets[[k]], FALSE); out$collision[[k]] <- collision[c("g", "phi")] } }
out$versions <- c(R.version.string, vapply(c("lme4", "gtheory", "gtheoryr"), function(p) if (requireNamespace(p, quietly = TRUE)) paste(p, packageVersion(p)) else paste(p, "absent"), ""))
write(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null", na = "null"), file.path(dir, "extra_reference.json"))
if (requireNamespace("gtheoryr", quietly = TRUE)) { library(gtheoryr)
  d <- read("pi"); g <- gtheoryr::gstudy_pxi(d, "p", "i", "score"); s <- gtheoryr::dstudy_pxi(g, nlevels(d$i)); v <- g$variance_components
  pack$pi$gtheoryr <- list(raw = list(p = v[["person"]], i = v[["item"]], "p:i" = v[["residual"]]), g = s$g_coefficient, phi = s$phi_coefficient)
  d <- read("pir"); g <- gtheoryr::gstudy_pxir(d, "p", "i", "r", "score"); s <- gtheoryr::dstudy_pxir(g, nlevels(d$i), nlevels(d$r)); v <- g$variance_components
  pack$pir$gtheoryr <- list(raw = setNames(as.list(v), c(person = "p", item = "i", rater = "r", facet = "r", "person:item" = "p:i", "person:rater" = "p:r", "person:facet" = "p:r",
    "item:rater" = "i:r", "item:facet" = "i:r", residual = "p:i:r")[names(v)]), g = s$g_coefficient, phi = s$phi_coefficient)
  d <- read("ip"); g <- gtheoryr::gstudy_nested_ip(d, "p", "i", "score"); s <- gtheoryr::dstudy_nested_ip(g, 4); v <- g$variance_components
  pack$ip$gtheoryr <- list(raw = list(p = v[[1]], "p:i" = v[[2]]), g = s$g_coefficient, phi = if (is.null(s$phi_coefficient)) s$g_coefficient else s$phi_coefficient) }
write(toJSON(pack, auto_unbox = TRUE, digits = NA, null = "null"), file.path(dir, "packages_reference.json"))
