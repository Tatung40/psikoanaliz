# One-shot external-package comparison for the remaining DIF numerical gaps.
# Policy D: numerical agreement only. No Monte Carlo. No custom formulas.
suppressPackageStartupMessages({
  library(difR); library(mirt); library(jsonlite)
  ok <- function(pkg) requireNamespace(pkg, quietly = TRUE)
})
args <- commandArgs(trailingOnly = TRUE)
out_path <- args[1]
root <- args[2]
res <- list(versions = list(
  difR = as.character(packageVersion("difR")),
  mirt = as.character(packageVersion("mirt")),
  difNLR = if (ok("difNLR")) as.character(packageVersion("difNLR")) else NA,
  coin = if (ok("coin")) as.character(packageVersion("coin")) else NA
))

# ---- Raju: fixed identical parameters, areas only (Z/p not compared) ----
# 2PL matrix columns: a, b, se_a, se_b, cov. SEs affect only Z.
raju_case <- function(aR, bR, aF, bF) {
  mR <- matrix(c(aR, bR, 1, 1, 0), 1)
  mF <- matrix(c(aF, bF, 1, 1, 0), 1)
  s <- RajuZ(mR, mF, signed = TRUE)$res
  u <- RajuZ(mR, mF, signed = FALSE)$res
  list(signed = unname(s[1, 1]), unsigned = unname(u[1, 1]))
}
res$raju <- list(
  equal_slope = raju_case(1.2, 0.0, 1.2, 0.8),
  unequal_slope = raju_case(1.5, -0.4, 0.7, 0.6),
  note = "signed H = bF - bR (2PL, c=0). unsigned H from RajuZ non-signed branch. p/Z withheld."
)

# ---- Binary non-uniform LR on existing complete fixtures ----
res$lr_nonuniform <- list()
for (f in c("dif2pl_mixed", "dif2pl_none")) {
  d <- read.csv(file.path(root, sprintf("tests/fixtures/irt_b10/data_%s.csv", f)))
  items <- setdiff(names(d), c("Grup", "ID", "id"))
  x <- d[, items]; g <- d$Grup
  ln <- difLogistic(Data = x, group = g, focal.name = "F", type = "nudif",
                    criterion = "LRT", purify = FALSE)
  res$lr_nonuniform[[f]] <- list(
    statistic = unname(ln$Logistik), p = unname(ln$p.value),
    items = items
  )
}

# ---- Crossing SIBTEST: same algorithm as R mirt via difR wrapper ----
res$crossing <- list()
for (f in c("dif2pl_mixed")) {
  d <- read.csv(file.path(root, sprintf("tests/fixtures/irt_b10/data_%s.csv", f)))
  anc <- read.csv(file.path(root, sprintf("tests/fixtures/irt_b10/py_dif_anchors_%s.csv", f)))
  items <- setdiff(names(d), c("Grup", "ID", "id"))
  x <- d[, items]; g <- d$Grup
  A <- match(anc$anchor, items)
  sib <- difSIBTEST(Data = x, group = g, focal.name = "F", type = "nudif",
                    anchor = A, purify = FALSE)
  res$crossing[[f]] <- list(
    beta = unname(sib$Beta), X2 = unname(sib$X2), df = unname(sib$df),
    p = unname(sib$p.value), items = items, anchors = anc$anchor,
    note = "difSIBTEST(type='nudif') wraps mirt::SIBTEST. Same-algorithm parity, not an independent algorithm."
  )
}

# ---- Ordinal logistic: difORD cumulative, purify off, same matching ----
if (ok("difNLR")) {
  library(difNLR)
  o <- read.csv(file.path(root, "validation/dif_classical_r/ordinal_dif078.csv"))
  items <- setdiff(names(o), "grup")
  x <- as.matrix(o[, items])
  g <- ifelse(o$grup == "Odak", 1, 0)
  fit <- try(difORD(Data = x, group = g, focal.name = 1, model = "cumulative",
                    type = "both", match = "score", purify = FALSE,
                    p.adjust.method = "none"), silent = TRUE)
  if (inherits(fit, "try-error")) {
    res$ordinal <- list(error = as.character(fit))
  } else {
    res$ordinal <- list(
      statistic = unname(fit$S), p = unname(fit$p), items = items,
      note = "difORD model=cumulative, purify=FALSE, match=score. type=both is the omnibus nested test. Adjacent default not used."
    )
  }
} else res$ordinal <- list(error = "difNLR not installed")

# ---- Ordinal Mantel chi2: coin::mh_test only if conventions match ----
if (ok("coin")) {
  library(coin)
  o <- read.csv(file.path(root, "validation/dif_classical_r/ordinal_dif078.csv"))
  items <- setdiff(names(o), "grup")
  x <- as.matrix(o[, items]); g <- factor(ifelse(o$grup == "Odak", "F", "R"))
  mantel <- list()
  for (j in seq_along(items)) {
    match <- factor(rowSums(x))
    y <- x[, j]
    fit <- try(mh_test(y ~ g | match, distribution = "asymptotic"), silent = TRUE)
    if (inherits(fit, "try-error")) {
      mantel[[items[j]]] <- list(error = as.character(fit))
    } else {
      mantel[[items[j]]] <- list(statistic = unname(statistic(fit)), p = pvalue(fit))
    }
  }
  res$mantel <- mantel
  res$mantel_note <- "coin::mh_test asymptotic, stratified by total score. chi2 only. SMD and purification not claimed."
} else res$mantel <- list(error = "coin not installed")

write(toJSON(res, digits = NA, auto_unbox = TRUE), out_path)
