# Archived reference script (#228/#229). Input data are participant data and are NOT committed; paths point to a local copy.
# Independent R reference: ShinyItemAnalysis 1.6.0 IRT defaults (server/IRT.R, server/Data.R), R mirt.
suppressMessages({library(mirt); library(jsonlite)})
raw <- readxl_free <- NULL
nom <- read.csv("/tmp/irt/raw.csv", stringsAsFactors = TRUE, na.strings = c("", "NA"))
key <- strsplit("EBDABDDEADCDCCEECEABADEBC", "")[[1]]
bin <- key2binary(nom, key)                 # SIA: dataset$binary <- mirt::key2binary(nominal, key)
bin[is.na(bin)] <- 0L                       # SIA: data_csvdata_replace_missing (default TRUE)
write.csv(bin, "/tmp/irt/scored_r.csv", row.names = FALSE)
J <- ncol(bin); th <- seq(-4, 4, length.out = 161)
fitm <- function(m, data = bin, pars = NULL) {
  if (m == "1PL" && !is.data.frame(pars)) {
    mod <- mirt.model(paste("F = 1-", J, "\n", "CONSTRAIN = (1-", J, ", a1)"))
    mirt(data, model = mod, itemtype = "2PL", SE = TRUE, verbose = FALSE, technical = list(NCYCLES = 500), pars = pars)
  } else mirt(data, model = 1, itemtype = if (m == "1PL") "2PL" else m, SE = TRUE, verbose = FALSE, technical = list(NCYCLES = 500), pars = pars)
}
out <- list(versions = list(R = R.version.string, mirt = as.character(packageVersion("mirt"))))
fixed <- if (file.exists("/tmp/irt/py_params.json")) fromJSON("/tmp/irt/py_params.json") else NULL
for (m in c("1PL", "2PL", "3PL", "4PL")) {
  f <- fitm(m)
  ip <- coef(f, IRTpars = TRUE, simplify = TRUE)$items
  fs <- fscores(f, full.scores.SE = TRUE)                      # SIA: fscores(fit, full.scores.SE = TRUE) -> EAP default
  info <- sapply(1:J, function(j) iteminfo(extract.item(f, j), Theta = matrix(th)))
  icc <- sapply(1:J, function(j) probtrace(extract.item(f, j), Theta = matrix(th))[, 2])
  rec <- list(converged = extract.mirt(f, "converged"), iterations = extract.mirt(f, "iterations"),
              logLik = extract.mirt(f, "logLik"), AIC = extract.mirt(f, "AIC"), BIC = extract.mirt(f, "BIC"),
              secondordertest = extract.mirt(f, "secondordertest"),
              a = unname(ip[, "a"]), b = unname(ip[, "b"]), g = unname(ip[, "g"]), u = unname(ip[, "u"]),
              theta = unname(fs[, 1]), se = unname(fs[, 2]), icc = unname(icc), iif = unname(info), tif = rowSums(info),
              quadpts = f@Options$quadpts, TOL = f@Options$TOL, NCYCLES = f@Options$NCYCLES, method = f@Options$method)
  if (!is.null(fixed[[m]])) {                                  # person scoring with Python's item parameters fixed
    sv <- mirt(bin, 1, itemtype = if (m == "1PL") "2PL" else m, pars = "values"); p <- fixed[[m]]
    for (j in 1:J) {
      nm <- colnames(bin)[j]; r <- sv$item == nm
      a <- p$a[j]; d <- -a * p$b[j]
      sv$value[r & sv$name == "a1"] <- a; sv$value[r & sv$name == "d"] <- d
      sv$value[r & sv$name == "g"] <- p$c[j]; sv$value[r & sv$name == "u"] <- p$d[j]
    }
    sv$est <- FALSE
    ff <- mirt(bin, 1, itemtype = if (m == "1PL") "2PL" else m, pars = sv, verbose = FALSE)
    fx <- fscores(ff, full.scores.SE = TRUE)
    rec$fixed_theta <- unname(fx[, 1]); rec$fixed_se <- unname(fx[, 2]); rec$fixed_logLik <- extract.mirt(ff, "logLik")
  }
  out[[m]] <- rec
  cat(m, rec$converged, rec$iterations, rec$logLik, "\n")
}
write(toJSON(out, digits = NA, auto_unbox = TRUE), "/tmp/irt/r_ref.json")
