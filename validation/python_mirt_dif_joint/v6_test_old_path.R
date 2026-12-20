# Unit test: the archived V5 evaluate-only path (v4_fit.R mode=eval) is broken on row-80 R EM coefficients.
suppressPackageStartupMessages(library(jsonlite))
ev <- "validation/evidence/recovery_v5/recovery"; tmp <- tempfile(fileext = ".json"); job <- tempfile(fileext = ".json")
v <- fromJSON(file.path(ev, "80_S3.json"), simplifyVector = FALSE)$coefficients
writeLines(toJSON(list(src = "validation/evidence/python_mirt_dif_joint_305/baseline", out = tmp, row = 80L, mode = "eval", quadpts = 201L, values = v),
                  auto_unbox = TRUE, digits = NA), job)
stopifnot(system2("Rscript", c("validation/python_mirt_dif_joint/v4_fit.R", job)) == 0)
ll <- fromJSON(tmp)$loglik; gap <- abs(ll - (-12701.3053604531))
cat("old path loglik", ll, "gap", gap, "\n")
stopifnot(gap > 1e-5)   # reproduces the defect
