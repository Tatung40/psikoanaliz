## AMENDMENT_2: recompute explicit PRMSE/VAR from archived R REML matrices (no refit).
suppressMessages(library(jsonlite)); D <- "validation/gtheory_mvreml"
src <- readLines(file.path(D, "reference.R")); i <- grep("^explicit <- function", src); j <- grep("^  list\\(PRMSE_s", src)
eval(parse(text = src[i:j[1]]))
r <- fromJSON(file.path(D, "r_results.json"))
for (nm in names(r)) r[[nm]]$explicit_n10 <- explicit(as.matrix(r[[nm]]$universe), as.matrix(r[[nm]]$residual), 10)
write_json(r, file.path(D, "r_results.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE); cat("recomputed\n")
