source("run.R"); src <- readLines("battery_optim.R")
## harness validation: variant O must reproduce stock optim bitwise on the archived battery
src <- sub('saveRDS.*', '', src); src <- sub('^cat\\(R.version.*', '', src)
eval(parse(text = src)); stock <- out
src2 <- sub('r <- tryCatch\\(optim\\(x0, f, if \\(gt == "exact"\\) cs\\(f\\), method = "L-BFGS-B",',
            'r <- tryCatch(lb(VV, x0, f, if (gt == "exact") cs(f),', src, fixed = FALSE)
src2 <- sub('lower = BB\\[\\[bn\\]\\]\\[\\[1\\]\\], upper = BB\\[\\[bn\\]\\]\\[\\[2\\]\\], control = list\\(factr = fa\\)\\)',
            'lower = BB[[bn]][[1]], upper = BB[[bn]][[2]], factr = fa)', src2)
stopifnot(any(grepl("lb\\(VV", src2)))
saveRDS(stock,"stock.rds"); res <- list(); for (VV in V) { eval(parse(text = src2)); res[[VV]] <- out }
key <- function(r) list(r$par, r$value, r$convergence, r$message, as.integer(unname(r$counts[1])))
cat("battery runs:", length(stock), "\n")
cat("O == stock optim (par,value,conv,msg,fncount) bitwise:", sum(mapply(function(a,b) identical(key(a),key(b)), stock, res$O)), "/", length(stock), "\n")
for (v in V[-1]) { same <- mapply(function(a,b) identical(key(a),key(b)), res$O, res[[v]])
  cat(v, ": identical to O", sum(same), "/", length(same), if (any(!same)) paste(" differ:", paste(sapply(res$O[!same], `[[`, "id"), collapse="; ")), "\n") }
cat("convergence table O:"); print(table(sapply(res$O, `[[`, "convergence")))
saveRDS(res, "battery_variants.rds")
