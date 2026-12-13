## Patched vs unpatched: only rtyi (uvdrr_x) / rxpi (uvdrr_y) and their d analogues may change.
## Usage: Rscript uvdrr_unchanged.R <unpatched_lib> <patched_lib>
a <- commandArgs(TRUE)
run <- function(lib) { library(psychmeta, lib.loc = lib); on.exit(detach("package:psychmeta", unload = TRUE))
  s <- function(e) suppressWarnings(e)
  g <- expand.grid(r = c(-.4, .3), u = c(.6, .8, 1), rxx = c(.9, .6), ryy = c(.4, .8), rr = c(TRUE, FALSE))
  list(
    rx = lapply(1:2, function(k) { G <- if (k == 2) g[g$rr, ] else g; s(correct_r("uvdrr_x", rxyi = G$r, ux = G$u, rxx = G$rxx, ryy = G$ryy, rxx_restricted = G$rr, ryy_restricted = G$rr, rxx_type = rep("alpha", nrow(G)), ryy_type = rep("alpha", nrow(G)), n = if (k == 2) 100)) }),
    ry = lapply(1:2, function(k) { G <- if (k == 2) g[g$rr, ] else g; s(correct_r("uvdrr_y", rxyi = G$r, uy = G$u, rxx = G$rxx, ryy = G$ryy, rxx_restricted = G$rr, ryy_restricted = G$rr, rxx_type = rep("alpha", nrow(G)), ryy_type = rep("alpha", nrow(G)), n = if (k == 2) 100)) }),
    dg = s(correct_d("uvdrr_g", d = .5, ryy = .8, uy = .7, rGg = .9, pi = .7, pa = .5)),
    dy = s(correct_d("uvdrr_y", d = .5, ryy = .8, uy = .7, rGg = .9, pi = .7, pa = .5)),
    ma = s(ma_r(ma_method = "ic", correction_method = "uvdrr", rxyi = rxyi, n = n, rxx = rxxi, ryy = ryyi, ux = ux,
                data = data_r_uvdrr, control = control_psychmeta(hs_override = FALSE)))$meta_tables)
}
u <- run(a[1]); p <- run(a[2])
diffcols <- function(A, B) { A <- unlist(A); B <- unlist(B); n <- names(A)[!mapply(identical, A, B)]; unique(sub("[0-9]+$", "", n)) }
print(list(rx = diffcols(u$rx, p$rx), ry = diffcols(u$ry, p$ry), dg = diffcols(u$dg, p$dg), dy = diffcols(u$dy, p$dy)))
print(p$dg$correlations); 
stopifnot(identical(u$ma, p$ma)); cat("ma_r(uvdrr) meta_tables identical: TRUE\n")
