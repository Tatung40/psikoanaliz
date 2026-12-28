# Usage: Rscript check.R [directory]   (R_LIBS selects the mirt version). Prints one CSV line per quantity.
source(file.path(commandArgs(TRUE)[1], "lib.R"))
out <- function(...) cat(paste(as.character(packageVersion("mirt")), ..., sep = ","), "\n", sep = "")
num <- function(x) formatC(as.numeric(x), digits = 15, width = 1)
dich <- function(a, b, g = 0, u = 1) c(a1 = a, d = -a * b, g = g, u = u)
step <- function(a, b) c(a1 = a, setNames(-a * cumsum(b), paste0("d", 1:3)))
# 1. EAP under theta ~ N(0, 1): J - 1 easy items failed, one steep difficult item solved
eap <- function(name, o, y) { r <- score(o, y, "EAP", quadpts = 1201, theta_lim = c(-12, 12)); out("EAP", name, "theta", num(r[1])); out("EAP", name, "SD", num(r[2])) }
eap("2PL_9", fixed(c(rep(list(dich(1, -3)), 8), list(dich(4.9, 5.9))), "4PL", 2), c(rep(0, 8), 1))
eap("3PL_31", fixed(c(rep(list(dich(1, -3, .2)), 30), list(dich(4.9, 5.9))), "4PL", 2), c(rep(0, 30), 1))
gr <- function(a, b) c(a1 = a, setNames(-a * b, paste0("d", 1:3)))
eap("GRM_10", fixed(c(rep(list(gr(1, c(-3.2, -3, -2.8))), 9), list(gr(4.9, c(5.5, 5.7, 5.9)))), "graded", 4), c(rep(0, 9), 3))
eap("GPCM_10", fixed(c(rep(list(step(1, c(-3.2, -3, -2.8))), 9), list(step(4.9, c(5.5, 5.7, 5.9)))), "gpcm", 4), c(rep(0, 9), 3))
o <- fixed(list(dich(1, 0)), "2PL", 2)
for (z in c(-60, -36, 36, 60)) { p <- probtrace(extract.item(o, 1), matrix(z)); out("logP", paste0("z=", z), "log P(0)", num(log(p[1]))); out("logP", paste0("z=", z), "log P(1)", num(log(p[2]))) }
# 2. ML under the nominal model, every response in the middle category
ml <- function(name, items, y, type = "nominal", K = 3) { r <- score(fixed(items, type, K), y, "ML"); out("ML", name, "theta", num(r[1])); out("ML", name, "SE", num(r[2])) }
ml("NRM_100_slope.01", rep(list(nominal(c(0, .01, .02), c(0, 1, 0))), 100), rep(1, 100))
ml("NRM_6_slope.1", rep(list(nominal(c(0, .1, .2), c(0, 4, 0))), 6), rep(1, 6))
ml("NRM_6_slope.001", rep(list(nominal(c(0, .001, .002), c(0, 1, 0))), 6), rep(1, 6))
ml("NRM_6_all_high", rep(list(nominal(c(0, .1, .2), c(0, 4, 0))), 6), rep(2, 6))
ml("2PL_5_all_correct", rep(list(dich(.1, -40)), 5), rep(1, 5), "2PL", 2)
ml("2PL_5_all_wrong", rep(list(dich(.1, 40)), 5), rep(0, 5), "2PL", 2)
# 3. WLE: same objective log L + log(I) / 2, evaluated by mirt's own trace lines at the returned value
b <- c(-5, -4, 0, 4, 5, 5.5); a <- c(1, 1, 1, 1.5, 2, 2); Y <- as.matrix(expand.grid(rep(list(0:1), 6)))
o <- fixed(Map(function(a, b) dich(a, b, .2), a, b), "3PL", 2)
s <- fscores(o, method = "WLE", response.pattern = Y, append_response.pattern = FALSE, verbose = FALSE)
for (i in 1:62) { out("WLE", paste0("3PL_", paste(Y[i, ], collapse = "")), "theta", num(s[i, 1])) }
