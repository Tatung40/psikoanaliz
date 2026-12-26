library(mirt); a <- 1.4; d <- -.5; g <- .25; set.seed(1)
x <- as.data.frame(matrix(rbinom(1600, 1, .5), 200)); pv <- mirt(x, 1, "3PL", pars = "values")
for (n in c("a1", "d", "g")) pv$value[pv$item == "V1" & pv$name == n] <- c(a1 = a, d = d, g = g)[n]
item <- extract.item(suppressWarnings(mirt(x, 1, "3PL", pars = pv, TOL = NaN, verbose = FALSE)), 1)
th <- c(-3, -1, 0, 1, 3); P <- function(d) g + (1 - g) * plogis(a * th + d); h <- 1e-5
print(cbind(theta = th, mirt = mirt:::dP(item, matrix(th))[, 2], numeric = (P(d + h) - P(d - h)) / (2 * h), P_times_Q = P(d) * (1 - P(d))))
