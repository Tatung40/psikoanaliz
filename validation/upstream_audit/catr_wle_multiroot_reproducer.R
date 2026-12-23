# Frozen catR 3.17 reproducer: multiple roots of the 4PL Warm-WLE equation.
options(digits=16)
suppressPackageStartupMessages(library(catR))
stopifnot(as.character(packageVersion("catR")) == "3.17")

it <- rbind(
 c(1.0025846336545923,-0.5324598019730928,0,1),
 c(1.7368225880239556,-0.8238405198487535,0,0.8335815976882427),
 c(0.8933371853000193,0.2658163037001507,0.2279912654825257,1),
 c(3.2143546493609487,0.1031336454243580,0.2860353131666648,0.7380086751934419),
 c(2.1904143116585759,0.6935123780521276,0.3208361208858770,0.9801302726999833),
 c(0.9628996744579789,0.6335028809370034,0.1414473559725225,1),
 c(2.2198535522354947,0.7857551408800069,0.2680824010214076,0.8891077310713274),
 c(2.6651100261982785,1.5793653815863586,0.3414672910269603,1),
 c(3.7046930041332486,0.7654302259909350,0.2435482893437084,0.65),
 c(0.4563048946336759,1.2823031290098450,0,1),
 c(0.5392082574370413,-0.6899433201504784,0.0089133218177407,0.6527096882117870),
 c(2.3987058961832046,1.6015179134894761,0.1599688093312649,0.6628169321994005)
)
colnames(it) <- c("a","b","c","d")
x <- c(1,0,0,0,1,0,1,0,1,0,1,0)

warm_score <- function(theta) {
  a <- it[,1]; b <- it[,2]; g <- it[,3]; u <- it[,4]
  L <- plogis(a * (theta - b))
  P <- g + (u - g) * L
  d1 <- (u - g) * a * L * (1 - L)
  d2 <- d1 * a * (1 - 2 * L)
  w <- 1 / (P * (1 - P))
  info <- sum(w * d1^2)
  sum(w * (x - P) * d1) + sum(w * d1 * d2) / (2 * info)
}

grid <- seq(-12, 12, by=0.002)
sgn <- vapply(grid, warm_score, numeric(1))
idx <- which(sgn[-length(sgn)] * sgn[-1] < 0)
roots <- vapply(idx, function(i)
  uniroot(warm_score, c(grid[i], grid[i+1]), tol=1e-12)$root, numeric(1))

stopifnot(length(roots) == 3L)
expected <- c(-0.8727589347363995, 0.3771951500459586, 0.6848350159532761)
stopifnot(max(abs(roots - expected)) < 1e-9)

ranges <- list(c(-12,12), c(-1,-0.7), c(0.3,0.5), c(0.6,0.8))
est <- vapply(ranges, function(z)
  thetaEst(it, x, method="WL", D=1, range=z), numeric(1))

stopifnot(min(abs(est[1] - roots)) < 1e-4)
stopifnot(max(abs(est[2:4] - roots)) < 1e-4)
stopifnot(length(unique(round(est[2:4], 5))) == 3L)

print(data.frame(
  call=c("full interval","left interval","middle interval","right interval"),
  lower=vapply(ranges, `[`, numeric(1), 1),
  upper=vapply(ranges, `[`, numeric(1), 2),
  thetaEst=est
))
cat("Independent roots:", paste(format(roots, digits=15), collapse=", "), "\n")
cat("RESULT: three valid sign-changing roots; thetaEst returns one scalar.\n")
sessionInfo()
