# Minimal check for beta.fixed / beta.inits returned-state consistency.
suppressPackageStartupMessages({
  library(TAM)
  library(jsonlite)
})

args <- commandArgs(trailingOnly=TRUE)
out <- if (length(args)) args[1] else tempfile(fileext=".json")

resp <- matrix(c(
  0,0,
  0,1,
  1,0,
  1,1,
  0,1,
  1,0,
  1,1,
  0,0
), ncol=2, byrow=TRUE)
colnames(resp) <- c("I1","I2")

mu <- 0.7
variance <- 1.2
nodes <- seq(-6,6,length.out=61)

common <- list(
  resp=resp,
  xsi.fixed=cbind(1:2,c(-0.5,0.5)),
  beta.fixed=matrix(c(1,1,mu),nrow=1),
  variance.fixed=matrix(c(1,1,variance),nrow=1),
  est.variance=TRUE,
  constraint="cases",
  userfct.variance=function(x) matrix(variance,nrow=1),
  verbose=FALSE,
  control=list(nodes=nodes,snodes=0,maxiter=1,acceleration="none",progress=FALSE)
)

without_init <- do.call(TAM::tam.mml,common)
with_init <- do.call(TAM::tam.mml,c(common,list(
  beta.inits=matrix(c(1,1,mu),nrow=1)
)))

record <- list(
  R=R.version.string,
  TAM=as.character(packageVersion("TAM")),
  beta_fixed=mu,
  returned_beta_without_init=as.numeric(without_init$beta),
  returned_beta_with_init=as.numeric(with_init$beta),
  deviance_without_init=as.numeric(without_init$ic$deviance),
  deviance_with_init=as.numeric(with_init$ic$deviance),
  deviance_gap=abs(as.numeric(without_init$ic$deviance-with_init$ic$deviance)),
  all_item_parameters_fixed=TRUE,
  variance_fixed=TRUE,
  maxiter=1,
  no_optimizer_claim=TRUE
)
write_json(record,out,digits=NA,auto_unbox=TRUE,pretty=TRUE)
cat(readLines(out),sep="\n")
cat("\n")

stopifnot(abs(record$returned_beta_without_init-mu)<1e-12)
stopifnot(abs(record$returned_beta_with_init-mu)<1e-12)
stopifnot(record$deviance_gap>1e-6)
