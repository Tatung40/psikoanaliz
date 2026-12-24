source("audit.R")
for (expr in parse(file="gaussian.R"))
  if (is.call(expr) && as.character(expr[[1]]) %in% c("=", "<-")) eval(expr,globalenv())
for (m in c(12,24)) {
  a=run(1,m,2048)
  for (i in 1:2) cat(paste(sprintf("%.17g",a[i,]),collapse=","),"\n",sep="")
  print(cost())
}
