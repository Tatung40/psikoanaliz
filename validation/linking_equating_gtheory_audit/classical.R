# R equate 2.0.9 against classical.py. Usage: Rscript classical.R FOLDER
suppressMessages({library(equate);library(jsonlite)}); o <- paste0(commandArgs(TRUE)[1],"/")
C <- fromJSON(paste0(o,"data.json")); P <- fromJSON(paste0(o,"module.json")); res <- list()
for (k in names(P)) { a <- strsplit(k,"|",fixed=TRUE)[[1]]; d <- C[[a[1]]]; K <- d$K
  X <- freqtab(cbind(d$x,d$v),scales=list(0:K[1],0:K[3])); Y <- freqtab(cbind(d$y,d$u),scales=list(0:K[2],0:K[3]))
  r <- tryCatch({ if (a[2]=="eg") equate(margin(X,1),margin(Y,1),type=a[3])$concordance$yx else {
    ar <- list(X,Y,type=a[3],method=a[4],internal=a[6]=="True"); if (a[5]!="None") ar$ws <- as.numeric(a[5]); do.call(equate,ar)$concordance$yx } }, error=function(e) conditionMessage(e))
  res[[k]] <- if (is.character(r)) r else max(abs(r-P[[k]])) }
n <- sapply(res,is.numeric); v <- unlist(res[n]); cat("compared",length(v)," over 1e-9:",sum(v>1e-9)," max of the rest",max(v[v<=1e-9]),"\n"); print(sort(v[v>1e-9],decreasing=TRUE)); print(unique(unlist(res[!n]))); print(names(res)[!n][1:6])
cat("groups over 1e-9:",names(table(sub("^[^|]*[|]([^|]*)[|]([^|]*)[|]?([^|]*).*","\\1 \\2 \\3",names(v[v>1e-9])))),sep="\n  ")
