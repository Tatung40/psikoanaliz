res <- readRDS("battery_variants.rds"); O <- res$O
for (v in c("A","B","S","ABS")) { R <- res[[v]]
  d <- sapply(seq_along(O), function(i) { a<-O[[i]]$value; b<-R[[i]]$value; if (is.na(a)||is.na(b)) NA else sign(round(b-a, 15)) })
  ch <- !mapply(identical, lapply(O,`[`,c("par","value","convergence","message")), lapply(R,`[`,c("par","value","convergence","message")))
  cat(sprintf("%-3s changed=%3d  value lower=%3d equal=%3d higher=%3d  ", v, sum(ch), sum(d<0,na.rm=T), sum(d==0&ch,na.rm=T), sum(d>0,na.rm=T)))
  cat("conv:", paste(names(table(sapply(R,`[[`,"convergence"))), table(sapply(R,`[[`,"convergence")), sep="=", collapse=" "))
  cat("  sum fncount ratio:", round(sum(sapply(R,function(r) sum(r$counts)),na.rm=T)/sum(sapply(O,function(r) sum(r$counts)),na.rm=T),3), "\n")
  if (any(d>0,na.rm=T)) { w <- which(d>0); print(head(data.frame(id=sapply(O[w],`[[`,"id"), O=sapply(O[w],`[[`,"value"), V=sapply(R[w],`[[`,"value"), cO=sapply(O[w],`[[`,"convergence"), cV=sapply(R[w],`[[`,"convergence")), 12)) } }
