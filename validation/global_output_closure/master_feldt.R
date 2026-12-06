
suppressPackageStartupMessages({library(psych);library(jsonlite)})
stopifnot(as.character(packageVersion("psych"))=="2.6.9")
out<-"validation-output/master/feldt";dir.create(out,recursive=TRUE,showWarnings=FALSE);t<-proc.time()
d<-expand.grid(alpha=c(.2,.7,.95),N=c(30L,100L,500L),k=c(3L,10L,20L),level=c(.9,.95))
rows<-lapply(seq_len(nrow(d)),function(i){z<-d[i,];r<-psych::alpha.ci(z$alpha,z$N,z$k,p.val=1-z$level,digits=15);c(as.list(z),list(lower=as.numeric(r$lower.ci),upper=as.numeric(r$upper.ci)))})
write_json(list(package=as.character(packageVersion("psych")),source="f0e9e6f5beeaf5206c2b846f45a94edabb294d76",rows=rows,CPU_seconds=unname(sum((proc.time()-t)[1:2])),new_calibrations=0,MC=0),file.path(out,"R_RAW.json"),digits=NA,auto_unbox=TRUE,pretty=TRUE)
