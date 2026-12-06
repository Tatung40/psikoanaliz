
suppressPackageStartupMessages({library(Rmpfr);library(jsonlite)})
out<-"validation-output/master/dif_precision";d<-fromJSON(file.path(out,"INPUT.json"));t<-proc.time()
records<-lapply(seq_len(nrow(d)),function(i){
 z<-d[i,];n<-mpfr(as.double(z$N),256);l0<-mpfr(as.double(z$LL_null),256);b<-mpfr(as.double(z$LL_restricted),256);a<-mpfr(as.double(z$LL_full),256)
 den<- -expm1(2*l0/n);r2<- -expm1(2*(l0-a)/n)/den;delta<-exp(2*(l0-b)/n)*(-expm1(2*(b-a)/n))/den
 c(as.list(z),list(R2=asNumeric(r2),delta_R2=asNumeric(delta)))
})
write_json(list(version=as.character(packageVersion("Rmpfr")),precision=256,CPU_seconds=unname(sum((proc.time()-t)[1:2])),rows=records,fits=0,MC=0),file.path(out,"R_RAW.json"),digits=NA,auto_unbox=TRUE,pretty=TRUE)
