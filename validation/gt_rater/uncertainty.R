library(irrCAC)
stopifnot(packageVersion("irrCAC")=="1.4")
f <- list(fleiss_kappa=fleiss.kappa.raw,scott_pi=fleiss.kappa.raw,
          conger_kappa=conger.kappa.raw,gwet_ac1=gwet.ac1.raw,gwet_ac2=gwet.ac1.raw,
          brennan_prediger=bp.coeff.raw,percent_agreement=pa.coeff.raw,
          kripp_nominal=krippen.alpha.raw,kripp_interval=krippen.alpha.raw,kripp_ratio=krippen.alpha.raw)
a <- jsonlite::read_json("se.json")
check <- do.call(rbind,lapply(a,function(r){
    x <- read.csv(paste0(r$case,".csv"))
    w <- switch(r$method,gwet_ac2="quadratic",kripp_interval="quadratic",kripp_ratio="ratio","unweighted")
    e <- f[[r$method]](x,weights=w)$est
    interval <- as.numeric(strsplit(gsub("[()]","",e$conf.int),",")[[1]])
    data.frame(case=r$case,method=r$method,estimate=abs(e$coeff.val-r$estimate),
               se=abs(e$coeff.se-r$se),ci=max(abs(interval-unlist(r$ci95))))
}))
write.csv(check,"uncertainty.csv",row.names=FALSE)
print(sapply(check[,3:5],max))
stopifnot(max(check$estimate,check$se)<=5.1e-6,max(check$ci)<=.0005)
