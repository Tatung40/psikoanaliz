# Actual independent R probabilities/posteriors at archived coefficients; zero fits.
args<-commandArgs(TRUE);stopifnot(length(args)==2)
root<-args[1];repo<-args[2];e<-new.env(parent=globalenv());e$phase1_args<-c(root,"evaluate_saved")
source(file.path(repo,"validation/mirt_cfa_phase1/reference.R"),local=e)
stopifnot(e$meta$execution=="SAVED ESTIMATES / NO M-STEP")
lp<-matrix(0,nrow(e$dat),nrow(e$scoring))
for(i in seq_len(e$J)){
 p<-mirt::probtrace(mirt::extract.item(e$fit,i),e$scoring)
 stopifnot(all(is.finite(p)),all(p>0))
 lp<-lp+t(log(p[,as.integer(e$dat[,i])+1,drop=FALSE]))
}
write.csv(lp,file.path(e$out,"log_likelihood_batch.csv"),row.names=FALSE)
