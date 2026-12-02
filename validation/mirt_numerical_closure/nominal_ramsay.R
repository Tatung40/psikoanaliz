# Validation-only: exact ordinary-nominal representation for BETWEEN-item MNRM.
# Usage: Rscript nominal_between.R CASE_DIR preflight|fit REPO_ROOT
# No fit in preflight. Fit is opt-in, single-use, requires saved passing preflight.
args <- commandArgs(TRUE); stopifnot(length(args)==3L)
root <- normalizePath(args[1]); mode <- args[2]; repo <- normalizePath(args[3])
stopifnot(mode %in% c("preflight","fit"))
suppressPackageStartupMessages(library(mirt))
stopifnot(as.character(packageVersion("mirt"))=="1.48")
cfg <- jsonlite::fromJSON(file.path(root,"settings.json"))
stopifnot(cfg$model=="NRM",cfg$q==3L,cfg$n_categories==4L)
pattern <- as.matrix(cfg$pattern)
stopifnot(all(rowSums(pattern)==1L),all(pattern %in% c(0,1)))
Q <- ncol(pattern); C <- cfg$n_categories; J <- nrow(pattern)
dest <- file.path(root,paste0("nominal_ramsay_",mode))
reference <- file.path(repo,"validation/mirt_cfa_phase1/reference.R")
input_files <- c(file.path(root,c("settings.json","data.csv","integration.csv","trace.csv","ids.csv")),reference)
input_md5 <- as.character(tools::md5sum(input_files))
stopifnot(!anyNA(input_md5),!dir.exists(dest))
if(mode=="fit"){
 gate <- jsonlite::fromJSON(file.path(root,"NOMINAL_PREFLIGHT_PASS.json"))
 stopifnot(identical(gate$status,"PASS / NO FIT"),identical(gate$mirt,"1.48"),
           identical(as.character(unlist(gate$input_md5,use.names=FALSE)),input_md5))
}
reference <- file.path(repo,"validation/mirt_cfa_phase1/reference.R")
code <- paste(readLines(reference,warn=FALSE),collapse="\n")
replace_once <- function(old,new){
 positions <- gregexpr(old,code,fixed=TRUE)[[1]]
 stopifnot(length(positions)==1L,positions[1]>0)
 code <<- sub(old,new,code,fixed=TRUE)
}
# Preserve the original reference implementation for customGroup, GH, objective,
# bounds, data, scoring, reports, and stopping rules. Replace representation ONLY.
replace_once("out<-file.path(root,mode)","out<-file.path(root,paste0('nominal_ramsay_',mode))")
replace_once("type<-if(graded)'graded' else if(partial || nominal)'gpcm' else '2PL'",
             "type<-if(nominal)'nominal' else if(graded)'graded' else if(partial)'gpcm' else '2PL'")
replace_once("if(nominal)base$gpcm_mats<-lapply(seq_len(J),score_start)",
             "stopifnot(nominal,all(rowSums(pattern)==1L)) # no gpcm_mats")
replace_once("ak<-which(sv$item==colnames(dat)[i] & grepl('^ak',sv$name));stopifnot(length(ak)==C*Q,length(ds)==C)\n  M<-score_start(i);mask<-matrix(rep(pattern[i,]!=0,each=C),C,Q);mask[1,]<-FALSE\n  sv$value[ak]<-as.vector(M);sv$est[ak]<-as.vector(mask);sv$lbound[ak]<- -5;sv$ubound[ak]<-5",
             "ak<-which(sv$item==colnames(dat)[i] & grepl('^ak',sv$name));stopifnot(length(ak)==C,length(ds)==C)\n  M<-score_start(i);axis<-which(pattern[i,]!=0)\n  sv$value[ak]<-M[,axis];sv$est[ak]<-c(FALSE,rep(TRUE,C-1));sv$lbound[ak]<- -5;sv$ubound[ak]<-5")
replace_once("sv$value[ak]<-as.vector(as.matrix(warm[rows,paste0('a',seq_len(Q)),drop=FALSE]));sv$value[ds]<-warm$d[rows]",
             "sv$value[ak]<-warm[[paste0('a',which(pattern[i,]!=0))]][rows];sv$value[ds]<-warm$d[rows]")
replace_once("if(mode!='fit')sv$est[]<-FALSE",
             "nominal_registered_free<-sum(sv$est)\nif(mode!='fit')sv$est[]<-FALSE")
replace_once("algorithm=if(nominal)'NLOPT_LN_BOBYQA' else 'NLOPT_LD_SLSQP'",
             "algorithm='NLOPT_LD_SLSQP'")
replace_once("value<-matrix(final$value[ak],C,Q)[2,j]",
             "value<-final$value[ak][2L]")
replace_once("M<-matrix(canon$value[ak],C,Q);canon$value[ak]<-as.vector(sweep(M,2,orientation,'*'))",
             "axis<-which(pattern[i,]!=0);canon$value[ak]<-canon$value[ak]*orientation[axis]")
replace_once("M<-sweep(matrix(final$value[ak],C,Q),2,a,'*')",
             "M<-outer(final$value[ak],a)")
replace_once("'R nloptr BOBYQA: native matrix score derivatives are absent in mirt 1.48'",
             "'R native nominal / fixed between-item a / free nonreference ak / nloptr SLSQP'")
replace_once("opts<-c(base,list(pars=sv,method='EM',SE=FALSE,accelerate='none',TOL=cfg$tol,technical=technical))",
             "opts<-c(base,list(pars=sv,method='EM',SE=FALSE,accelerate=if(mode=='fit')'Ramsay' else 'none',TOL=cfg$tol,technical=technical))")
replace_once("fit<-do.call(mirt,opts);final<-mod2values(fit);write.csv(final,file.path(out,'raw_parameters.csv'),row.names=FALSE)",
"fit<-do.call(mirt,opts);final<-mod2values(fit)
saveRDS(fit,file.path(out,'native_fit.rds'))
write.csv(final,file.path(out,'native_raw_parameters.csv'),row.names=FALSE)
history<-extract.mirt(fit,'EMhistory')
write.csv(history,file.path(out,'EMhistory.csv'),row.names=FALSE)
jsonlite::write_json(list(converged=extract.mirt(fit,'converged'),iterations=extract.mirt(fit,'iterations'),logLik=extract.mirt(fit,'logLik'),acceleration='Ramsay'),file.path(out,'native_fit_status.json'),auto_unbox=TRUE,digits=NA)
stopifnot(all(is.finite(final$value)),all(final$value>=final$lbound),all(final$value<=final$ubound),all(final$value[!sv$est]==sv$value[!sv$est]))
write.csv(final,file.path(out,'raw_parameters.csv'),row.names=FALSE)")
env <- new.env(parent=globalenv());env$phase1_args<-c(root,mode)
began <- proc.time()[3]
result <- tryCatch({
 eval(parse(text=code),envir=env)
 stopifnot(env$nominal_registered_free==J*2*(C-1)+Q*(Q-1)/2)
 list(status="EXECUTED",mode=mode,seconds=unname(proc.time()[3]-began),
      mirt=as.character(packageVersion("mirt")),R=R.version.string,
      reference_md5=unname(tools::md5sum(reference)),
      registered_free=env$nominal_registered_free,new_R_calibrations=as.integer(mode=="fit"))
},error=function(e)list(status="FAIL",error=conditionMessage(e),mode=mode,
                       seconds=unname(proc.time()[3]-began)))
dir.create(dest,recursive=TRUE,showWarnings=FALSE)
jsonlite::write_json(result,file.path(dest,"execution.json"),auto_unbox=TRUE,pretty=TRUE,digits=NA)
if(result$status=="FAIL")stop(result$error)
if(mode=="fit")quit(status=0L)
# Compare against ACTUAL archived matrix-score R preflight, never Python as R.
criteria <- jsonlite::fromJSON(file.path(repo,"validation/mirt_stage1/criteria.json"))
checks <- list()
compare_csv <- function(name,column,tolerance,keys=NULL){
 old <- read.csv(file.path(root,"preflight",name),check.names=FALSE)
 new <- read.csv(file.path(dest,name),check.names=FALSE)
 stopifnot(nrow(old)==nrow(new))
 if(!is.null(keys))for(k in keys)stopifnot(identical(as.character(old[[k]]),as.character(new[[k]])))
 delta <- max(abs(as.matrix(old[,column,drop=FALSE])-as.matrix(new[,column,drop=FALSE])))
 stopifnot(is.finite(delta),delta<=tolerance)
 checks[[name]] <<- list(max_absolute=delta,tolerance=tolerance,status="PASS")
}
compare_csv("probabilities.csv","Probability",criteria$mapping_probability,c("Node","Item","Category"))
compare_csv("information.csv","Information",criteria$mapping_information,c("Node","Item","Row","Column"))
compare_csv("prior.csv","weight",criteria$mapping_prior_mass)
compare_csv("eap.csv",c(paste0("F",1:Q),paste0("SD",1:Q)),
            min(criteria$calibration_EAP,criteria$calibration_posterior_SD),"ID")
# Check native nominal category-slope/intercept derivatives of the actual
# complete-data EM objective, with deterministic fractional counts; NO M-step.
# Existing derivative gates: atol2e-6, rtol2e-5; two central-difference steps.
derivative_rows <- list();theta <- env$nodes
for(i in seq_len(J)){
 item <- extract.item(env$fit,i)
 stopifnot(inherits(item,"nominal"),!item@mat)
 counts <- outer(seq_len(nrow(theta)),seq_len(C),function(r,c)1+.2*sin(r*c))
 item@dat <- counts
 free <- c(rep(FALSE,Q),FALSE,rep(TRUE,C-1),FALSE,rep(TRUE,C-1))
 stopifnot(length(free)==length(item@par))
 item@est <- free
 native <- mirt:::Deriv(item,Theta=theta,estHess=FALSE)$grad/nrow(theta)
 objective <- function(par){
  changed<-item;changed@par<-par
  sum(counts*log(probtrace(changed,theta)))/nrow(theta)
 }
 for(h in c(1e-5,5e-6))for(k in which(free)){
  plus<-minus<-item@par;plus[k]<-plus[k]+h;minus[k]<-minus[k]-h
  finite <- (objective(plus)-objective(minus))/(2*h)
  err <- abs(native[k]-finite);limit <- 2e-6+2e-5*abs(finite)
  stopifnot(is.finite(err),err<=limit)
  derivative_rows[[length(derivative_rows)+1L]] <- data.frame(Item=i,
    Parameter=item@parnames[k],Step=h,Native=native[k],Finite=finite,
    Error=err,Limit=limit)
 }
}
derivatives <- do.call(rbind,derivative_rows)
write.csv(derivatives,file.path(dest,"derivative_checks.csv"),row.names=FALSE)
gate <- list(status="PASS / NO FIT",mirt="1.48",scope="3D between-item MNRM only",
 reference_md5=unname(tools::md5sum(reference)),checks=checks,
 input_md5=input_md5,derivative_max_absolute=max(derivatives$Error),derivative_rows=nrow(derivatives),
 registered_free=env$nominal_registered_free,new_R_calibrations=0L)
jsonlite::write_json(gate,file.path(root,"NOMINAL_PREFLIGHT_PASS.json"),
                    auto_unbox=TRUE,pretty=TRUE,digits=NA)
