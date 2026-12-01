# Runtime amendment (recorded in REPORT.md): a second independent R process runs the named cases while the main batch
# is still calibrating 3D NRM. Same reference.R, same run_case duplicate refusal: each case is attempted exactly once.
args<-commandArgs(TRUE);stopifnot(length(args)>=3)
suppressPackageStartupMessages(library(mirt));stopifnot(as.character(packageVersion('mirt'))=='1.48')
root<-normalizePath(args[1]);ref<-normalizePath(args[2]);cases<-args[-(1:2)]
stopifnot(file.exists(file.path(root,'PREFLIGHT_COMPARISON_PASS')))
write_status<-function(path,value)jsonlite::write_json(value,path,auto_unbox=TRUE,pretty=TRUE,digits=NA)
run_case<-function(name,mode){
 folder<-file.path(root,name);out<-file.path(folder,mode);dir.create(out,recursive=TRUE,showWarnings=FALSE)
 if(file.exists(file.path(out,'execution.json')) || file.exists(file.path(out,'CALIBRATION_ATTEMPTED')))stop('Refusing duplicate R execution: ',name,'/',mode)
 env<-new.env(parent=globalenv());env$phase1_args<-c(folder,mode)
 stdout<-file(file.path(out,'stdout.log'),'wt');stderr<-file(file.path(out,'stderr.log'),'wt')
 sink(stdout);sink(stderr,type='message');began<-proc.time()[3]
 result<-tryCatch({sys.source(ref,envir=env);list(status='EXECUTED',seconds=unname(proc.time()[3]-began))},
                  error=function(e)list(status='FAIL',error=conditionMessage(e),seconds=unname(proc.time()[3]-began)))
 sink(type='message');sink();close(stdout);close(stderr)
 write_status(file.path(out,'execution.json'),result);result
}
res<-setNames(lapply(cases,run_case,mode='fit'),cases)
write_status(file.path(root,'R_PARALLEL_DONE.json'),res)
