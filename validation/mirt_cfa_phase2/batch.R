# Exactly one independent R invocation for all registered Phase 2 cases; no automatic refits.
args<-commandArgs(TRUE);stopifnot(length(args)==2)
suppressPackageStartupMessages(library(mirt));stopifnot(as.character(packageVersion('mirt'))=='1.48')
root<-normalizePath(args[1]);ref<-normalizePath(args[2])
models<-jsonlite::fromJSON(file.path(root,"cases.json"))
write_status<-function(path,value)jsonlite::write_json(value,path,auto_unbox=TRUE,pretty=TRUE,digits=NA)
run_case<-function(name,mode){
 folder<-file.path(root,name);out<-file.path(folder,mode);dir.create(out,recursive=TRUE,showWarnings=FALSE)
 if(file.exists(file.path(out,'execution.json')))stop('Refusing duplicate R execution: ',name,'/',mode)
 env<-new.env(parent=globalenv());env$phase1_args<-c(folder,mode)
 stdout<-file(file.path(out,'stdout.log'),'wt');stderr<-file(file.path(out,'stderr.log'),'wt')
 sink(stdout);sink(stderr,type='message');began<-proc.time()[3]
 result<-tryCatch({sys.source(ref,envir=env);list(status='EXECUTED',seconds=unname(proc.time()[3]-began))},
                  error=function(e)list(status='FAIL',error=conditionMessage(e),seconds=unname(proc.time()[3]-began)))
 sink(type='message');sink();close(stdout);close(stderr)
 write_status(file.path(out,'execution.json'),result);result
}
pre<-setNames(lapply(models,run_case,mode='preflight'),models)
write_status(file.path(root,'R_PREFLIGHT_DONE.json'),pre)
if(any(vapply(pre,function(x)x$status!='EXECUTED',TRUE)))quit(status=2)
began<-Sys.time()
while(!file.exists(file.path(root,'PREFLIGHT_COMPARISON_PASS'))){
 if(file.exists(file.path(root,'STOP')) || difftime(Sys.time(),began,units='secs')>3600)quit(status=3)
 Sys.sleep(.2)
}
fits<-setNames(lapply(models,run_case,mode='fit'),models)
write_status(file.path(root,'R_BATCH_DONE.json'),fits)
quit(status=if(any(vapply(fits,function(x)x$status!='EXECUTED',TRUE)))1 else 0)
