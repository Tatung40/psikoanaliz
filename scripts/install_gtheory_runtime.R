# Build/CI provisioning only. Analysis code never installs packages.
args<-commandArgs(trailingOnly=TRUE)
mode<-if(length(args))args[1]else"runtime"
stopifnot(mode%in%c("runtime","validation"))
options(repos=c(CRAN="https://cloud.r-project.org"),Ncpus=2L)
desc<-function(package){
 d<-suppressWarnings(tryCatch(utils::packageDescription(package),error=function(e)NULL))
 if(is.list(d))d else list()
}
present<-function(package)!is.null(desc(package)$Version)
ensure<-function(packages){
 missing<-packages[!vapply(packages,present,TRUE)]
 if(length(missing))install.packages(missing,dependencies=NA)
}
# Previously validated direct installation, not pak lock resolution.
ensure(c("remotes","jsonlite"))
if(mode=="validation")ensure("glmmTMB")
pin<-function(package,repo,commit,version){
 d<-desc(package)
 if(is.null(d$Version)||package_version(d$Version)!=package_version(version)||!identical(d$RemoteSha,commit)){
  remotes::install_github(paste0(repo,"@",commit),dependencies=NA,upgrade="never")
 }
 d<-desc(package)
 stopifnot(package_version(d$Version)==package_version(version),identical(d$RemoteSha,commit))
}
pin("lme4","cran/lme4","4370052c3e7b5a6d66480ee5c652a5f1d5a2eb89","2.1-0")
if(mode=="validation"){
 # The configured resolver did not index gtheory; retain the inspected API.
 pin("gtheory","cran/gtheory","505281bcd38f9b85e976c1cf3c8c1ebbcce88434","0.1.2")
}
needed<-c("lme4","jsonlite",if(mode=="validation")c("gtheory","glmmTMB"))
stopifnot(all(vapply(needed,requireNamespace,TRUE,quietly=TRUE)))
stopifnot(getNamespaceVersion("lme4")==package_version("2.1-0"))
versions<-setNames(lapply(c(needed,"Matrix","Rcpp","RcppEigen"),function(p)as.character(packageVersion(p))),
                   c(needed,"Matrix","Rcpp","RcppEigen"))
cat("GTHEORY_RUNTIME=",jsonlite::toJSON(list(R=R.version.string,mode=mode,
    lme4_source=desc("lme4")$RemoteSha,versions=versions),auto_unbox=TRUE),"\n",sep="")
