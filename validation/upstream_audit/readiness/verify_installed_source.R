# Exact source replacement, pinned mirt 1.48; no AST editing and no package rebuild.
phase <- commandArgs(TRUE)[2L]
stopifnot(phase %in% c("baseline","patched"))
selected_lib <- if(phase=="patched")"patched-lib" else "baseline-lib"
.libPaths(c(normalizePath(selected_lib),.libPaths()))
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
dir.create("verification-output",showWarnings=FALSE)
id <- commandArgs(TRUE)[1L]
stopifnot(id=="U3",as.character(packageVersion("mirt"))=="1.48.7")
stopifnot(identical(normalizePath(find.package("mirt")),normalizePath(file.path(selected_lib,"mirt"))))
out <- list(id=id,phase=phase,mirt=as.character(packageVersion("mirt")),library=find.package("mirt"),passed=FALSE)
record <- function(name,value) {out[[name]] <<- value}
with_source_patch <- function(which,code) force(code) # patch already installed before loading
fixed <- function(data, type, values) {
    colnames(data) <- paste0("I",seq_len(ncol(data)))
    p <- mirt(data, 1, type, pars="values", verbose=FALSE)
    for(nm in names(values)) {
        ind <- which(p$name==nm)
        stopifnot(length(ind)>0L)
        p$value[ind] <- rep(values[[nm]], length.out=length(ind))
    }
    p$est[] <- FALSE
    stopifnot(!any(p$est))
    ans <- mirt(data, 1, type, pars=p, verbose=FALSE)
    q <- mod2values(ans)
    stopifnot(!any(q$est), isTRUE(all.equal(q$value,p$value,tolerance=1e-12,check.attributes=FALSE)))
    ans
}

run <- function() {
    if(id=="U3") {
# U3: heterogeneous fixed 3PL items, nonextreme patterns; expected and observed SE differ.
J <- 6L
dat <- as.matrix(expand.grid(rep(list(0:1),J)))
mod <- fixed(dat,"3PL",list(a1=c(.8,1.1,1.5,.9,1.3,1.7),
                           d=c(-1,.5,-.3,1,-.7,.2),g=rep(.2,J),u=rep(1,J)))
pats <- rbind(c(0,1,0,1,0,1),c(0,1,1,1,0,1))
# Validate the fixed fixture independently before invoking fscores: actual probtrace likelihood,
# finite interior maximum, positive observed curvature, SE below mirt's refusal threshold.
fixture <- lapply(seq_len(nrow(pats)),function(i) {
    ll <- function(t)sum(vapply(seq_len(J),function(j)
        log(probtrace(extract.item(mod,j),matrix(t,1L)))[1L,pats[i,j]+1L],numeric(1L)))
    z <- optimize(ll,c(-6,6),maximum=TRUE,tol=1e-10)
    h <- .001
    information <- -(ll(z$maximum+h)-2*ll(z$maximum)+ll(z$maximum-h))/h^2
    slope <- (ll(z$maximum+1e-5)-ll(z$maximum-1e-5))/(2e-5)
    stopifnot(abs(z$maximum)<5.9,z$objective>ll(-6),z$objective>ll(6),
              is.finite(information),information>0,1/sqrt(information)<30,abs(slope)<=1e-5)
    list(theta=z$maximum,logLik=z$objective,information=information,slope=slope)
})
out$fixture <<- fixture
if(phase=="baseline") {
    raw <- fscores(mod,response.pattern=pats,method="ML",expected.info=TRUE)
    obs <- fscores(mod,response.pattern=pats,method="ML",expected.info=FALSE)
    saveRDS(list(raw=raw,obs=obs),"verification-output/U3_baseline.rds")
    return(invisible(NULL))
}
base <- readRDS("verification-output/U3_baseline.rds")
raw <- base$raw; obs <- base$obs
p3 <- with_source_patch("U3",fscores(mod,response.pattern=pats,method="ML",expected.info=TRUE))
ref <- as.numeric(1/sqrt(testinfo(mod,matrix(p3[,"F1"]))))
out$raw <<- raw; out$patched <<- p3; out$expected_reference <<- ref
stopifnot(all(is.finite(c(raw[,"F1"],p3[,"F1"],ref))),
          max(abs(raw[,"SE_F1"]-obs[,"SE_F1"]))<=1e-12,
          max(abs(raw[,"SE_F1"]-ref))>1e-4,
          max(abs(p3[,"SE_F1"]-ref))<=1e-10,
          max(abs(raw[,"F1"]-p3[,"F1"]))<=1e-8)
record("U3",list(unpatched_equals_observed=TRUE,
                original_expected_error=max(abs(raw[,"SE_F1"]-ref)),
                patched_expected_error=max(abs(p3[,"SE_F1"]-ref)),
                theta_gap=max(abs(raw[,"F1"]-p3[,"F1"]))))

    }
}

ok <- tryCatch({run();out$passed<-TRUE;TRUE},error=function(e) {
    out$error <<- conditionMessage(e)
    out$call <<- paste(deparse(conditionCall(e)),collapse=" ")
    FALSE
})
write_json(out,paste0("verification-output/",id,"_",phase,".json"),auto_unbox=TRUE,digits=NA,pretty=TRUE)
cat(toJSON(out,auto_unbox=TRUE,digits=NA),"\n")
if(!ok)quit(status=1L)
