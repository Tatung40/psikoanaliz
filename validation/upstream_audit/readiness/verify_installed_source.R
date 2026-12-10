# Exact source replacement, pinned mirt 1.48; no AST editing and no package rebuild.
phase <- commandArgs(TRUE)[2L]
stopifnot(phase %in% c("baseline","patched"))
if(phase=="patched") .libPaths(c(normalizePath("patched-lib"),.libPaths()))
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
dir.create("verification-output",showWarnings=FALSE)
id <- commandArgs(TRUE)[1L]
stopifnot(id %in% c("U3","U4"),as.character(packageVersion("mirt"))==if(phase=="patched")"1.48.7" else "1.48")
if(phase=="patched") stopifnot(identical(normalizePath(find.package("mirt")),normalizePath(file.path("patched-lib","mirt"))))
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
pats <- rbind(c(0,1,0,1,0,1),c(1,0,1,0,1,0))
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
stopifnot(all(is.finite(c(raw[,"F1"],p3[,"F1"],ref))),
          max(abs(raw[,"SE_F1"]-obs[,"SE_F1"]))<=1e-12,
          max(abs(raw[,"SE_F1"]-ref))>1e-4,
          max(abs(p3[,"SE_F1"]-ref))<=1e-10,
          max(abs(raw[,"F1"]-p3[,"F1"]))<=1e-8)
record("U3",list(unpatched_equals_observed=TRUE,
                original_expected_error=max(abs(raw[,"SE_F1"]-ref)),
                patched_expected_error=max(abs(p3[,"SE_F1"]-ref)),
                theta_gap=max(abs(raw[,"F1"]-p3[,"F1"]))))

    } else if(id=="U4") {
J <- 6L
dat <- as.matrix(expand.grid(rep(list(0:1),J)))
# U4: both endpoint labels have slopes strictly inside the category-slope range.
# The log likelihood is strictly concave: l''=-J Var_p(slope)<0.
# Its derivative has opposite limiting signs, hence a unique finite global maximum.
nd <- matrix(rep(0:3,12L),8L,J)
nom <- fixed(nd,"nominal",list(a1=1/3,ak0=0,ak1=-3,ak2=6,ak3=3,
                              d0=0,d1=.5,d2=1,d3=-.5))
np <- rbind(rep(0,J),rep(3,J))
if(phase=="baseline") {
    un <- fscores(nom,response.pattern=np,method="ML")
    saveRDS(un,"verification-output/U4_baseline.rds")
    return(invisible(NULL))
}
un <- readRDS("verification-output/U4_baseline.rds")
pa <- with_source_patch("U4",fscores(nom,response.pattern=np,method="ML"))
ref4 <- vapply(c(0L,3L),function(k) {
    ll <- function(t) sum(vapply(seq_len(J),function(j)
        log(probtrace(extract.item(nom,j),matrix(t,1L)))[1L,k+1L],numeric(1L)))
    z <- optimize(ll,c(-6,6),maximum=TRUE,tol=1e-10)
    stopifnot(abs(z$maximum)<5.9, z$objective>ll(-6),z$objective>ll(6))
    z$maximum
},numeric(1L))
ord <- fixed(dat,"2PL",list(a1=rep(1,J),d=rep(0,J),g=rep(0,J),u=rep(1,J)))
control <- with_source_patch("U4",fscores(ord,response.pattern=rbind(rep(0,J),rep(1,J)),method="ML"))
stopifnot(identical(as.numeric(un[,"F1"]),c(-Inf,Inf)),
          all(is.finite(pa[,"F1"])),max(abs(pa[,"F1"]-ref4))<=1e-5,
          identical(as.numeric(control[,"F1"]),c(-Inf,Inf)))
record("U4",list(unpatched_extremes=as.numeric(un[,"F1"]),patched=as.numeric(pa[,"F1"]),
                likelihood_reference=ref4,max_gap=max(abs(pa[,"F1"]-ref4)),ordinal_control=TRUE))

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
