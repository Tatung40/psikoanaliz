# Only previously unverified fixes. Deterministic fixed objects; no item estimation or simulation.
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
out <- list(mirt=as.character(packageVersion("mirt")), item_calibrations=0L, simulations=0L)
dir.create("verification-output", showWarnings=FALSE)
# Top-level failures are NOT caught; Actions must fail.
record <- function(id, value) {
    out[[id]] <<- value
    write_json(out, "verification-output/remaining.json", auto_unbox=TRUE, digits=NA, pretty=TRUE)
    cat(id, " verified\n")
}
edit <- function(e, rule) {
    if(is.call(e)) for(i in seq_along(e)[-1L])
        if(!identical(e[[i]], quote(expr=))) e[[i]] <- edit(e[[i]], rule)
    rule(e) # postorder: never revisit nodes inserted by a repair
}
method0 <- methods::selectMethod("fscores.internal", "SingleGroupClass")
patch_method <- function(rule) {
    f <- as.function(c(as.list(formals(method0)), list(body(method0))), envir=environment(method0))
    hits <- 0L
    body(f) <- edit(body(f), function(e) {
        r <- rule(e)
        if(!identical(r,e)) hits <<- hits+1L
        r
    })
    stopifnot(hits == 1L)
    f
}
with_patch <- function(f, code) {
    ns <- asNamespace("mirt")
    methods::setMethod("fscores.internal", "SingleGroupClass", definition=f, where=ns)
    on.exit(methods::setMethod("fscores.internal", "SingleGroupClass", definition=method0, where=ns))
    force(code)
}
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
# U3: heterogeneous fixed 3PL items, nonextreme patterns; expected and observed SE differ.
J <- 6L
dat <- as.matrix(expand.grid(rep(list(0:1),J)))
mod <- fixed(dat,"3PL",list(a1=c(.8,1.1,1.5,.9,1.3,1.7),
                           d=c(-1,.5,-.3,1,-.7,.2),g=rep(.2,J),u=rep(1,J)))
pats <- rbind(c(0,1,0,1,0,1),c(1,0,1,0,1,0))
raw <- fscores(mod,response.pattern=pats,method="ML",expected.info=TRUE)
obs <- fscores(mod,response.pattern=pats,method="ML",expected.info=FALSE)
u3 <- patch_method(function(e) {
    if(is.call(e) && identical(e[[1L]],as.name("fscores")) &&
       "response.pattern" %in% names(e) && is.null(e[["response.pattern"]]) &&
       identical(e[["item_weights"]],as.name("item_weights")) &&
       !("expected.info" %in% names(e))) e$expected.info <- as.name("expected.info")
    e
})
p3 <- with_patch(u3,fscores(mod,response.pattern=pats,method="ML",expected.info=TRUE))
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
# U4: both endpoint labels have slopes strictly inside the category-slope range.
# The log likelihood is strictly concave: l''=-J Var_p(slope)<0.
# Its derivative has opposite limiting signs, hence a unique finite global maximum.
nd <- matrix(rep(0:3,12L),8L,J)
nom <- fixed(nd,"nominal",list(a1=1/3,ak0=0,ak1=-3,ak2=6,ak3=3,
                              d0=0,d1=.5,d2=1,d3=-.5))
u4 <- patch_method(function(e) {
    if(identical(e,quote(scores[allmcat,] <- Inf)))
        return(quote({
            if("nominal" %in% extract.mirt(object,"itemtype")) {
                allzero[] <- FALSE
                allmcat[] <- FALSE
            }
            scores[allmcat,] <- Inf
        }))
    e
})
np <- rbind(rep(0,J),rep(3,J))
un <- fscores(nom,response.pattern=np,method="ML")
pa <- with_patch(u4,fscores(nom,response.pattern=np,method="ML"))
ref4 <- vapply(c(0L,3L),function(k) {
    ll <- function(t) sum(vapply(seq_len(J),function(j)
        log(probtrace(extract.item(nom,j),matrix(t,1L)))[1L,k+1L],numeric(1L)))
    z <- optimize(ll,c(-6,6),maximum=TRUE,tol=1e-10)
    stopifnot(abs(z$maximum)<5.9, z$objective>ll(-6),z$objective>ll(6))
    z$maximum
},numeric(1L))
ord <- fixed(dat,"2PL",list(a1=rep(1,J),d=rep(0,J),g=rep(0,J),u=rep(1,J)))
control <- with_patch(u4,fscores(ord,response.pattern=rbind(rep(0,J),rep(1,J)),method="ML"))
stopifnot(identical(as.numeric(un[,"F1"]),c(-Inf,Inf)),
          all(is.finite(pa[,"F1"])),max(abs(pa[,"F1"]-ref4))<=1e-5,
          identical(as.numeric(control[,"F1"]),c(-Inf,Inf)))
record("U4",list(unpatched_extremes=as.numeric(un[,"F1"]),patched=as.numeric(pa[,"F1"]),
                likelihood_reference=ref4,max_gap=max(abs(pa[,"F1"]-ref4)),ordinal_control=TRUE))
# U5: reuse the successful deterministic legacy fixture; run ONLY its previously untested patch.
fixture <- readLines("../../global_output_closure/third_tam_helper_repro.R",warn=FALSE)
fixture[grep('^source\\(',fixture)] <- 'source("submission/TAM_legacy_fixed.R")'
txt <- paste(fixture,collapse="\n")
old <- "gap>1e-6,abs(forward$Infit_t-correct_t)>1e-6,abs(reverse$Infit_t-correct_t)>1e-6"
new <- "gap<=1e-12,abs(forward$Infit_t-correct_t)<=1e-12,abs(reverse$Infit_t-correct_t)<=1e-12"
stopifnot(grepl(old,txt,fixed=TRUE))
txt <- sub(old,new,txt,fixed=TRUE)
# Remove the old failure-report emitter; retain fixture construction and all meaningful assertions.
txt <- strsplit(txt,'out<-sprintf',fixed=TRUE)[[1L]][1L]
env <- new.env(parent=globalenv())
eval(parse(text=txt),env)
record("U5",list(scope="legacy helper ONLY; no demonstrated compiled public API defect",
                patched=env$forward$Infit_t,independent=env$correct_t,
                order_gap=env$gap,reference_gap=abs(env$forward$Infit_t-env$correct_t)))
cat("REMAINING_VERIFIED=",toJSON(out,auto_unbox=TRUE,digits=NA),"\n",sep="")
