# Run from the checkout. The only inputs at optimization are the mask,
# responses, model and prior specification. Do not use a Python point.
stopifnot(getRversion()=="4.6.1",packageVersion("mirt")=="1.48")
root <- "validation/irt_recovery/"
src <- readLines(paste0(root,"verify.R"), encoding="UTF-8")
at <- function(s) { i <- grep(s,src,fixed=TRUE); stopifnot(length(i)==1); i }
eval(parse(text=src[seq_len(at("for(n in if")-1L)]))
setup <- src[at("M=jsonlite::fromJSON"):(at(" o=nlminb(")-1)]
setup <- setup[!grepl("earlier settings",setup,fixed=TRUE)]
fit <- src[at(" o=nlminb("):(at("comparison starts here")-1)]
run <- function(d) {
    n <- basename(d)
    meta <- jsonlite::read_json(file.path(d,"meta.json"))
    Sys.setenv(NATURAL=if(meta$natural) "1" else "")
    eval(parse(text=setup))
    t0 <- proc.time()
    outcome <- tryCatch({
        eval(parse(text=fit))
        stopifnot(all(is.finite(c(v,z$o,z$ll,z$g,I))),all(o$par>m$ulo | m$closed),
                  all(o$par<m$uhi))
        V <- if(any(act)) NULL else solve(I)
        list(ok=TRUE,parameters=v,objective=z$o,ll=z$ll,score=z$g,
             KKT=max(abs(z$g[fr]))/N,boundary=I(which(act)-1L),
             curvature=min(eigen(I,symmetric=TRUE,only.values=TRUE)$values),
             condition=kappa(I,exact=TRUE),stability=max(abs(I1-I2)/outer(D,D)),
             SE=if(is.null(V))NULL else sqrt(diag(V)),cov=V,
             code=o$convergence,message=o$message,iterations=o$iterations,
             evaluations=o$evaluations,initial=m$ust,optimizer_point=o$par,polish=k)
    },error=function(e)list(ok=FALSE,error=conditionMessage(e),
                            details=if(exists("o"))o else NULL))
    duration <- proc.time()-t0
    outcome$seconds <- as.list(duration[1:3])
    outcome$R <- R.version.string
    outcome$mirt <- as.character(packageVersion("mirt"))
    outcome$jsonlite <- as.character(packageVersion("jsonlite"))
    outcome$data <- meta$source
    outfile <- file.path(d,"reference.json")
    stopifnot(!file.exists(outfile))
    jsonlite::write_json(outcome,outfile,auto_unbox=TRUE,digits=NA,null="null")
    cat(n,outcome$ok,outcome$error,duration[1],"\n")
    flush.console()
}
paths <- list.dirs(arg[1],full.names=TRUE,recursive=FALSE)
stopifnot(length(paths)==43)
for(d in paths) {
    index <- jsonlite::read_json(file.path(d,"meta.json"))$index
    if(index %% as.integer(arg[3])==as.integer(arg[2])) run(d)
}
