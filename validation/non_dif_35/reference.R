# Independent cold calibration, then fixed-point mirt Oakes. No Python starts.
folder <- commandArgs(TRUE)[1]
suppressPackageStartupMessages({library(mirt); library(jsonlite); library(nloptr)})
stopifnot(as.character(packageVersion("mirt"))=="1.48",getRversion()=="4.6.1")
cfg <- fromJSON(file.path(folder,"input.json"))
J <- cfg$J
ix <- seq_len(J)
N <- cfg$N
four <- cfg$model=="4PL"
map <- cfg$estimation=="MAP"
K <- if(four) 4 else 3
dat <- as.matrix(read.csv(file.path(folder,"data.csv"),header=FALSE))
grid <- as.matrix(read.csv(file.path(folder,"gh.csv"),header=FALSE))
nodes <- grid[,1]
mass <- grid[,2]
stopifnot(all(dim(dat)==c(N,J)),length(nodes)==61,abs(sum(mass)-1)<1e-12)
out <- list(passed=FALSE,R=R.version.string,mirt="1.48",nloptr=as.character(packageVersion("nloptr")))
saveout <- function() write_json(out,file.path(folder,"reference.json"),digits=NA,
                                 auto_unbox=TRUE,matrix="rowmajor",na="string")
pat <- dat
pat[is.na(pat)] <- 2
code <- drop(pat %*% (3^(ix-1)))
uniqueCodes <- unique(code)
pat <- pat[!duplicated(code),,drop=FALSE]
freq <- tabulate(match(code,uniqueCodes),nbins=nrow(pat))
one <- 1*(pat==1)
zero <- 1*(pat==0)
objective <- function(v){
    a <- v[ix]; b <- v[J+ix]; g <- v[2*J+ix]
    u <- if(four) v[3*J+ix] else rep(1,J)
    t <- outer(nodes,b,"-")
    L <- plogis(sweep(t,2,a,"*"))
    B <- plogis(-sweep(t,2,a,"*"))
    P <- sweep(sweep(L,2,u-g,"*"),2,g,"+")
    Q <- sweep(sweep(B,2,u-g,"*"),2,1-u,"+")
    # Products stay representable on the registered designs. Fail on underflow.
    joint <- sweep(exp(tcrossprod(one,log(P))+tcrossprod(zero,log(Q))),2,mass,"*")
    marginal <- rowSums(joint)
    stopifnot(all(marginal>0))
    wf <- joint*(freq/marginal)
    w <- crossprod(wf,one)/P-crossprod(wf,zero)/Q
    U <- sweep(w*L*B,2,u-g,"*")
    score <- c(colSums(U*t),-a*colSums(U),colSums(w*B),if(four) colSums(w*L))
    ll <- sum(freq*log(marginal))
    prior <- 0
    pg <- ph <- rep(0,length(v))
    if(map){
        prior <- sum(dlnorm(a,0,.5,log=TRUE)+dnorm(b,0,2,log=TRUE)+dbeta(g,2,8,log=TRUE))
        if(four) prior <- prior+sum(dbeta(u,8,2,log=TRUE))
        pg <- c(-(1+4*log(a))/a,-b/4,1/g-7/(1-g),if(four) 7/u-1/(1-u))
        ph <- c((4*log(a)-3)/a^2,rep(-.25,J),-1/g^2-7/(1-g)^2,if(four) -7/u^2-1/(1-u)^2)
    }
    list(val=ll+prior,ll=ll,score=score+pg,raw=score,ph=ph,P=P)
}
# Four-point extrapolation also checks the coordinate Jacobian.
diffmat <- function(fun,v,h){
    first <- function(i){
        e <- rep(0,length(v)); e[i] <- h*max(1,abs(v[i]))
        (fun(v+e)-fun(v-e))/(2*e[i])
    }
    do.call(cbind,lapply(seq_along(v),first))
}
info <- function(v){
    score <- function(z) objective(z)$score
    A <- -diffmat(score,v,1e-4)
    B <- -diffmat(score,v,5e-5)
    H <- (4*B-A)/3
    I <- (H+t(H))/2
    den <- sqrt(outer(diag(I),diag(I)))
    list(I=I,stability=max(abs(A-B)/den),skew=max(abs(H-t(H))/den))
}
condition <- function(I){
    e <- eigen(I,symmetric=TRUE,only.values=TRUE)$values
    stopifnot(min(e)>0)
    max(e)/min(e)
}
lo <- rep(c(.1,-6,0,.5)[1:K],each=J)
hi <- rep(c(5,6,.5,1)[1:K],each=J)
cold <- rep(c(1,0,.2,.8)[1:K],each=J)
idx <- (2*J+1):(K*J)
decode <- function(z){if(map) z[idx] <- plogis(z[idx]); z}
encode <- function(z){if(map) z[idx] <- qlogis(z[idx]); z}
fg <- function(z){
    p <- decode(z)
    o <- objective(p)
    s <- o$score
    if(map) s[idx] <- s[idx]*p[idx]*(1-p[idx])
    list(objective=-o$val/N,gradient=-s/N)
}
opt <- nloptr(encode(cold),eval_f=fg,lb=encode(lo),ub=encode(hi),
              opts=list(algorithm="NLOPT_LD_SLSQP",maxeval=5000,xtol_rel=1e-12,ftol_rel=0))
v <- decode(opt$solution)
out$optimizer <- list(code=opt$status,message=opt$message,iterations=opt$iterations,point=v)
saveout()
stopifnot(opt$status %in% 1:4)
for(i in 0:10){
    o <- objective(v)
    out$R_KKT <- max(abs(o$score))/N
    out$R_point <- v
    out$R_LL <- o$ll
    out$R_objective <- o$val
    out$steps <- i
    saveout()
    stopifnot(min(v-lo,hi-v)>1e-4,!four || min(v[3*J+ix]-v[2*J+ix])>.05)
    I <- info(v)
    out$condition <- condition(I$I)
    out$stability <- I$stability
    out$skew <- I$skew
    if(out$R_KKT<=1e-9) break
    stopifnot(i<10)
    step <- solve(I$I,o$score)
    trial <- v+step
    stopifnot(min(trial-lo,hi-trial)>0,objective(trial)$val>=o$val)
    v <- trial
}
out$cov <- unname(solve(I$I))
saveout()
stopifnot(out$condition<=1e8,out$stability<=.001,out$skew<=.001)
# Independent R point above is immutable before importing the Python solution.
p <- scan(file.path(folder,"point.txt"),quiet=TRUE)
op <- objective(p)
sv <- mirt(dat,1,itemtype=cfg$model,pars="values",verbose=FALSE)
fields <- c("a1","d","g","u")[1:K]
order <- unlist(lapply(fields,function(key) which(sv$name==key)))
stopifnot(length(order)==K*J,all(sv$est[order]),sum(sv$est)==length(order))
physical <- function(z)c(z[ix],-z[ix]*z[J+ix],z[idx])
native <- function(z){b <- physical(z); b[idx] <- qlogis(b[idx]); b}
sv$value[order] <- physical(p)
args <- list(data=dat,model=1,itemtype=cfg$model,pars=sv,quadpts=61,TOL=NaN,
             verbose=FALSE,technical=list(info_if_converged=FALSE,customTheta=matrix(nodes),
             customPriorFun=function(Theta,Etable) mass))
clean <- do.call(mirt,args)
out$center <- max(abs(mod2values(clean)$value-sv$value))
out$P <- unname(sapply(ix,function(j) probtrace(extract.item(clean,j),matrix(nodes))[,2]))
out$R_prob_gap <- max(abs(out$P-op$P))
out$mirt_LL <- as.numeric(extract.mirt(clean,"logLik"))
out$R_ll_gap <- abs(out$mirt_LL-op$ll)
out$common_objective <- op$val
A <- diag(length(p))
A[cbind(J+ix,ix)] <- -p[J+ix]
A[cbind(J+ix,J+ix)] <- -p[ix]
A[cbind(idx,idx)] <- 1/(p[idx]*(1-p[idx]))
out$Jacobian <- max(abs(A-(4*diffmat(native,p,5e-6)-diffmat(native,p,1e-5))/3))
saveout()
stopifnot(out$center<=1e-12,out$R_prob_gap<=1e-10,out$R_ll_gap<=1e-6,out$Jacobian<=1e-8)
fit <- do.call(mirt,c(args,list(SE=TRUE,SE.type="Oakes")))
V <- extract.mirt(fit,"vcov")
ids <- as.integer(sub("^.*[.]","",rownames(V)))
pos <- match(sv$parnum[order],ids)
stopifnot(!anyNA(pos),nrow(V)==length(p),all(is.finite(V)))
out$Oakes_center <- max(abs(extract.mirt(fit,"parvec")[pos]-native(p)))
out$postSE_drift <- max(abs(mod2values(fit)$value-sv$value))
out$native_cov <- unname(V[pos,pos])
saveout()
# -D² l(eta(v)) = A' I_eta A - sum score_eta D² eta
score <- solve(t(A),op$raw)
H <- crossprod(A,solve(out$native_cov,A))-diag(op$ph)
H[cbind(ix,J+ix)] <- H[cbind(ix,J+ix)]+score[J+ix]
H[cbind(J+ix,ix)] <- H[cbind(J+ix,ix)]+score[J+ix]
H[cbind(idx,idx)] <- H[cbind(idx,idx)]-score[idx]*(2*p[idx]-1)/(p[idx]*(1-p[idx]))^2
out$Oakes_condition <- condition(H)
out$Oakes_cov <- unname(solve(H))
out$passed <- out$Oakes_center<=1e-12 && out$Oakes_condition<=1e8
saveout()
