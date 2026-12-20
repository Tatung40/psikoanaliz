# Two preregistered, explicitly labelled cross-starts, never independent cold-start evidence.
suppressPackageStartupMessages({library(mirt); library(jsonlite); library(nloptr)})
stopifnot(as.character(packageVersion('mirt')) == '1.48', getRversion() == '4.6.1')
args <- commandArgs(TRUE); source_dir <- args[1]; output_dir <- args[2]
input <- fromJSON(file.path(output_dir, 'cross_start_input.json'), simplifyVector=FALSE)
P <- fromJSON('validation/python_mirt_dif_joint/PROTOCOL.json')
out <- list()
for (entry in input) {
  k <- entry$row; scope <- unlist(entry$scope); names_y <- unlist(entry$items)
  d <- read.csv(file.path(source_dir, 'data_binary.csv'), check.names=FALSE)
  group <- c(R='reference', F0='F0', F1='F1')[d$G3]; keep <- group %in% scope
  y <- d[keep,names_y]; grp <- factor(group[keep], levels=scope)
  fs <- unlist(entry$free_slopes); fi <- unlist(entry$free_intercepts)
  full <- setdiff(names_y,union(fs,fi)); inv <- c(full,'free_means','free_var')
  sv <- multipleGroup(y,1,group=grp,itemtype=entry$model,invariance=inv,pars='values')
  cons <- list()
  for (item in setdiff(names_y,full)) for (nm in unique(sv$name[sv$item==item & sv$est])) {
    shared <- if(nm=='a1') !(item %in% fs) else if(nm=='d') !(item %in% fi) else TRUE
    pn <- sv$parnum[sv$item==item & sv$name==nm & sv$est]
    if(shared && length(pn)>1)cons[[length(cons)+1]] <- pn
  }
  for (g in scope) {
    c <- entry$coefficients[[g]]
    sv$value[sv$group==g & sv$name=='MEAN_1'] <- c$mean
    sv$value[sv$group==g & sv$name=='COV_11'] <- c$var
    for(j in seq_along(names_y)) {
      q <- c$items[[j]]; a <- unlist(q$discrimination); b <- unlist(q$difficulty)
      values <- c(a1=a,d=-a*b,g=unlist(q$guessing),u=if(entry$model=='4PL')unlist(q$upper) else 1)
      stopifnot(a>=.1,a<=5,abs(b)<=6,values['g']>=0,values['g']<=.5,values['u']>=.5,values['u']<=1)
      for(nm in names(values))sv$value[sv$group==g & sv$item==names_y[j] & sv$name==nm] <- values[nm]
    }
  }
  for(nm in c('a1','d','g','u','COV_11')) {
    ix <- sv$name==nm
    box <- switch(nm,a1=c(.1,5),d=c(-30,30),g=c(0,.5),u=c(.5,1),COV_11=exp(c(-14,14)))
    sv$lbound[ix] <- box[1]; sv$ubound[ix] <- box[2]
  }
  a_index <- sv$parnum[sv$item %in% names_y & sv$name=='a1']
  d_index <- sv$parnum[sv$item %in% names_y & sv$name=='d']
  stopifnot(length(a_index)==length(d_index))
  # The callback receives mirt's reduced M-step vector. Expand equality links
  # before imposing d=-a*b, |b|<=6. g/u bounds remain physical in sv.
  inequalities <- function(p,optim_args) {
    v <- optim_args$longpars; ix <- which(optim_args$est); v[ix] <- p
    M <- matrix(0,length(v),length(p)); M[cbind(ix,seq_along(p))] <- 1
    for(link in optim_args$constrain) {
      v[link[-1]] <- v[link[1]]
      M[link[-1],] <- matrix(rep(M[link[1],],each=length(link)-1),nrow=length(link)-1)
    }
    lo <- optim_args$LBOUND[ix]; hi <- optim_args$UBOUND[ix]
    il <- which(is.finite(lo)); iu <- which(is.finite(hi)); E <- diag(length(p))
    list(constraints=c(v[d_index]-6*v[a_index],-v[d_index]-6*v[a_index],lo[il]-p[il],p[iu]-hi[iu]),
         jacobian=rbind(M[d_index,,drop=FALSE]-6*M[a_index,,drop=FALSE],
                        -M[d_index,,drop=FALSE]-6*M[a_index,,drop=FALSE],-E[il,,drop=FALSE],E[iu,,drop=FALSE]))
  }
  record <- tryCatch({
    m <- multipleGroup(y,1,group=grp,itemtype=entry$model,invariance=inv,constrain=cons,pars=sv,
                       optimizer='nloptr',nloptr_args=list(eval_g_ineq=inequalities,
                       opts=list(algorithm='NLOPT_LD_SLSQP',xtol_rel=1e-10,maxeval=1000)),
                       quadpts=P$solver$n_quadpts,TOL=P$solver$tol,technical=list(NCYCLES=P$solver$max_iter),verbose=FALSE)
    cf <- coef(m,simplify=TRUE)
    coefs <- lapply(setNames(scope,scope),function(g)list(mean=unname(cf[[g]]$means[1]),var=unname(cf[[g]]$cov[1,1]),
      items=lapply(names_y,function(i)as.list(coef(m)[[g]][[i]][1,]))))
    for(g in scope)for(q in coefs[[g]]$items)stopifnot(q$a1>=.1-1e-6,q$a1<=5+1e-6,abs(q$d/q$a1)<=6+1e-6,q$g>=0,q$g<=.5+1e-6,q$u>=.5-1e-6,q$u<=1)
    stopifnot(extract.mirt(m,'nest')==entry$parameters)
    list(row=k,model=entry$model,start='Cross-start from bounded GH61 completion; not independent',
         loglik=extract.mirt(m,'logLik'),parameters=extract.mirt(m,'nest'),converged=extract.mirt(m,'converged'),
         iterations=extract.mirt(m,'iterations'),coefficients=coefs)
  },error=function(e)list(row=k,model=entry$model,error=conditionMessage(e)))
  out[[length(out)+1]] <- record
  writeLines(toJSON(out,auto_unbox=TRUE,digits=NA),file.path(output_dir,'r_cross_start.json'))
}
writeLines(c(R.version.string,paste('mirt',packageVersion('mirt')),paste('nloptr',packageVersion('nloptr'))),file.path(output_dir,'r_cross_versions.txt'))
