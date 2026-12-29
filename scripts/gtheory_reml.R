# Original validation/application bridge; no facet/GPL implementation copied.
# Rscript gtheory_reml.R data.csv '<whitelisted design>' output-dir [none|profile]
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args) %in% 4:5, args[4] %in% c('none','profile'))
level <- if (length(args)==5L) as.numeric(args[5]) else .95
stopifnot(is.finite(level), level > .5, level < 1)
if (!requireNamespace('lme4', quietly=TRUE) || !requireNamespace('jsonlite', quietly=TRUE))
  stop('R lme4 2.1-0 ve jsonlite gereklidir; otomatik paket kurulmaz.')
if (utils::packageVersion('lme4') != package_version('2.1-0')) stop('Unvalidated lme4 version')
specs <- list('p x i'=c('p','i'), 'p x r'=c('p','r'),
              'p x i x r'=c('p','i','r','p:i','p:r','i:r'),
              'p x (r:i)'=c('p','i','i:r','p:i'),
              'p x (i:r)'=c('p','r','r:i','p:r'))
residuals <- c('p x i'='p:i','p x r'='p:r','p x i x r'='p:i:r',
               'p x (r:i)'='p:i:r','p x (i:r)'='p:r:i')
design <- args[2]
structured <- startsWith(design,'json:')
fixed_terms <- character()
if(structured) {
  plan <- jsonlite::fromJSON(substring(design,6))
  terms <- plan$random_terms; residual_name <- plan$residual; fixed_terms <- plan$fixed_terms
  stopifnot(length(terms)>0,all(grepl('^[a-z][a-z0-9]*(:[a-z][a-z0-9]*)*$',terms)),
    all(grepl('^[a-z][a-z0-9]*(:[a-z][a-z0-9]*)*$',fixed_terms)),
    length(plan$facets)>=2,length(plan$facets)<=5,all(grepl('^[a-z][a-z0-9]*$',plan$facets)))
} else {
  if (!design %in% names(specs)) stop('Unsupported design')
  terms <- specs[[design]]; residual_name <- residuals[[design]]
}
d <- read.csv(args[1], check.names=FALSE)
for (f in if(structured)plan$facets else intersect(c('p','i','r'), names(d))) d[[f]] <- factor(d[[f]])
stopifnot(!anyNA(d), all(is.finite(d$score)))
formula <- stats::as.formula(paste('score ~ 1 +', paste(c(fixed_terms,paste0('(1|',terms,')')),collapse=' + ')))
fit <- lme4::lmer(formula, data=d, REML=TRUE,
                 control=lme4::lmerControl(optimizer='bobyqa', optCtrl=list(maxfun=100000),
                   calc.derivs=if (structured && length(terms)>=10L) TRUE else NULL))
component_name <- function(g) {
  if (g=='Residual') return(residual_name)
  for (t in terms) if (setequal(strsplit(g,':',fixed=TRUE)[[1]], strsplit(t,':',fixed=TRUE)[[1]])) return(t)
  stop('Unknown variance group: ',g)
}
vc <- as.data.frame(lme4::VarCorr(fit)); vc <- vc[is.na(vc$var2),]
variance <- data.frame(source=vapply(as.character(vc$grp),component_name,''), Variance=vc$vcov)
variance <- variance[match(c(terms,residual_name),variance$source),]
stopifnot(!anyNA(variance), all(variance$Variance >= 0))
dir.create(args[3],recursive=TRUE,showWarnings=FALSE)
write.csv(variance,file.path(args[3],'variance.csv'),row.names=FALSE)
info <- fit@optinfo; H <- info$derivs$Hessian; grad <- info$derivs$gradient
ev <- if (is.matrix(H)) eigen(H,symmetric=TRUE,only.values=TRUE)$values else NA_real_
hessian_pd <- all(is.finite(ev)) && min(ev)>0
scaled <- if (hessian_pd) as.numeric(solve(chol(H),grad)) else NA_real_
messages <- info$conv$lme4$messages
converged <- (is.null(info$conv$opt) || all(info$conv$opt==0)) && length(messages)==0
diag <- list(converged=converged, singular=lme4::isSingular(fit,tol=1e-4),
             hessian_pd=hessian_pd, hessian_min=if(hessian_pd) min(ev) else NULL,
             max_scaled_gradient=if(all(is.finite(scaled))) max(abs(scaled)) else NULL,
             optimizer='bobyqa', messages=as.list(messages),
             boundary_components=as.list(variance$source[variance$Variance <= .Machine$double.eps]),
             intercept=as.numeric(lme4::fixef(fit)[1]), logLik=as.numeric(logLik(fit)),
             AIC=AIC(fit), BIC=BIC(fit), observations=nrow(d), REML=TRUE,
             intercept_variance=if(!structured) as.numeric(stats::vcov(fit)[1,1]) else NULL,
             fixed_rank=qr(lme4::getME(fit,'X'))$rank,
             formula=paste(deparse(formula),collapse=''),
             versions=list(R=R.version.string,lme4=as.character(packageVersion('lme4')),
                           lme4_DESCRIPTION=utils::packageDescription('lme4')$Version,
                           Matrix=as.character(packageVersion('Matrix')),jsonlite=as.character(packageVersion('jsonlite'))))
# Do not supersede a refusal in the registered 8-person audit.
registered <- design=="p x (i:r)" && nrow(d) %in% c(93,96) &&
  nlevels(d$p)==8 && nlevels(d$i)==12 && nlevels(d$r)==3
face <- function() {
  if (any(info$conv$opt!=0) || any(!grepl("boundary .*singular",messages)))
    stop("Full fit optimizer failure")
  labels <- vapply(names(lme4::getME(fit,"cnms")),component_name,"")
  zero <- unname(labels[abs(lme4::getME(fit,"theta")) < 1e-4])
  keep <- setdiff(terms,zero)
  if (!length(zero) || !"p" %in% keep) stop("No eligible variance face")
  reduced <- as.formula(paste("score ~ 1 +",paste0("(1|",keep,")",collapse=" + ")))
  red <- lme4::lmer(reduced, data=d, REML=TRUE,
    control=lme4::lmerControl(optimizer="bobyqa",calc.derivs=TRUE,optCtrl=list(maxfun=100000)))
  opt <- red@optinfo
  eig <- eigen(opt$derivs$Hessian,symmetric=TRUE,only.values=TRUE)$values
  stopifnot(!length(opt$conv$lme4$messages), !any(opt$conv$opt!=0),
            !lme4::isSingular(red,tol=1e-4), all(is.finite(eig)), min(eig)>0,
            max(eig)/min(eig)<=1e8, length(opt$derivs$gradient)==length(keep),
            max(abs(opt$derivs$gradient))/nrow(d)<=1e-5)
  v <- as.data.frame(lme4::VarCorr(red))
  value <- setNames(numeric(length(terms)+1L), c(terms,residual_name))
  value[vapply(as.character(v$grp),component_name,"")] <- v$vcov
  list(regular=TRUE, zero=as.list(zero), variance=as.list(value),
       logLik=as.numeric(logLik(red)), intercept=as.numeric(lme4::fixef(red)[1]),
       intercept_variance=as.numeric(stats::vcov(red)[1,1]))
}
if (diag$singular && !structured && !registered)
  diag$face <- tryCatch(face(),error=function(e) list(regular=FALSE,reason=conditionMessage(e)))
jsonlite::write_json(diag,file.path(args[3],'diagnostics.json'),auto_unbox=TRUE,pretty=TRUE,na='null',digits=16)
re <- lme4::ranef(fit,condVar=TRUE)
rr <- do.call(rbind,lapply(names(re),function(g) {
  x <- re[[g]]; variance <- as.numeric(attr(x,'postVar')[1,1,])
  if(any(!is.finite(variance)) || any(variance < 0)) stop('Invalid conditional random-effect variance')
  data.frame(term=component_name(g),level=rownames(x),deviation=x[[1]],conditional_sd=sqrt(variance))
}))
write.csv(rr,file.path(args[3],'random_effects.csv'),row.names=FALSE)
ci <- data.frame(source=character(),lower=numeric(),upper=numeric())
diag$profile_status <- if (args[4]=='profile') 'REML_gate' else 'off'
if (args[4]=='profile') diag$profile_requested <- level
if (args[4]=='profile' && converged && !diag$singular && hessian_pd) {
  # profile.merMod profiles an ML refit, even when given a REML object.
  # Keep its centre separate. An unusable profile cannot erase the point analysis.
  checked_profile <- function() {
    ml <- lme4::refitML(fit)
    opt <- ml@optinfo
    e <- eigen(opt$derivs$Hessian,symmetric=TRUE,only.values=TRUE)$values
    stopifnot(!lme4::isREML(ml), !lme4::isSingular(ml,tol=1e-4),
              length(opt$conv$opt)==1L, opt$conv$opt==0, !length(opt$conv$lme4$messages),
              all(is.finite(e)), min(e)>0, is.finite(logLik(ml)))
    point <- as.data.frame(lme4::VarCorr(ml))
    centre <- setNames(point$vcov,vapply(as.character(point$grp),component_name,''))
    intervals <- stats::confint(stats::profile(ml,which='theta_',signames=FALSE),level=level)
    mapped <- vapply(rownames(intervals),function(label) {
      if (label=='sigma') return(residual_name)
      bits <- strsplit(label,'|',fixed=TRUE)[[1]]
      if(length(bits)!=2L) stop('Unsupported profile CI label: ',label)
      component_name(bits[2])
    },'')
    stopifnot(all(is.finite(intervals)),all(intervals >= 0),!anyDuplicated(mapped),
              setequal(mapped,variance$source),all(centre > 0),
              all(intervals[,1]^2 <= centre[mapped]),all(centre[mapped] <= intervals[,2]^2))
    list(ci=data.frame(source=mapped,lower=intervals[,1]^2,upper=intervals[,2]^2),ml=as.list(centre))
  }
  checked <- tryCatch(checked_profile(),error=function(e) NULL,warning=function(w) NULL)
  if (is.null(checked)) diag$profile_status <- 'ML_gate' else {
    ci <- checked$ci
    diag$profile_status <- 'ML'
    diag$profile_level <- level
    diag$profile_variance <- checked$ml
  }
}
jsonlite::write_json(diag,file.path(args[3],'diagnostics.json'),auto_unbox=TRUE,pretty=TRUE,na='null',digits=16)
write.csv(ci,file.path(args[3],'profile_ci.csv'),row.names=FALSE)
capture.output(sessionInfo(),file=file.path(args[3],'sessionInfo.txt'))
cat('R lme4 REML executed; converged=',converged,' singular=',diag$singular,'\n')
