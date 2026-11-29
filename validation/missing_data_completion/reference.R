# Independent deterministic base-R references for existing single-imputation methods.
# Base R only; one Gaussian ML optimization and two OLS fits; no RNG, psychometric calibration or Monte Carlo.
args <- commandArgs(TRUE)
stopifnot(length(args) == 1)
root <- normalizePath(args[[1]], mustWork = TRUE)
manifest <- read.csv(file.path(root, "manifest.csv"), stringsAsFactors = FALSE,
                     check.names = FALSE)
dir.create(file.path(root, "R"), showWarnings = FALSE)
token <- "__ESER_MISSING__"
records <- list()

reference <- function(data, selected, method, neighbours, binary_round) {
  if (!all(selected %in% names(data))) stop("Unknown selected columns")
  if (method == "keep") return(data)
  if (method == "listwise") return(data[complete.cases(data[, selected, drop = FALSE]), , drop = FALSE])
  if (any(vapply(data[, selected, drop = FALSE], function(x) all(is.na(x)), logical(1))) &&
      method != "zero") stop("All-missing selected column is unidentified")
  if (method %in% c("zero", "median", "knn") &&
      !all(vapply(data[, selected, drop = FALSE], is.numeric, logical(1)))) {
    stop("Metric imputation requires numeric data")
  }
  original <- as.matrix(data[, selected, drop = FALSE])
  binary <- is.numeric(original) && all(original[!is.na(original)] %in% c(0, 1))
  if (binary && method %in% c("median", "knn") && !binary_round)
    stop("Binary rounding requires explicit consent")
  result <- data
  if (method == "zero") {
    for (name in selected) result[[name]][is.na(data[[name]])] <- 0
  } else if (method %in% c("mode", "median")) {
    for (name in selected) {
      values <- data[[name]][!is.na(data[[name]])]
      if (method == "median") {
        replacement <- median(values)
      } else {
        unique_values <- sort(unique(values), method = "radix")
        counts <- tabulate(match(values, unique_values), nbins = length(unique_values))
        replacement <- unique_values[which.max(counts)]
      }
      missing <- is.na(data[[name]])
      if (binary && binary_round) replacement <- as.numeric(replacement >= .5)
      result[[name]][missing] <- replacement
    }
  } else if (method == "knn") {
    if (neighbours != 1) stop("Independent fixtures cover k=1 only")
    features <- ncol(original)
    # Distances and donors always use the original incomplete matrix.
    # Do not leak previously imputed cells into subsequent distances.
    for (column in seq_len(features)) {
      donors <- which(!is.na(original[, column]))
      for (row in which(is.na(original[, column]))) {
        distances <- vapply(donors, function(donor) {
          observed <- !is.na(original[row, ]) & !is.na(original[donor, ])
          if (!any(observed)) return(NA_real_)
          sqrt(features / sum(observed) *
                 sum((original[row, observed] - original[donor, observed])^2))
        }, numeric(1))
        finite <- is.finite(distances)
        if (!any(finite)) {
          replacement <- mean(original[donors, column])
        } else {
          candidate <- donors[finite]
          distance <- distances[finite]
          nearest <- which(distance == min(distance))
          if (length(nearest) != 1) stop("Neighbour ties outside registered fixtures")
          replacement <- original[candidate[nearest], column]
        }
        if (binary && binary_round) replacement <- as.numeric(replacement >= .5)
        result[row, selected[column]] <- replacement
      }
    }
  } else stop("Unsupported reference method")
  result
}

file_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
script <- if (length(file_arg)) sub("^--file=", "", file_arg[[1]]) else NA_character_
for (i in seq_len(nrow(manifest))) {
  request <- manifest[i, ]
  input <- file.path(root, request$input)
  output <- file.path(root, request$output)
  selected <- strsplit(request$selected, "|", fixed = TRUE)[[1]]
  classes <- strsplit(request$classes, "|", fixed = TRUE)[[1]]
  entry <- list(case = request$case, method = request$method, status = "ERROR", error = "")
  tryCatch({
    data <- read.csv(input, stringsAsFactors = FALSE, check.names = FALSE,
                     colClasses = classes, na.strings = token, strip.white = FALSE)
    result <- reference(data, selected, request$method, as.integer(request$neighbors),
                        isTRUE(as.logical(request$binary_round)))
    write.csv(result, output, row.names = FALSE, na = token, fileEncoding = "UTF-8")
    entry$status <- "EXECUTED"
  }, error = function(e) entry$error <<- conditionMessage(e))
  entry$R <- R.version.string
  entry$neighbours <- as.integer(request$neighbors)
  entry$binary_round <- as.logical(request$binary_round)
  entry$input_md5 <- unname(tools::md5sum(input))
  entry$output_md5 <- if (file.exists(output)) unname(tools::md5sum(output)) else ""
  entry$reference_md5 <- if (!is.na(script)) unname(tools::md5sum(script)) else ""
  entry$protocol_md5 <- unname(tools::md5sum(file.path(root, "PROTOCOL.md")))
  records[[i]] <- as.data.frame(entry, stringsAsFactors = FALSE)
}

# Independent observed-data Gaussian likelihood (not the Python EM algorithm).
gaussian_reference <- function() {
  raw <- read.csv(file.path(root,"inputs/gaussian.csv"),check.names=FALSE,
                  stringsAsFactors=FALSE,na.strings=token,colClasses=c("character",rep("numeric",3)))
  X <- as.matrix(raw[,c("G1","G2","G3")]);storage.mode(X)<-"double"
  keep <- rowSums(!is.na(X))>0; X <- X[keep,,drop=FALSE];p<-ncol(X)
  observed <- !is.na(X)
  key <- apply(observed,1,function(row)paste(as.integer(row),collapse=""))
  patterns <- lapply(unique(key),function(code)which(key==code))
  positions <- which(lower.tri(diag(p),diag=TRUE),arr.ind=TRUE)
  unpack <- function(par) {
    L<-matrix(0,p,p);v<-par[-seq_len(p)]
    for(i in seq_len(nrow(positions))){
      r<-positions[i,1];c<-positions[i,2]
      L[r,c]<-if(r==c)exp(v[i]) else v[i]
    }
    list(mu=par[seq_len(p)],L=L,S=L%*%t(L))
  }
  evaluate <- function(par,gradient=FALSE) {
    obj<-unpack(par);mu<-obj$mu;S<-obj$S
    total<-0;gm<-numeric(p);GS<-matrix(0,p,p)
    for(group in patterns) {
      O<-which(observed[group[1],]);C<-S[O,O,drop=FALSE]
      ch<-tryCatch(chol(C),error=function(e)NULL)
      if(is.null(ch) || any(!is.finite(ch))) return(if(gradient)rep(0,length(par)) else Inf)
      inv<-chol2inv(ch)
      residual<-sweep(X[group,O,drop=FALSE],2,mu[O])
      total<-total+.5*(length(group)*(length(O)*log(2*pi)+2*sum(log(diag(ch))))+
                        sum((residual%*%inv)*residual))
      gm[O]<-gm[O]-as.numeric(inv%*%colSums(residual))
      GS[O,O]<-GS[O,O]+.5*(length(group)*inv-inv%*%crossprod(residual)%*%inv)
    }
    if(!gradient)return(total)
    GL<-2*GS%*%obj$L;g<-numeric(nrow(positions))
    for(i in seq_len(nrow(positions))){
      r<-positions[i,1];c<-positions[i,2]
      g[i]<-GL[r,c]*if(r==c)obj$L[r,c] else 1
    }
    c(gm,g)
  }
  mu<-colMeans(X,na.rm=TRUE)
  sd<-vapply(seq_len(p),function(j)sqrt(mean((X[,j]-mu[j])^2,na.rm=TRUE)),0.)
  start<-c(mu,vapply(seq_len(nrow(positions)),function(i)
    if(positions[i,1]==positions[i,2])log(sd[positions[i,1]]) else 0,0.))
  analytic<-evaluate(start,TRUE)
  errors<-vapply(c(1e-5,5e-6),function(h){
    finite<-vapply(seq_along(start),function(j){
      d<-rep(0,length(start));d[j]<-h
      (evaluate(start+d)-evaluate(start-d))/(2*h)
    },0.)
    max(abs(finite-analytic))
  },0.)
  if(any(!is.finite(errors)) || any(errors>1e-5))stop("Independent Gaussian analytic-gradient audit failed")
  opt<-optim(start,evaluate,gr=function(par)evaluate(par,TRUE),method="BFGS",
             control=list(maxit=2000,reltol=1e-14))
  if(opt$convergence!=0)stop("Independent Gaussian BFGS NOT CONVERGED")
  fitted<-unpack(opt$par)
  if(min(eigen(fitted$S,symmetric=TRUE,only.values=TRUE)$values)<=0)stop("Nonpositive Gaussian covariance")
  correlation<-fitted$S/outer(sqrt(diag(fitted$S)),sqrt(diag(fitted$S)))
  normalized_condition<-kappa(correlation,exact=TRUE)
  if(!is.finite(normalized_condition) || normalized_condition>1e8)stop("Gaussian normalized covariance ill-conditioned")
  statistic<-0;observed_sizes<-0
  for(group in patterns) {
    O<-which(observed[group[1],]);difference<-colMeans(X[group,O,drop=FALSE])-fitted$mu[O]
    statistic<-statistic+length(group)*as.numeric(t(difference)%*%solve(fitted$S[O,O,drop=FALSE],difference))
    observed_sizes<-observed_sizes+length(O)
  }
  df<-observed_sizes-p
  if(df<=0)stop("Little reference not applicable: nonpositive df")
  names(fitted$mu)<-colnames(X);dimnames(fitted$S)<-list(colnames(X),colnames(X))
  write.csv(data.frame(Variable=names(fitted$mu),Mean=fitted$mu),file.path(root,"R/gaussian_mean.csv"),row.names=FALSE)
  write.csv(fitted$S,file.path(root,"R/gaussian_covariance.csv"),row.names=TRUE)
  completed<-raw
  for(row in which(keep)){
    row_values<-as.numeric(unlist(raw[row,c("G1","G2","G3"),drop=FALSE],use.names=FALSE))
    O<-which(!is.na(row_values))
    M<-setdiff(seq_len(p),O)
    if(length(M)){
      observed_x<-row_values[O]
      prediction<-fitted$mu[M]+fitted$S[M,O,drop=FALSE]%*%
        solve(fitted$S[O,O,drop=FALSE],observed_x-fitted$mu[O])
      completed[row,c("G1","G2","G3")[M]]<-as.numeric(prediction)
    }
  }
  # Explicit 17-digit output preserves original observed IEEE values, not a new rounded dataset.
  text<-completed
  for(name in c("G1","G2","G3"))
    text[[name]]<-ifelse(is.na(completed[[name]]),token,sprintf("%.17g",completed[[name]]))
  write.csv(text,file.path(root,"R/gaussian_data.csv"),row.names=FALSE,na=token)
  metrics<-data.frame(Status="EXECUTED",Converged=TRUE,LogLik=-opt$value,
    Function_evaluations=unname(opt$counts[1]),Gradient_evaluations=unname(opt$counts[2]),
    Max_abs_gradient=max(abs(evaluate(opt$par,TRUE))),Normalized_covariance_condition=normalized_condition,FD_error_h1=errors[1],FD_error_h2=errors[2],
    N_total=nrow(raw),N_used=nrow(X),All_missing_rows=sum(!keep),
    Little_statistic=statistic,Little_df=df,Little_p=pchisq(statistic,df,lower.tail=FALSE),
    Missing_patterns=length(patterns),R=R.version.string,
    input_md5=unname(tools::md5sum(file.path(root,"inputs/gaussian.csv"))))
  write.csv(metrics,file.path(root,"R/gaussian_metrics.csv"),row.names=FALSE)
}
regression_reference <- function() {
  original<-read.csv(file.path(root,"inputs/regression.csv"),check.names=FALSE,
                     stringsAsFactors=FALSE,na.strings=token,colClasses=c("character",rep("numeric",4)))
  result<-original;rows<-list()
  for(target in c("y1","y2")){
    observed<-!is.na(original[[target]])&complete.cases(original[,c("x","group")])
    training<-original[observed,,drop=FALSE]
    fit<-lm(reformulate(c("x","group"),response=target),data=training)
    if(fit$rank!=3 || any(!is.finite(coef(fit))))stop("Regression rank failure")
    missing<-is.na(original[[target]])
    if(any(!complete.cases(original[missing,c("x","group"),drop=FALSE])))stop("Missing prediction covariate")
    result[[target]][missing]<-predict(fit,newdata=original[missing,,drop=FALSE])
    rows[[target]]<-data.frame(Target=target,Term=ifelse(names(coef(fit))=="(Intercept)","Intercept",names(coef(fit))),
                              Estimate=as.numeric(coef(fit)))
  }
  write.csv(result,file.path(root,"R/regression_data.csv"),row.names=FALSE,na=token)
  write.csv(do.call(rbind,rows),file.path(root,"R/regression_coefficients.csv"),row.names=FALSE)
}
extra_status<-list()
for(name in c("gaussian","regression")){
  error<-""
  ok<-tryCatch({if(name=="gaussian")gaussian_reference() else regression_reference();TRUE},
               error=function(e){error<<-conditionMessage(e);FALSE})
  extra_status[[name]]<-data.frame(Case=name,Status=if(ok)"EXECUTED" else "ERROR",Error=error,R=R.version.string,
    input_md5=unname(tools::md5sum(file.path(root,paste0("inputs/",name,".csv")))))
}
write.csv(do.call(rbind,extra_status),file.path(root,"R/extra_status.csv"),row.names=FALSE)

write.csv(do.call(rbind, records), file.path(root, "R_summary.csv"), row.names = FALSE)
capture.output(sessionInfo(), file = file.path(root, "R_sessionInfo.txt"))
cat("Independent base-R reference executed", length(records), "imputation cases; one Gaussian ML and two OLS fits; no psychometric calibration or Monte Carlo.\n")
