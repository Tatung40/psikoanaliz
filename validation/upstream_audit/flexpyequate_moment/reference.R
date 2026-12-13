P <- as.matrix(read.csv('/tmp/P.csv',header=FALSE))
p <- as.vector(t(P))
scores <- 0:2
n <- 6
calc <- function(q,d){
 q <- matrix(q/sum(q),3,byrow=TRUE)
 u <- sum(rowSums(q)*scores);v <- sum(colSums(q)*scores)
 x <- scores-u;y<-scores-v
 c(u,v,n/(n-d)*sum(q*x*x),n/(n-d)*sum(q*outer(x,y)),n/(n-d)*sum(t(q)*y*y))
}
rows <- lapply(0:1,function(d){
 J <- sapply(seq_along(p),function(j){v<-p;w<-p;v[j]<-v[j]+1e-6;w[j]<-w[j]-1e-6;(calc(v,d)-calc(w,d))/2e-6})
 V <- J%*%(diag(p)-tcrossprod(p))%*%t(J)/n
 as.vector(t(V))
})
write.table(do.call(rbind,rows),'/tmp/R.txt',row.names=FALSE,col.names=FALSE)
# Execute the pinned equate source without installing or building the package.
for(f in list.files('r-equate/R',pattern='[.]R$',full.names=TRUE))source(f)
x<-as.freqtab(cbind(0:2,c(1.5,3,1.5)),scales=0:2)
y<-as.freqtab(cbind(0:2,c(1,2,3)),scales=0:2)
writeLines(sprintf('%.17g',eglse(x,y)),'/tmp/equate.txt')
print(eglse(x,y))
cat('R_REFERENCE_PASS',R.version.string,'equate source EG SEE above\n')
