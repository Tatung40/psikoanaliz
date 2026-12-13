a<-commandArgs(TRUE);library(lavaan,lib.loc=a[1]);cat('version',as.character(packageVersion('lavaan')),'\n')
d<-HolzingerSwineford1939
for(j in 1:3)d[[paste0('x',j)]]<-ordered(cut(d[[paste0('x',j)]],breaks=unique(quantile(d[[paste0('x',j)]],c(0,1/3,2/3,1))),include.lowest=TRUE))
d$school<-factor(d$school)
m<-'f =~ x1+x2+x3'
check<-function(data){f0<-cfa(m,data=data,group='school',estimator='WLSMV');f1<-cfa(m,data=data,group='school',estimator='WLSMV',group.equal='loadings');out<-lavTestLRT(f0,f1,method='satorra.2000');as.numeric(out[2,c('Chisq diff','Df diff','Pr(>Chisq)')])}
x<-check(d);d$school<-factor(d$school,levels=rev(levels(d$school)));y<-check(d);print(rbind(x,y));stopifnot(max(abs(x-y))<1e-5);cat('WLSMV multigroup constrained difference under group reversal PASS\n')
