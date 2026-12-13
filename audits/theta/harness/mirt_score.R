suppressMessages(library(mirt)); a<-c(1.2,.8,1.5,1.0,2.0,.7); b<-c(-1.5,-.5,0,.5,1,1.5); g<-c(.2,.15,.25,.2,.1,.2)
pars<-data.frame(a1=a,d=-a*b,g=g); dat<-as.data.frame(rbind(c(1,1,1,0,0,0),c(1,1,0,1,0,1),c(0,0,1,1,1,0))); colnames(dat)<-paste0("i",1:6)
sv<-mirt(dat,1,itemtype="3PL",pars="values"); for(j in 1:6){sv$value[sv$item==paste0("i",j)&sv$name=="a1"]<-a[j];sv$value[sv$item==paste0("i",j)&sv$name=="d"]<--a[j]*b[j];sv$value[sv$item==paste0("i",j)&sv$name=="g"]<-g[j]}; sv$est<-FALSE
m<-mirt(dat,1,itemtype="3PL",pars=sv,verbose=FALSE)
print(round(fscores(m,method="ML",full.scores.SE=TRUE,response.pattern=as.matrix(dat)),5))
print(round(fscores(m,method="EAP",full.scores.SE=TRUE,response.pattern=as.matrix(dat),quadpts=201),6))
