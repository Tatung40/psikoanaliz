# independent double-precision check: moving nodes, shifted grid, direct 4096 recursion
a<-c(.85,1.25,1.1,1.4,.9,1.05,1.2,.8,1.3,1,1.5,.95);b<-c(-1.6,-1.2,-.4,-.8,-.1,.1,.4,.7,1,1.3,1.6,-.6)
z<-(seq(-110,109)+.5)/9;w<-dnorm(z)/9
tab<-function(K,L,G,n){A<-a;B<-b;g<-rep(.12,12);u<-rep(if(K==4).92 else 1,12)
 if(L>=1){g[c(1,3,7)]<-0;if(K==4)u[c(2,3,8)]<-1}
 if(G==3){i<-.4*sqrt(1000/n);if(L==2)B[3]<-B[3]+i;if(L==3)B[3]<-B[3]+.6;if(L==4)A[3]<-A[3]+i;if(L==5)A[3]<-A[3]+.6}
 th<-c(0,-.5,.5)[G]+c(1,1.2,.9)[G]*z;m<-matrix(w,1)
 for(j in 1:12){p<-g[j]+(u[j]-g[j])*plogis(A[j]*(th-B[j]));m<-rbind(t(t(m)*(1-p)),t(t(m)*p))} # last item = most significant here
 rowSums(m)}
ix<-0:4095;b5<-bitwAnd(ix,16L)>0;b6<-bitwAnd(ix,32L)>0;st<-bitwAnd(ix,bitwNot(48L))
U<-function(P,s,k){m<-tapply(P,st,sum);tot<-0
 for(o in 1:2){sel<-if(o==1)b5&!b6 else !b5&b6;x<-s*P[sel][order(st[sel])]*exp(-s*m);cc<-c(1,rep(0,k))
  for(p in x){if(k>0)cc[2:(k+1)]<-cc[2:(k+1)]*(1-p)+cc[1:k]*p;cc[1]<-cc[1]*(1-p)};tot<-tot+sum(cc)}
 min(1,tot/dpois(s,s))}
for(K in 3:4){js<-readLines(file.path(commandArgs(TRUE)[1],sprintf("pb%d.json",K)));mx<-0;cnt<-0
 for(sz in list(c(1000,100),c(1000,300),c(8000,400),c(8000,1200)))for(L in 0:5){T<-lapply(1:3,function(G)tab(K,L,G,sz[1]))
  for(g in list(joint=1:3,`12`=1:2,`13`=c(1,3),`23`=2:3)){nm<-if(length(g)==3)"joint" else paste(g,collapse="");s<-sz[2]
   k<-floor(log(s*length(g))/log(4)+1e-12);v<-prod(sapply(g,function(G)U(T[[G]],s,k)))
   pat<-sprintf('"%d/%d/law%d": \\{.*?"%s": \\[([0-9]+), ([^]]+)\\]',sz[1],s,L,nm);h<-regmatches(js,regexec(pat,js,perl=TRUE))[[1]]
   stopifnot(as.integer(h[2])==k);mx<-max(mx,abs(v/as.numeric(h[3])-1));cnt<-cnt+1}}
 cat(K,"PL R vs Python: cells",cnt,"max relative difference",mx,"\n")}
