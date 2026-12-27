# Independent checks of REFERENCE.csv. Usage: Rscript check.R base OUT.csv | Rscript check.R mirt OUT.csv (R_LIBS selects 1.48 or 1.49)
A<-commandArgs(TRUE);I<-read.csv("ITEMS.csv");out<-NULL;options(digits=16)
add<-function(case,q,v)out<<-rbind(out,data.frame(case=case,quantity=q,value=as.numeric(v)))
P<-function(i)as.numeric(I[i,paste0("p",1:8)])
# log category probabilities without subtraction (rows t, columns categories)
lp<-function(m,p,t){n<-length(t);norm<-function(Z){Z<-matrix(Z,n);M<-apply(Z,1,max);Z-(M+log(rowSums(exp(Z-M))))}
 if(m=="Rasch"){m<-"2PL";p<-c(1,p[1],0,1)}
 if(m%in%c("2PL","3PL","4PL")){u<-p[1]*(t-p[2]);l1<-plogis(u,log.p=TRUE);l0<-plogis(-u,log.p=TRUE);both<-function(x,y){M<-pmax(x,y);M+log(exp(x-M)+exp(y-M))}
  return(cbind(both(log1p(-p[4])+l1,log1p(-p[3])+l0),both(log(p[4])+l1,log(p[3])+l0)))}
 if(m=="GRM"){U<-L<-NULL;for(v in p[2:4]){U<-cbind(U,plogis(p[1]*(t-v),log.p=TRUE));L<-cbind(L,plogis(-p[1]*(t-v),log.p=TRUE))}
  mid<-function(k)U[,k]+L[,k+1]+log(-expm1(-p[1]*(p[k+2]-p[k+1])));return(cbind(L[,1],mid(1),mid(2),U[,3]))}
 if(m=="NRM")return(norm(sapply(1:4,function(k)p[k]*t+p[4+k])))
 norm(sapply(0:3,function(k)p[1]*(k*t-sum(p[2:4][seq_len(k)]))))}
# expected information: GRM a^2 sum (w_k - w_{k+1})^2 / P_k with w = F(1-F); the others sum P_i P_j (s_i - s_j)^2
info<-function(m,p,t){pr<-exp(lp(m,p,t));if(m=="GRM"){w<-c(0,plogis(p[1]*(t-p[2:4]))*plogis(-p[1]*(t-p[2:4])),0);return(p[1]^2*sum((w[1:4]-w[2:5])^2/pr))}
 s<-if(m=="NRM")p[1:4] else p[1]*0:3;v<-0;for(i in 1:3)for(j in (i+1):4)v<-v+pr[i]*pr[j]*(s[i]-s[j])^2;v}
moments<-function(f){g<-seq(-12,12,.01);h<-f(g)-g^2/2;c0<-g[which.max(h)];top<-max(h);k<-function(n)sum(sapply(seq(-9,8.9,.1),function(e)integrate(function(t)(t-c0)^n*exp(f(t)-t^2/2-top),c0+e,c0+e+.1,rel.tol=1e-11,abs.tol=0,subdivisions=500,stop.on.error=FALSE)$value))
 m<-c(k(0),k(1),k(2));c(c0+m[2]/m[1],sqrt(m[3]/m[1]-(m[2]/m[1])^2),log(m[1])+top-log(2*pi)/2)}
if(A[1]=="base"){
 for(n in unique(I$case[I$kind=="eap"])){r<-which(I$case==n);v<-moments(function(t)rowSums(sapply(r,function(i)lp(I$model[i],P(i),t)[,I$x[i]+1])));add(n,c("theta","SD","log_mass"),v)}
 for(i in which(I$kind=="plane")){p<-P(i);s<-sqrt(p[1]^2+2*p[4]*p[1]*p[2]+p[2]^2);l<-c(p[1]+p[4]*p[2],p[4]*p[1]+p[2])/s;v<-moments(function(t)plogis(s*t+p[3],log.p=TRUE))
  C<-matrix(c(1,p[4],p[4],1),2)+(v[2]^2-1)*outer(l,l);add(I$case[i],c("F1","F2","SD1","SD2","cov","log_mass"),c(l*v[1],sqrt(diag(C)),C[1,2],v[3]))}
 for(i in which(I$kind=="info"))for(t in c(-6,-3,0,3,6))add(I$case[i],sprintf("info(%g)",t),info(I$model[i],P(i),t))
 k<-1:60;M<-matrix(0,61,61);M[cbind(k,k+1)]<-M[cbind(k+1,k)]<-sqrt(k);e<-eigen(M,symmetric=TRUE);z<-e$values
 for(n in unique(I$case[I$kind=="objective"])){r<-which(I$case==n);ll<-function(h)sum(sapply(0:1,function(flip){L<-rowSums(sapply(r,function(i){p<-P(i);if(i==max(r))p[2]<-p[2]+h;lp("4PL",p,z)[,abs(I$x[i]-flip)+1]}));w<-log(e$vectors[1,]^2)+L;max(w)+log(sum(exp(w-max(w))))}))
  add(n,c("GH61_logLik","GH61_score_b_last"),c(ll(0),(ll(1e-4)-ll(-1e-4))/2e-4))}
}else{suppressPackageStartupMessages(library(mirt));cat("mirt",as.character(packageVersion("mirt")),"\n")
 build<-function(r,factors=1){m<-I$model[r[1]];J<-length(r);K<-if(m%in%c("Rasch","2PL","3PL","4PL"))2 else 4;D<-matrix(rep(0:(K-1),J),K);colnames(D)<-paste0("j",1:J)
  type<-if(K==2)"4PL" else c(GRM="graded",PCM="gpcm",GPCM="gpcm",NRM="nominal")[[m]];if(factors==2)D<-cbind(D,z=0:1)
  model<-if(factors==2)mirt.model("F1=1-2\nF2=1-2") else 1;s<-mirt(D,model,type,pars="values",verbose=FALSE);set<-function(j,n,v)s$value[s$item==paste0("j",j)&s$name==n]<<-v
  for(j in 1:J){p<-P(r[j]);if(factors==2){set(1,"a1",p[1]);set(1,"a2",p[2]);set(1,"d",p[3]);set(1,"g",0);set(1,"u",1)
   }else if(K==2){if(m=="Rasch")p<-c(1,p[1],0,1);set(j,"a1",p[1]);set(j,"d",-p[1]*p[2]);set(j,"g",p[3]);set(j,"u",p[4])
   }else if(m=="NRM"){set(j,"a1",1);for(k in 1:4){set(j,paste0("ak",k-1),p[k]);set(j,paste0("d",k-1),p[4+k])}
   }else if(m=="GRM"){set(j,"a1",p[1]);for(k in 1:3)set(j,paste0("d",k),-p[1]*p[1+k])
   }else{set(j,"a1",p[1]);for(k in 0:3){set(j,paste0("ak",k),k);set(j,paste0("d",k),-p[1]*sum(p[2:4][seq_len(k)]))}}}
  if(factors==2)s$value[s$name=="COV_21"]<-P(r)[4];s$est<-FALSE;mirt(D,model,type,pars=s,TOL=NaN,verbose=FALSE,calcNull=FALSE)}
 for(n in unique(I$case[I$kind=="eap"])){r<-which(I$case==n);o<-build(r);y<-matrix(I$x[r],1);v<-fscores(o,response.pattern=y,quadpts=1201,theta_lim=c(-12,12),append_response.pattern=FALSE);add(n,c("theta","SD"),v[1,1:2])}
 for(i in which(I$kind=="plane")){o<-build(i,2);v<-fscores(o,response.pattern=matrix(c(1,NA),1),quadpts=241,theta_lim=c(-8,8),append_response.pattern=FALSE);add(I$case[i],c("F1","F2","SD1","SD2"),v[1,1:4])}
 for(i in which(I$kind=="info")){o<-build(i);t<-c(-6,-3,0,3,6);add(I$case[i],sprintf("info(%g)",t),iteminfo(extract.item(o,1),matrix(t)))}
 k<-1:60;M<-matrix(0,61,61);M[cbind(k,k+1)]<-M[cbind(k+1,k)]<-sqrt(k);e<-eigen(M,symmetric=TRUE);z<-e$values
 for(n in unique(I$case[I$kind=="objective"])){r<-which(I$case==n);o<-build(r);L<-lapply(seq_along(r),function(j)probtrace(extract.item(o,j),matrix(z)))
  add(n,"GH61_logLik",sum(sapply(0:1,function(f){w<-log(e$vectors[1,]^2);for(j in seq_along(r))w<-w+log(L[[j]][,abs(I$x[r[j]]-f)+1]);max(w)+log(sum(exp(w-max(w))))})))}
}
write.csv(out,A[2],row.names=FALSE,quote=FALSE)
