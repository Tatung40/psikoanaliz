# Independent GL4 panel Taylor enclosure and MPFR transcendentals.
dyn.load("direct.dll")
cpu <- function() sum(proc.time()[1:2])
begin <- cpu()
guard <- function() stopifnot(cpu()-begin<300)
cost <- function() c(cpu()-begin,.C("peak",double(1))[[1]])
options(digits=17)
rd <- function(x,op,u) .C("directed",as.double(x),as.integer(length(x)),as.integer(op),as.integer(u))[[1]]
# Outward guard on each finite IEEE binary64 arithmetic endpoint.
# 2^-50 exceeds 2^-53/(1-2^-53) plus final rounding. Include underflow.
box <- function(a,b=a) list(a,b)
inflate <- function(a,b) box(a-(abs(a)*2^-50+1e-300),b+(abs(b)*2^-50+1e-300))
add <- function(x,y) inflate(x[[1]]+y[[1]],x[[2]]+y[[2]])
neg <- function(x) box(-x[[2]],-x[[1]])
subt <- function(x,y) add(x,neg(y))
mul <- function(x,y){
 a=x[[1]]*y[[1]];b=x[[1]]*y[[2]];c=x[[2]]*y[[1]];d=x[[2]]*y[[2]]
 inflate(pmin.int(a,b,c,d),pmax.int(a,b,c,d))
}
scaleI <- function(x,b) mul(x,box(b))
divI <- function(x,y){
 stopifnot(all(y[[1]]>0))
 mul(x,inflate(1/y[[2]],1/y[[1]]))
}
rat <- function(a,b) divI(box(a),box(b))
trans <- function(x,k) box(rd(x[[1]],k,0),rd(x[[2]],k,1))
total <- function(x){
 while(length(x[[1]])>1){
  n=length(x[[1]]);i=seq(1,n-1,2)
  t=add(box(x[[1]][i],x[[2]][i]),box(x[[1]][i+1],x[[2]][i+1]))
  if(n%%2)t=box(c(t[[1]],x[[1]][n]),c(t[[2]],x[[2]][n]))
  x=t
 }
 x
}
logistic <- function(x) divI(box(1),add(box(1),trans(neg(x),1)))
panels <- function(){
 s=trans(rat(6,5),3);
 b=trans(divI(subt(box(3),scaleI(s,2)),box(7)),3)
 sq=trans(box(30),3)
 u=divI(subt(box(18),sq),box(36));v=divI(add(box(18),sq),box(36))

 a=trans(divI(add(box(3),scaleI(s,2)),box(7)),3)
 flat=function(...) lapply(1:2,function(k) rep(unlist(lapply(list(...),function(x)x[[k]])),4096))
 h=10/4096
 z=add(box(rep(-10+(2*(0:4095)+1)*h,each=4)),scaleI(flat(neg(a),neg(b),b,a),h))
 w=scaleI(flat(u,v,v,u),h)
 phi=divI(trans(scaleI(mul(z,z),-.5),1),trans(scaleI(trans(box(0),5),2),3))
 list(z,mul(phi,w))
}
run1 <- function(){
 nodes=matrix(readBin('nodes.bin','double',3*262*4,endian='little'),ncol=4,byrow=TRUE)
 gl=panels()
 con=file('r_m1.csv','w');on.exit(close(con))
 writeLines('key,jet,lo,hi',con)
 emit=function(key,values){
  for(i in seq_along(values)){
   x=values[[i]]
   writeLines(sprintf('%s,%d,%.17g,%.17g',key,i-1,x[[1]],x[[2]]),con)
  }
 }
 for(g in 0:2)for(q in c(0,61,201)){
  if(q==0){
   z=gl[[1]];w=gl[[2]];err=4e-19
   x=add(rat(c(0,-4,4)[g+1],10),mul(z,rat(c(10,11,9)[g+1],10)))
   if(g==0)emit('anchors',list(add(total(w),box(-err,err)),add(total(mul(w,logistic(z))),box(-err,err))))
  }else{
   a=nodes[nodes[,1]==g & nodes[,2]==q,,drop=FALSE];x=box(a[,3]);w=box(a[,4]);err=0
  }
  for(t in 0:1){
   L=lapply(0:11,function(j) logistic(mul(subt(subt(x,rat(2*j-11,10)),box(t/32)),rat(50+j,50))))
   for(face in 0:5)for(pat in 0:2){
    guard();A=rat(c(1,0,1,0,1,0)[face+1],10);B=rat(c(10,10,9,9,10,10)[face+1],10)
    val=box(1);score=info=box(0)
    for(j in 0:11){
     l=L[[j+1]];a=rat(50+j,50);inc=subt(B,A)
     P=add(A,mul(inc,l));d=neg(mul(mul(a,inc),mul(l,subt(box(1),l))))
     if(pat==0 || (pat==1 && j%%2==0)){P=subt(box(1),P);d=neg(d)}
     dd=mul(mul(a,d),subt(scaleI(l,2),box(1)))
     info=add(mul(info,P),add(scaleI(mul(score,d),2),mul(val,dd)))
     score=add(mul(score,P),mul(val,d));val=mul(val,P)
    }
    integrateJet=function(y,k) add(total(mul(w,y)),box(-err*k,err*k))
    P=integrateJet(val,1);D=integrateJet(score,4);E=integrateJet(info,32)
    U=divI(D,P)
    emit(paste(g,q,t,face,pat,sep='_'),list(P,D,E,trans(P,2),U,subt(mul(U,U),divI(E,P))))
   }
   flush(con)
  }
 }
}
if(sys.nframe()==0){run1();print(cost())}
