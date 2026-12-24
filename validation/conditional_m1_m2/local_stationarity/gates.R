source("local_stationarity/check.R")
common=readBin("local_stationarity/gh.bin",double(),402,endian="little")
stopifnot(length(common)==402,all(is.finite(common)))
for(tag in c("3-2","3-3")){
  v=Reduce(add,lapply(0:2,function(g)ray(tag,g,common)))
  cat(tag,unlist(v),"\n")
  stopifnot(v[[2]]<0)
}
n=64L; z=rat((-12*n):(12*n),n)
wt=divI(trans(scaleI(mul(z,z),-.5),1),scaleI(trans(scaleI(trans(box(0),5),2),3),n))
score=function(tag,g,j,upper){
  inp=readBin(paste0("local_stationarity/",tag,g,".bin"),double(),4850,endian="little")
  stopifnot(length(inp)==4850,all(is.finite(inp)))
  X=matrix(inp[1:48],12,4,byrow=TRUE)
  Y=matrix(inp[-(1:50)],400,12,byrow=TRUE)
  sd=trans(box(inp[50]),3)
  stopifnot(sd[[1]]>0,sd[[2]]<=1.5,all(Y %in% 0:1),all(X[,1]>0 & X[,1]<=5),
            all(X[,3]>=0 & X[,3]<=.5),all(X[,4]>=.5 & X[,4]<=1))
  if(upper)stopifnot(.5<X[j,4],X[j,4]<1) else stopifnot(0<X[j,3],X[j,3]<.5)
  theta=add(box(inp[49]),mul(sd,z))
  half=function(offset,derivative){
    P=box(matrix(1,length(z[[1]]),1))
    for(i in offset+1:6){
      eta=scaleI(subt(theta,box(X[i,2])),X[i,1])
      L=logistic(eta);F=logistic(neg(eta))
      if(derivative && i==j){
        yes=if(upper)L else F
        no=neg(yes)
      }else{
        yes=add(scaleI(L,X[i,4]),scaleI(F,X[i,3]))
        no=add(mul(L,subt(one,box(X[i,4]))),mul(F,subt(one,box(X[i,3]))))
      }
      P=bindI(list(times(P,no),times(P,yes)))
    }
    P
  }
  idx=cbind(1+Y[,1:6]%*%2^(0:5),1+Y[,7:12]%*%2^(0:5))
  combine=function(A,B){
    Z=mm(Tbox(times(A,wt)),B)
    add(lapply(Z,function(t)t[idx]),box(-2^-58,2^-58))
  }
  A=half(0,FALSE);B=half(6,FALSE)
  D=if(j<=6)combine(half(0,TRUE),B) else combine(A,half(6,TRUE))
  total(divI(D,combine(A,B)))
}
for(i in 1:6){
  tag=paste0("4-",ceiling(i/2),"H",(i-1)%%2)
  v=divI(Reduce(add,lapply(0:2,function(g)score(tag,g,c(1,1,11,9,8,8)[i],i<=2))),box(1200))
  cat(tag,unlist(v),"\n")
  if(i<=2)stopifnot(v[[2]]< -1e-5) else stopifnot(v[[1]]>1e-5)
}
