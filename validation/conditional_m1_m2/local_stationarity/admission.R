# Independent scan of the retained gates.py binary exports, verified by admission.py.
for(i in 1:3)for(h in 0:1){
  key=paste0("4-",i,"H",h)
  walls=character()
  for(g in 0:2){
    z=readBin(paste0("local_stationarity/",key,g,".bin"),double(),4850,endian="little")
    stopifnot(length(z)==4850,z[50]>2e-6)
    x=matrix(z[1:48],4,12)
    w=rbind(pmin(x[1,]-.1,5-x[1,]),6-abs(x[2,]),.5-x[3,],x[4,]-.5)
    stopifnot(all(w>=0),all(x[3,]>=0),all(x[4,]<=1))
    for(index in which(w<=1e-6)){
      j=(index-1)%/%4+1
      k=(index-1)%%4+1
      stopifnot(w[index]==0)
      id=if(k<=2 && (j==7 || (h==1 && j==3)))g else 0
      walls=union(walls,sprintf("%d/M%d/%s=%g",id,j,c("a","b","g","u")[k],x[index]))
    }
  }
  stopifnot(length(walls)>0)
  cat(paste(c(key,"STOP_WALL",sort(walls)),collapse=" "),"\n",sep="")
}
