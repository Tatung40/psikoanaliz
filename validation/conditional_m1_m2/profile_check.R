# Reuse independent R arrays. No further quadrature.
for(row in c(45,44,77,76)){
 p=if(row<76)16 else 28
 n=p+32
 w=readBin(sprintf("r%d.bin",row),numeric(),n=2+n+n*n+p*p,endian="little")
 s=w[2+seq_len(n)]
 h=matrix(w[2+n+seq_len(n*n)],n,n)
 j=seq_len(p)
 a=s[j]-h[j,-j]%*%solve(h[-j,-j],s[-j])
 L=diag(n)
 if(row%%2) L=L[-(1:4),] else {
  L[p+5,c(1,3)]=-1
  L[p+6,c(2,4)]=-1
 }
 J=L%*%h%*%t(L)
 u=eigen(J,only.values=TRUE,symmetric=TRUE)$values
 writeBin(c(min(u),max(u),a),sprintf("prof%d.bin",row),endian="little")
}
