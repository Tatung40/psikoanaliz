#include <R.h>
#include <Rinternals.h>
#include <string.h>
void setulb_orig(int,int,double*,double*,double*,int*,double*,double*,double,double*,double*,int*,char*,int,int*);
void setulb_patched(int,int,double*,double*,double*,int*,double*,double*,double,double*,double*,int*,char*,int,int*);
static SEXP F,G,RHO;
static double fn(int n,double*x){SEXP v=PROTECT(allocVector(REALSXP,n));memcpy(REAL(v),x,n*sizeof(double));SEXP c=PROTECT(lang2(F,v));double r=asReal(eval(c,RHO));UNPROTECT(2);return r;}
static void gr(int n,double*x,double*g){SEXP v=PROTECT(allocVector(REALSXP,n));memcpy(REAL(v),x,n*sizeof(double));SEXP c=PROTECT(lang2(G,v));SEXP r=PROTECT(eval(c,RHO));memcpy(g,REAL(r),n*sizeof(double));UNPROTECT(3);}
SEXP run(SEXP x0,SEXP lo,SEXP up,SEXP f,SEXP g,SEXP rho,SEXP which){
 F=f;G=g;RHO=rho;int n=length(x0),m=5,isave[21];double *x=(double*)R_alloc(n,sizeof(double));memcpy(x,REAL(x0),n*sizeof(double));
 int *nbd=(int*)R_alloc(n,sizeof(int));for(int i=0;i<n;i++)nbd[i]=2;
 double fv,*gv=(double*)R_alloc(n,sizeof(double)),pg=1e-8;double*wa=(double*)S_alloc(2*m*n+4*n+11*m*m+8*m,sizeof(double));int*iwa=(int*)R_alloc(3*n,sizeof(int));
 char task[60];strcpy(task,"START");int fail=0,iter=0,p=asInteger(which);
 while(1){ if(p)setulb_patched(n,m,x,REAL(lo),REAL(up),nbd,&fv,gv,100.,&pg,wa,iwa,task,-1,isave);else setulb_orig(n,m,x,REAL(lo),REAL(up),nbd,&fv,gv,100.,&pg,wa,iwa,task,-1,isave);
  if(!strncmp(task,"FG",2)){fv=fn(n,x);gr(n,x,gv);}else if(!strncmp(task,"NEW_X",5)){if(++iter>100){fail=1;break;}}
  else if(!strncmp(task,"WARN",4)){fail=51;break;}else if(!strncmp(task,"CONV",4))break;else{fail=52;break;}}
 SEXP out=PROTECT(allocVector(VECSXP,4));SEXP xs=allocVector(REALSXP,n);memcpy(REAL(xs),x,n*sizeof(double));SET_VECTOR_ELT(out,0,xs);SET_VECTOR_ELT(out,1,ScalarInteger(fail));SET_VECTOR_ELT(out,2,mkString(task));SET_VECTOR_ELT(out,3,ScalarInteger(isave[12]));UNPROTECT(1);return out;}
