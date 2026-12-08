#include <R.h>
#include <Rinternals.h>
#include <string.h>
void setulb_dbg(int,int,double*,double*,double*,int*,double*,double*,double,double*,double*,int*,char*,int,int*);
SEXP run2(void){int n=1,m=5,isave[21],nbd=2;double x=.5,l=0,u=1,f,g,pg=1e-8;double*wa=(double*)S_alloc(2*m*n+4*n+11*m*m+8*m,sizeof(double));int*iwa=(int*)R_alloc(3,sizeof(int));char task[60];strcpy(task,"START");
 while(1){setulb_dbg(n,m,&x,&l,&u,&nbd,&f,&g,100.,&pg,wa,iwa,task,-1,isave);
  if(!strncmp(task,"FG",2)){double z=fmin(1,fmax(0,4*(x-.75)));f=10*(x-.6)*(x-.6)+1e100*z*z*(3-2*z);g=20*(x-.6)+24e100*z*(1-z);}
  else if(strncmp(task,"NEW_X",5))break;}
 return mkString(task);}
