#include <mpfr.h>
__declspec(dllexport) void directed(double *x,int *n,int *op,int *up){
 mpfr_t t; mpfr_init2(t,90);
 mpfr_rnd_t r=*up?MPFR_RNDU:MPFR_RNDD;
 for(int i=0;i<*n;i++){
  mpfr_set_d(t,x[i],MPFR_RNDN);
  switch(*op){
   case 1:mpfr_exp(t,t,r);break;
   case 2:mpfr_log(t,t,r);break;
   case 3:mpfr_sqrt(t,t,r);break;
   case 4:mpfr_erf(t,t,r);break;
   case 5:mpfr_const_pi(t,r);break;
  }
  x[i]=mpfr_get_d(t,r);
 }
 mpfr_clear(t);
}
#include <windows.h>
#include <psapi.h>
__declspec(dllexport) void peak(double *p){
 PROCESS_MEMORY_COUNTERS c;
 *p=GetProcessMemoryInfo(GetCurrentProcess(),&c,sizeof(c))? (double)c.PeakWorkingSetSize : -1;
}
