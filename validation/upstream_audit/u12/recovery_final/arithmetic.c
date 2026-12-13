#include <assert.h>
#include <fenv.h>
#include <stdio.h>
#include "ratio.h"
int main(void) {
 double r=0.;
 feclearexcept(FE_ALL_EXCEPT);
 assert(u12_case1_ratio(-3e100,3e100,-1.,4.,0.,1.,0.,&r));
 assert(r>0. && r<1.);
 assert(u12_case1_ratio(-3e100,3e100,-1.,-4.,0.,1.,0.,&r));
 assert(!u12_case1_ratio(3e100,-3e100,1.,-4.,1.,0.,0.,&r));
 assert(!u12_case1_ratio(-3e-300,3e-300,-1e-301,4e-301,0.,1.,0.,&r));
 assert(!u12_case1_ratio(-3e307,3e307,-1.,4.,0.,1.,0.,&r));
 assert(!u12_case1_ratio(-3e100,3e100,-1.,4.,0.,1.,1e90,&r));
 assert(u12_gain_exceeds(1.,0.,1.));
 assert(!u12_gain_exceeds(1.,DBL_MAX,DBL_MAX));
 assert(u12_gain_exceeds(DBL_MIN,0.,DBL_MAX));
 assert(!fetestexcept(FE_OVERFLOW|FE_UNDERFLOW|FE_INVALID|FE_DIVBYZERO));
 puts("C/C++ scoped arithmetic and exclusion tests PASS");
 return 0;
}
