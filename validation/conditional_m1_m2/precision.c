/* Positive-product directed likelihood on the original binary64 coefficients. */
#include <mpfr.h>
#include <stdlib.h>
#define D MPFR_RNDD
#define U MPFR_RNDU
#define N MPFR_RNDN
__declspec(dllexport) int logbound(const double *a, int patterns, int bits,
                                    int k, int A, int side, double *out) {
    if (!((k==24 && A==12) || (k==32 && A==15)) || patterns<1) return 0;
    mpfr_rnd_t r=side?U:D, opp=side?D:U;
    mpfr_t sd,x,b,v,s,t,h,joint,weight,den,total,delta,fac[24];
    mpfr_inits2(bits,sd,x,b,v,s,t,h,joint,weight,den,total,delta,(mpfr_ptr)0);
    mpfr_t *p=malloc(patterns*sizeof(mpfr_t));
    if (!p) abort();
    for(int i=0;i<24;i++) mpfr_init2(fac[i],bits);
    for(int i=0;i<patterns;i++){ mpfr_init2(p[i],bits);mpfr_set_zero(p[i],1); }
    mpfr_const_pi(den,opp);
    mpfr_mul_ui(den,den,2,opp);
    mpfr_sqrt(den,den,opp);
    mpfr_mul_ui(den,den,k,opp);
    for(int j=-A*k;j<=A*k;j++){
        mpfr_set_si(weight,-j*j,N);
        mpfr_div_ui(weight,weight,2*k*k,r);
        mpfr_exp(weight,weight,r);
        mpfr_div(weight,weight,den,r);
        for(int y=0;y<2;y++){
            /* P increases, Q decreases in theta. Compute g+(u-g)L
               or (1-u)+(u-g)F directly with the corresponding monotonicity. */
            mpfr_rnd_t dir=y?r:opp;
            mpfr_set_d(sd,a[1],N);
            mpfr_sqrt(sd,sd,j<0?(dir==U?D:U):dir);
            mpfr_mul_si(x,sd,j,dir);
            mpfr_div_ui(x,x,k,dir);
            mpfr_add_d(x,x,a[0],dir);
            for(int i=0;i<12;i++){
                const double *c=a+2+4*i;
                mpfr_sub_d(t,x,c[1],dir);
                mpfr_mul_d(t,t,c[0],dir);
                if(y) mpfr_neg(t,t,N);
                mpfr_exp(t,t,opp);
                mpfr_add_ui(t,t,1,opp);
                mpfr_set_d(b,c[3],N);
                mpfr_sub_d(h,b,c[2],r);
                mpfr_div(h,h,t,r);
                if(y) mpfr_set_d(v,c[2],N);
                else mpfr_ui_sub(v,1,b,r);
                mpfr_add(fac[2*i+y],v,h,r);
            }
        }
        for(int i=0;i<patterns;i++){
            mpfr_set(joint,weight,N);
            for(int l=0;l<12;l++)
                mpfr_mul(joint,joint,fac[2*l+(int)a[51+i*13+l]],r);
            mpfr_add(p[i],p[i],joint,r);
        }
    }
    mpfr_set_si_2exp(delta,side?1:-1,k==24?-76:-102,N);
    mpfr_set_zero(total,1);
    for(int i=0;i<patterns;i++){
        mpfr_add(s,p[i],delta,r);
        if(mpfr_sgn(s)<=0)abort();
        mpfr_log(s,s,r);
        mpfr_mul_ui(s,s,(unsigned long)a[50+13*i],r);
        mpfr_add(total,total,s,r);
        mpfr_clear(p[i]);
    }
    *out=mpfr_get_d(total,r);
    for(int i=0;i<24;i++)mpfr_clear(fac[i]);
    mpfr_clears(sd,x,b,v,s,t,h,joint,weight,den,total,delta,(mpfr_ptr)0);
    free(p);
    return 1;
}
