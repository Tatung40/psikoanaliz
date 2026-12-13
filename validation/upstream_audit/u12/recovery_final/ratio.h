#include <math.h>
#include <float.h>
#ifdef __cplusplus
#define U12_FINITE std::isfinite
#else
#define U12_FINITE isfinite
#endif
/* U12 A: forward case-1 cancellation only; no change outside this domain. */
static int u12_case1_ratio(double theta, double gamma, double dx, double dp,
                          double stx, double stp, double p, double *ratio)
{
    double h, tn, gn, dn, pn, den, factor, qn, rr, cutoff;
    int eh, ev, i;
    double v[4];
    if (FLT_RADIX!=2 || DBL_MANT_DIG!=53 || DBL_MAX_EXP!=1024 || DBL_MIN_EXP!=-1021) return 0;
    if (!U12_FINITE(theta) || !U12_FINITE(gamma) || !U12_FINITE(dx) ||
        !U12_FINITE(dp) || !U12_FINITE(stx) || !U12_FINITE(stp) || !U12_FINITE(p) ||
        !(stx >= 0. && stp > stx && dx < 0. && theta < 0. && gamma > 0.))
        return 0;
    h = fmax(fabs(theta), gamma);
    if (fabs(dx) > h || fabs(dp) > h || h < DBL_MIN/(8.*DBL_EPSILON))
        return 0;
    /* Admit normal normalized operands/results only; otherwise retain upstream. */
    frexp(h, &eh);
    v[0]=theta; v[1]=gamma; v[2]=dx; v[3]=dp;
    for (i=0; i<4; ++i) {
        if (v[i] != 0.) {
            frexp(fabs(v[i]), &ev);
            if (ev-eh < -1018) return 0;
        }
    }
    tn=theta/h; gn=gamma/h; dn=dx/h; pn=dp/h;
    cutoff=(8.*DBL_EPSILON)*(fabs(tn)+fabs(gn)+fabs(dn));
    if (fabs(p) > cutoff*h) return 0;
    den=tn-gn; /* opposite signs, magnitude in [1,2] */
    factor=1.-pn/den;
    qn=(gn-dn)+gn+pn;
    if (!(factor >= .5 && factor <= 2. && qn >= .5 && qn <= 4.))
        return 0;
    rr=(-dn)*(factor/qn);
    if (!(U12_FINITE(rr) && rr >= DBL_MIN && rr < 1.)) return 0;
    *ratio=rr;
    return 1;
}
/* scale>=1: prevent overflow without changing a finite-product comparison. */
static int u12_gain_exceeds(double gain, double tol, double scale)
{
    if (!(U12_FINITE(gain) && U12_FINITE(tol) && U12_FINITE(scale) &&
          gain > 0. && tol >= 0. && scale >= 1.)) return 0;
    if (tol > DBL_MAX/scale) return 0;
    return gain > tol*scale;
}
