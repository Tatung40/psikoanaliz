import re,sys
src=open('lbfgsb.c').read()
def sub(s,a,b):
    assert s.count(a)==1,a[:60]; return s.replace(a,b)
A_old="""	p = gamm - *dx + theta;
	q = gamm - *dx + gamm + *dp;
	r__ = p / q;
	stpc = *stx + r__ * (*stp - *stx);
	stpq = *stx + *dx / ((*fx - *fp) / (*stp - *stx) + *dx) / 2. * (*stp"""
A_new="""	p = gamm - *dx + theta;
	/* A: gamma + theta cancels when they have opposite signs; gamma^2 - theta^2 = -dx*dp
	   gives gamma + theta = dx*dp/(theta - gamma), whose denominator is a sum of magnitudes.
	   Used only when the naive p has lost all significant digits. */
	if (theta * gamm < 0. &&
	    fabs(p) <= 8. * DBL_EPSILON * (fabs(gamm) + fabs(*dx) + fabs(theta)))
	    p = -*dx * ((theta - gamm) - *dp) / (theta - gamm);
	q = gamm - *dx + gamm + *dp;
	r__ = p / q;
	stpc = *stx + r__ * (*stp - *stx);
	stpq = *stx + *dx / ((*fx - *fp) / (*stp - *stx) + *dx) / 2. * (*stp"""
B_state_old="""    double ftest, fm, gm, fxm, fym, gxm, gym;
"""
B_state_new="""    double ftest, fm, gm, fxm, fym, gxm, gym;
    ls_brackt = &brackt; ls_stx = &stx; ls_sty = &sty;
"""
B_decl_old="""static void dcsrch(double *, double *, double *,"""
B_decl_new="""static int *ls_brackt; static double *ls_stx, *ls_sty; /* B: read-only view of dcsrch state */
static void dcsrch(double *, double *, double *,"""
B_ls_old="""	if (*stp == 1.) {
	    F77_CALL(dcopy)(&n, &z[1], &c__1, &x[1], &c__1);
	} else {
	    for (int i = 1; i <= n; ++i) {
		x[i] = *stp * d[i] + t[i];
	    }
	}
    } else {
	strcpy(task, "NEW_X");"""
B_ls_new="""	if (*stp == 1.) {
	    F77_CALL(dcopy)(&n, &z[1], &c__1, &x[1], &c__1);
	} else {
	    for (int i = 1; i <= n; ++i) {
		x[i] = *stp * d[i] + t[i];
	    }
	}
	/* B: a bracketed trial that reproduces the best point exactly cannot change the
	   search state; section the bracket instead (Fletcher 1987, tau = 0.1). The new
	   step lies strictly inside [stx, sty] within [0, stpmx], so it is feasible and
	   dcsrch accepts it on re-entry. Skipped if the sectioned point is also a null trial. */
	if (*ifun > 1 && *ls_brackt && *ls_sty != *ls_stx) {
	    int same = 1, same2 = 1;
	    double s2 = *ls_stx + .1 * (*ls_sty - *ls_stx);
	    for (int i = 1; i <= n; ++i) {
		double xs = *ls_stx * d[i] + t[i];
		if (x[i] != xs) same = 0;
		if (s2 * d[i] + t[i] != xs) same2 = 0;
	    }
	    if (same && !same2) {
		*stp = s2;
		for (int i = 1; i <= n; ++i) x[i] = *stp * d[i] + t[i];
		*xstep = *stp * *dnorm;
	    }
	}
    } else {
	strcpy(task, "NEW_X");"""
S_old="""	    csave);
    if (info != 0 || iback >= 20) {"""
S_new=open('S.patch').read()
S_new="\n".join(l[1:] for l in S_new.split("\n") if l.startswith("+") and not l.startswith("+++"))
S_new="""	    csave);
"""+S_new+"""
    if (info != 0 || iback >= 20) {"""
def make(v):
    s=src
    if 'A' in v: s=sub(s,A_old,A_new)
    if 'B' in v: s=sub(s,B_decl_old,B_decl_new); s=sub(s,B_state_old,B_state_new); s=sub(s,B_ls_old,B_ls_new)
    if 'S' in v: s=sub(s,S_old,S_new)
    open(f'v/lbfgsb_{v}.c','w').write(s)
for v in ['O','A','B','S','ABS','AS']: make(v)
