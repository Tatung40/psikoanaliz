# Prospective supplementary M2 audit

Base 73ceb3e0. Keep the original archive, failed last digit, tolerances, initial boxes and pending separate 2048-box check. No M1 execution, fitting, inference release or change to registered cones.

## Orientation check before execution

PR #316 uses y-Ru-Hw with w>=l. For H=I, y=l=0, R[0,0]=+7/10,
the profiled cost at u is (x-u)^2 + (.7u)_+^2. Thus for x=+1 the
minimizer is 100/149 and T=100/149. For x=-1 it is -1 and T=1.
The requested T(+1)=1 holds for y+Ru-Hw (or a reflected nuisance
orthant), not this PR's convention. Test both orientations, both signs
and m=12,24 without reassigning the original definition. Check via
primal and dual witnesses. Preserve the t=2 half-last-digit failure,
also compare to the prospectively rounded .16000515196309, retaining
.03071608581153 for 4.5. Do not change the original anchors.

## Additional slicing checks

Use the original mixed designs and t=2,4.5. d=1 bracket the two roots
by verified opposite signs and convexity, aiming at width <=1e-8.
In d=2,4 decompose X=e s+z, e the normalized first d entries of
(100,-75,61,-52). P=I-ee'. Use N=4096 equal s intervals in [-4,4],
account for all omitted mass. No accepted solver flag alone. Test the
parent .01 absolute width criterion separately per implementation.

At each center use a feasible primal (u,w), r=y-Ru-Hw, and feasible dual
b, k=R'b, qL<=q0<=qU. Reuse the primal u+z,w and the same dual over
the entire slice. Direct expansion yields
 L=2s e'u-||u||^2-||r||^2+qL+2z'R'r+(1-||RP||_F^2)||z||^2 <= T
 U=s^2+2s e'k+qU-2b'(y-Hl)+||b||^2+||k||^2+2z'k+||z||^2 >= T.
Use minimum L and maximum U scalar offsets over the s interval.
Require positive quadratic coefficients. Conditional on s, a||z||^2+2z'v
has law a times a noncentral chi-square with d-1 df and noncentrality
||Pv||^2/a^2, minus ||Pv||^2/a. This integrates d-1 directions at once,
bounding a quadratic form, never approximating the cone or discarding
a nuisance coordinate. Enclose Poisson mixtures by nonnegative partial
sums and omitted mass. Use independent directed R and Python arithmetic.
Bound both null and alternative optima inside deliberately loose brackets
from w=l+100*ones, u=0, and b=-H^{-1}(100*ones). Require containment
of the entire tight primal-dual brackets (not just intersection).
Verify tied and missing Holm members for M=2,6 against exact expected
fractions and R p.adjust. Exhibit a zero-grid tail miss. Report failures,
CPU, peak process memory and bracket widths separately. No scope promotion.
