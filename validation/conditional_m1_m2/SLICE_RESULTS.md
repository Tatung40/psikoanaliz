# M2 supplementary evidence

Research only. Base 73ceb3e0, orientation and slicing registered in 472022fa,
one refinement registered in e285179f. Original classifications stand.
No separate full reviewer reports were available in the draft discussion.
This reconciles reproducible claims against the frozen equations and archive.
M1 remains partial. Directional examples do not establish quadrature-to-LAN transfer.

## Signs and digits

Under the registered residual y-Ru-Hw the first-coordinate profile is
(x-u)^2 + max(.7u,0)^2. Thus T(+1)=100/149 and T(-1)=1.
Reversing R gives T(+1)=1. The two signs describe different problems.
Both languages checked primal and dual witnesses in both orientations.
For the separate frozen e1 case at t=2, Phi(-1)+Phi(-3) lies in
[.16000515196308712,.16000515196308718] by Python and
[.16000515196308621,.16000515196308815] by R, outward rounded.
Both exclude the old .16000515196308 half-unit band and satisfy the new
.16000515196309 band. The old failure remains. The t=4.5 anchor stands.

## Independent enclosures

See SLICE_REGISTRATION.md and SLICE_REFINEMENT.md for the inequalities.
In one dimension T is a supremum of affine functions, hence convex.
Verified inside and outside points bracket both ends of its strict sublevel
interval. Endpoint equality has Gaussian mass zero. The two Gaussian tails
are enclosed separately. Each 2048-cell result nests between its frozen
32-cell interval and the new root enclosure. Maximum box width < .001128.

For d=2,4 each feasible primal and dual pair controls a whole slice.
The lower probability sums proven tail mass. The upper subtracts proven
non-tail mass from one, retaining all unaccounted mass. Both engines charge
all omitted Poisson weight after 16 terms. Python uses rational witness
evaluation, outward binary64 intervals and a positive normal series.
For |x| <= 4.01 the omitted sum is at most
4.01^202 / 203!! / (1-4.01^2/205) < 1e-50.
The factor 1/sqrt(2 pi) is bracketed by .3989422804014326 and
.3989422804014328 (also follows from the Machin bounds in gaussian.py).
R uses separate reduced-system proposals, directed MPFR functions and
outward arithmetic. Validity assumes IEEE basic operations and square root,
without unsafe math optimizations. Solver accuracy is never the certificate.
Loose primal and dual brackets contain the full tighter brackets in both
problems. This is stronger than a test of nonempty intersection.

Final enclosing hulls for compact display only. Each implementation must
meet the width criterion independently. Full endpoints in python_slice.jsonl,
refined.json and slice_r.txt. Agreement alone proves nothing.

| d | m | t=2 | t=4.5 |
|---|---|---|---|
|1|12|[.17585443234,.17585443241]|[.03703056630,.03703056633]|
|1|24|[.17533184386,.17533184394]|[.03692252172,.03692252175]|
|2|12|[.393944,.397344]|[.112128,.116184]|
|2|24|[.393230,.396787]|[.111819,.115979]|
|4|12|[.753983,.761010]|[.355687,.364461]|
|4|24|[.753663,.757725]|[.354911,.361112]|

Initial Python 11/12, R 12/12 at width .01. The initial Python (4,24,4.5)
width .01049204 missed. With eight subintervals per original center and
the tighter spectral bound both engines met 12/12. Final widths there
were .00620014 or less in Python and .00607202 or less in R. Refinement
uses 4096 alternative proposals and one null, independent of subinterval
count. R reused proposals. Python regenerated them once in a separate process.
No general efficiency or accuracy claim follows outside the tested designs.

| Run | CPU seconds | Process peak RSS bytes |
|---|---:|---:|
| Python initial |5.796875|78372864|
| Python separate refinement |2.796875|90402816|
| R both stages |4.51|154775552|
| Python separate 2048 boxes |2.953125|73273344|
| R separate 2048 boxes |.25|148561920|

For d=4,m=24 alone Python used 1.375 + 2.796875 seconds and R 2.79
seconds including refinement. CPU readings follow the archived process
timers. R result lines within each design report cumulative design CPU.
R startup emitted locale warnings. No fit or random data were used.

## Reproduction

From this directory with the parent dependencies and direct.c bridge built,
run the following with Python assertions enabled. Preserve archived outputs
by using a scratch copy. The box drivers execute only frozen helper definitions
and the new grid. Saved logs omit trailing spaces.

```
python slice.py > python_slice.jsonl
python slice.py --refine > refined.json
Rscript --vanilla slice.R > slice_r.txt
python box2048.py > box_py.txt
Rscript --vanilla box2048.R > box_r.txt
python verify_slices.py
Rscript --vanilla holm_endpoints.R
```

Both endpoint checks passed with M=2,6, missing slots, exact ties, genuine
zero and a rank reversal. Python uses integer hundredths and R checks
p.adjust with explicit n against the same exact targets. The finite grid
[-2,2] gives zero hits at x^2 >= 9 despite positive Gaussian mass.
The scripts exercise fixed deterministic examples, not production inference.
