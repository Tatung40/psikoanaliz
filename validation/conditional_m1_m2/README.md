# Initial audit — partial, research only

Registration 0f98fb62 before numerical execution. Initial results retained.
The 20-minute cutoff elapsed during a stalled file listing (3548.78 s tool
duration). No more numerical trials after that. Only aggregation and
preservation of existing evidence. The supplementary 2048-box run did not
start. Neither transfer to actual response likelihoods nor release is established.

| successful numerical phase | process CPU s | process peak working set bytes |
|---|---:|---:|
| Python M1 | 1.500 | 57913344 |
| R M1 | 11.840 | 143941632 |
| Python M2 | 2.250 | 71217152 |
| R M2 | 0.810 | 148590592 |

Windows measurements start after imports, exclude build and earlier aborted
checks, and use separate processes. Original scripts retained. R 4.6.1,
Rtools45 MPFR/GMP, Python pr305-v3-env. In a scratch copy on Windows use
python extract.py to recover the original hashed raw outputs and shared nodes.
python summarize.py aggregates saved binary64 endpoints as exact fractions.
For future reproduction use a separate scratch copy, run python python_audit.py,
then generate nodes.bin with np.genfromtxt('nodes.csv',delimiter=',',skip_header=1).astype('<f8').tofile('nodes.bin').
Build gcc -O2 -shared direct.c -lmpfr -lgmp -lpsapi -o direct.dll with Rtools
bin on PATH. Run Rscript --vanilla audit.R, python gaussian.py and
Rscript --vanilla gaussian.R. Use external time limits as registration specifies.
Do not overwrite retained evidence. Raw CSV endpoints use round-trip binary64
decoding. Summary and resource values are descriptive rounded numbers.

## M1

Keys are group, rule (0 continuous), step, face, pattern, in registration
order. Jets 0..5 are p, p', p'', log p, score, negative log curvature.
The shared binary64 arrays reproduce the physical rule construction and
are treated as exact inputs. This excludes runtime summation and export
roundoff from the claim of validating ideal GH nodes. No production call.
Both real-valued mathematical rules use the same exact item coefficients.
The continuous reference uses exact decimal latent settings.

For complex z within .75 of the real axis and shift within .25 of its real
center, 1.22(1.1*.75+.25)<pi/2. Each response factor has modulus <=1.
Cauchy factors for derivatives 0,1,2 are 1,4,32. Python strip plus tail
error before these factors is below 2e-23 by the registered strip formula
and Mills bound at 10. Python exp uses a degree-22 Taylor polynomial on
[-1,1] with remainder <=3/23! before squaring. Binary arithmetic is expanded
by nextafter and Decimal ln widened by adjacent decimals. In R the joint
integrand modulus is below .54 on the panel circles before derivative factors.
GL4 integrates degree 7 exactly. With r=(10/4096)/.75 the total remainder
is <=40*.54*r^8/(1-r) plus two Gaussian tails, below 4e-19. MPFR directed
transcendentals and an outward 2^-50 relative plus 1e-300 absolute guard on
basic IEEE operations cover endpoint rounding. Assumes IEEE nearest binary64
without unsafe reassociation. Constant and symmetric anchors enclosed by both.

For each factor P, |P^(k)|<=a^k P for k=1..3 by logistic differentiation
(including failures). Product differentiation and positive integration give
|p^(k)|<=15^k p. Hence |(log p)'''|<=6*15^3 and the difference bound is
40500. The very loose Taylor check on the absolute scaled increment at 1/32
uses 32|score error| + |information error|/2 + 40500/192. The direct
increment enclosure is much sharper. These are per-pattern directional
checks, not full efficient information or optimizer localization.

summary.json arrays for 61 and 201 contain maxima of absolute error upper
bounds for p, score, information at center and 1024 times log increment,
then counts excluding zero probability error and satisfying the Taylor bound.
54 cases per rule per language. All 1946 intervals intersect, including both
anchors. Max continuous p width <1.07e-14. GH61 excludes zero in 46/54
center probabilities. GH201 excludes zero in 0/54, which cannot establish zero bias.

## M2

Python uses rational verified primal and dual witnesses from joint BVLS.
The nearest dyadic nonnegative proposals are feasible by construction.
R eliminates u and uses reduced projected gradient, independently checked
by intervals. In both, b=-H^{-1}v for v>=0 using H^{-1}=I-11'/(4m)
where 11' denotes the all-ones matrix. All coordinates retained.
Python normal masses use Machin bounds, integer square roots and integrated
alternating exponential series with next-term error (terms decreasing after
index 80 on [0,4]). R uses directed MPFR erf. Each CSV gap is the maximum
alternative center gap, rounded for display. Each projection count includes
the shared null and is reused across thresholds. No discarded box mass.
All 12 coupled brackets per language have mass resolved on both sides.
All remain unresolved at width .01. Width ranges approximately .0177–.0741,
.1624–.3534 and .7484–.7789 for dimensions 1,2,4 respectively.

Frozen e1 last-digit check FAILED at t=2. Python bounds
[.16000515196308712,.16000515196308718], R
[.16000515196308621,.16000515196308815] exclude .16000515196308
even allowing half a printed unit. At t=4.5 Python
[.03071608581153420,.03071608581153421], R
[.030716085811533816,.030716085811534649] are consistent with rounding
to .03071608581153. All six zero-coupling chi-square closed forms agreed
by interval intersection (shared across m). These checks evaluated analytic
expressions separately, not an end-to-end solver replay of each anchor.

Earlier failures preserved here: gcc initially lacked assembler PATH,
Python rejected a square-root upper endpoint above 4 (exact squares now
return equal bounds). Both solvers initially asserted a nonnegative dual
value even when the feasible approximate witness was slightly negative.
That assertion failed. The final code checks compatibility with the zero
primal/dual bracket and uses the original witnesses for every cut.
Compatibility is weaker than the registered loose-bracket containment test.
That test remains unresolved. No acceptance rule was relaxed. Missing-slot
Holm and tie exercises, Bernoulli and finite-grid traps were not executed
before cutoff. M=2/6 unchanged. No historical evidence edits.
