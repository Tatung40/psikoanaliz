# U12 final isolated candidate: restricted A + narrow v4
Status: PREPARED / COMPILED VALIDATION PENDING. No upstream submission or production change.

## Pins and reuse
R-devel r91057: wch/r-source cfed171b1f1cae28a280c6a811ed96a8f1852be1.
lbfgsb3c 2026-3.5: nlmixr2/lbfgsb3c 26038804edf76139f52f73a7d06fa3286f0e42e3.
The preparer verifies R SHA256 and both package Git blob identities before mutation,
emits patches and original/candidate hashes, and verifies byte-exact reversal.
R v4 comes verbatim from audit/u12-r91057-narrow-warning 282a132.
No broad S or B code is used.

Existing compiled A evidence (recovery_ab) and R v4 run48961958625/artifact16611552547
are retained. No 296-run battery is repeated. Archived A changed one helical record;
v4's matched r91057 battery had 295 optimizer results and one matching caught error.
Neither archive validates this combined candidate or a new platform.

## Exact arithmetic proof and activation domain
Only dcstep case 1 (fp>fx) is changed. Let delta=stp-stx>0, a=-dx>0,
A=(fp-fx)/delta>0, theta=-3A-a+dp<0 and gamma=sqrt(theta^2+a*dp)>0.
Activation additionally requires 0<=stx<stp. Reverse orientation is EXCLUDED.

Let D=gamma-theta=gamma+abs(theta)>0. The identity
gamma^2-theta^2=-dx*dp gives
p=(gamma-dx)+theta=a*(1+dp/D).
If dp>=0 the factor is >=1; theta<dx+dp holds, but dx+dp need NOT be negative.
If dp=-b<0 then T=-theta=3A+a+b>a+b, gamma^2=T^2-ab>b^2,
D>2b and 1-b/D is strictly between 1/2 and 1.
Thus p>0. q-p=D+dp>0 in both cases, so 0<p/q<1.
This proves a positive interpolated step in exact arithmetic, NOT movement of x,
Wolfe convergence, global optimizer recovery, or behavior in cases 2-4.

## Finite arithmetic policy
The archived product theta*gamma and unscaled threshold/denominator are replaced.
New arithmetic is admitted only for binary64, finite operands and positive gamma,
negative theta/dx, forward nonnegative step orientation, h=max(abs(theta),gamma),
abs(dx),abs(dp)<=h and h>=DBL_MIN/(8*epsilon).
Nonzero normalized operands must have exponent difference >=-1018.
The cancellation threshold is (8*epsilon)*(abs(theta/h)+gamma/h+abs(dx/h))*h,
whose multiplication cannot overflow or underflow in this admitted range.
D/h has magnitude in [1,2]. Rationalization computes r directly from normalized
terms, avoiding construction of p, q or theta-gamma at the original large scale.
The factor is checked in [1/2,2], normalized q in [1/2,4], and r is required normal
and strictly between zero and one. Exclusions retain upstream arithmetic.
These are intentional restrictions, not a claim to repair all classic dcstep
overflow/underflow. The unavoidable subnormal-result domain is not expanded.
The status gain threshold guards product overflow; scale>=1 prevents underflow.

## Status and precedence
R retains v4's warning across NEW_X in its existing static state, then checks it
inside relative-reduction termination, after PGTOL and the original driver's
iteration limit. No restoration or early broad warning branch is introduced.
lbfgsb3c retains its existing per-call icsave, and checks the same narrow
zero-step/equal-value/warning/gain condition after each engine's PGTOL.
Its shared driver keeps maxit<fncount FIRST (this limit counts evaluations,
despite the R documentation wording). It bypasses x-tolerance success only for
that narrow warning candidate, so engine PGTOL can precede the warning.
Outside this domain the driver's reltol/abstol behavior is unchanged.
No added C++ mutable shared state or ABI change.

## Prospectively fixed compiled verification
One workflow, no manual rerun:
* R original and candidate builds: minimal same-source ordinary paired runs,
  existing Nash/coupled n=1,2,5,10 recovery at factr=1e7/0, exact analytic gradients,
  original residual no-representable-admitted-step status fixture H=1e307.
* lbfgsb3c original and candidate: both engines, default reltol and reltol=0,
  evaluation-limit and PGTOL precedence; all existing installed upstream tests.
* C, C++ and Fortran scoped arithmetic tests include dp>=0, dp<0, reverse/tiny/
  wide-exponent exclusions, threshold overflow and floating exception flags.
* Forced post-warning PGTOL builds are SEPARATE instrumented candidates, never
  submitted patches. They test branch precedence, not natural trajectories.
* Ordinary-run bitwise equality compares parameters, values, counts, histories,
  gradients, statuses and messages on the selected paired ordinary examples.
* The existing large battery is reused as historical evidence, not asserted anew.
* No full R make check/check-devel or cross-platform claim is made.

Only evidence/FINAL_STATUS.txt plus successful individual logs establishes these
new gates passed. Until that artifact exists, patches are unvalidated candidates.
Failure artifacts remain evidence; no retrospective PASS or threshold changes.

## Technical correspondence draft (send only after inspecting actual results)
Dear John and Matt,
Thank you for the independent checks. We have isolated a restricted forward-case
rationalization and combined it with narrow v4 status handling. The positivity
argument now distinguishes dp>=0 from dp<0 and explicitly excludes reverse
orientation. The new arithmetic uses a bounded normalized domain.
The lbfgsb3c driver also needs narrow suppression of zero-step x-tolerance success,
after its existing evaluation limit, to let PGTOL and the retained warning act.
Our dossier distinguishes optimizer recovery from status correction and preserves
all historical failures. We would welcome your assessment and gladly collaborate
on regression tests, portability checks and any preferred upstream implementation.
[Insert only executed results and immutable artifact links here before sending.]

AI disclosure: Grok/ChatGPT/Claude/Codex assistance and historical attribution
remain as recorded in submission_v4. This candidate's derivation, implementation,
tests and drafting used ChatGPT/Codex assistance. No novelty/priority claim is made;
rationalization is standard cancellation avoidance. No external message was sent.
