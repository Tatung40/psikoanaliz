# Paired six-dataset pilot feasibility | prospective registration

Parent: a5ea2e45a745e76338540480f8e12c6861a5c2e5 (U1).
Authorization pending. Research only. U1, the stopped original Stage A/B/C,
all existing LR gates, 699 statuses, historical failures and the ledger are
unchanged. This is a new, narrower paired engineering screen, not an amendment
of U1, a size study, an inference release or a claim of global identification.
No fits or response generation are authorized by this registration.

## Independent mathematical audit

Let all item slopes be strictly positive and u>g. The two Bernoulli
response factors of an item, multiplied by 1+exp(-a(theta-b)), span
1 and exp(-a theta): their coefficient determinant is nonzero because
u-g>0. Products of anchor response factors consequently span
exp(-s theta)/D(theta) for distinct slope subset sums s and common positive
denominator D. This is an extended Chebyshev system: ordered real
exponentials have nonzero Wronskian (positive exponentials times a
Vandermonde determinant). For k distinct sign-change locations, choose
k+1 distinct exponents and solve the k homogeneous evaluation equations.
A nonzero combination has at most k real zeros counting multiplicity,
so its specified zeros are simple and it has no other zeros. Choose
the overall sign to match the difference. Integrating their product
against a positive density gives a strictly positive integral unless
the difference vanishes identically.

* A (proved under explicit premises): known common anchor curves and
  known common positive latent density. A difference of two studied
  logistic-asymptote ICCs, after multiplication by both positive
  denominators, has at most four distinct exponential terms (exponents
  0, a, a', a+a'), hence at most three sign changes. Two anchors with
  distinct positive slopes have four distinct subset sums and suffice.
  Three positive-slope anchors suffice even if slopes coincide.
  Equality of the joint pattern laws supplies zero integrals against
  all those anchor weights, a contradiction for a nonzero difference.
  Equal ICCs identify g,u,a,b when u>g and a>0 (limits, midpoint, derivative).
* B (proved): with common known nonflat anchors, two distinct normal
  densities have at most two crossings, by the quadratic log-density
  ratio. Two positive-slope anchors have at least three distinct subset
  sums. Equal anchor-pattern laws therefore imply the same normal
  density. This does not identify unknown anchors simultaneously.
* C (proved): fixed reference N(0,1) and three shared nonflat item curves
  (or two with distinct slopes) suffice to identify all other reference
  curves by A, even if those shared items need not be anchors.
  All anchors then agree across representations; B identifies each
  focal latent; A identifies each focal studied ICC. Apply only after
  the actual registered reference-link transformation and equality map.
  This applies to all six joint/pairwise charts within their correctly
  specified models. It is a sufficient implication, not a global proof.
* Open condition R: every two regular representations of the reference
  law share three such item curves or two with distinct slopes.
  R implies ID: a correctly specified null law has no regular
  admissible H1 representation with nonzero tested physical delta.
  Neither R nor ID is established by local rank, a finite grid, an
  absence of observed aliases, or an optimizer return. A nonidentical
  regular alias must change at least ten reference curves, hence at
  least eight of ten anchors. Flat corners are excluded by nonflatness
  and rank, not evidence of a regular null alias. No claim of absence of
  other aliases. No global box search registered.

### Pilot switch and veto audit

Under the parent regular finite-fibre, compactness, nondegeneracy,
correctly specified null, numerical error and localization premises,
a matching regular H1 pilot at rate O_p(A^(-1/2)) has delta=O_p(A^(-1/2))
under ID. More generally on the U-pass event, the inverse-minor
localization gives O_p(sqrt(log(n)/A)); to show the registered switch
takes its score branch with probability tending to one, use the
stronger root-A rate from the own-chart physical normal-residual and
local curvature conditions, not just the on-pass preliminary rate.
Define A=sum a_g as the total pilot size. Then A delta'J delta=O_p(1)
on that branch, so the threshold d+4 log(n) diverges. A feasible
information-metric projection onto the null stays root-A close because
the matching null point is a feasible competitor and the metric is
uniformly well conditioned locally. The full-span holdout score expansion
in ORTHOGONAL_AUDIT.md yields pointwise chi-square under those conditions,
including genuine endpoints. H1 U-screen/score/refusal events need not
be independent; they only delete rejections. No conditional-on-pass size
claim. If ID fails, the switch can take the Wald branch at a null law.
A passed gate alone cannot rule this out.

A prospective veto may use p_final=max(p_initial, p_j over accepted
null fits). For a sufficient size argument, a pilot-measurable choice
of a matching regular null candidate among a finite prespecified
start list must be root-A localized, and its null-score construction
must complete with probability tending to one (or the procedure must
otherwise refuse on its missing event). For that candidate the parent
independent-pilot oracle argument applies; p_final cannot be smaller.
Pilot selection must not use holdout scores; gate-passing conditional
p-values are not themselves proved uniform. Merely running several
starts, or conditioning on whichever start passed, does not establish
the sufficient event. If a remote null representation exists but all
starts miss it, no local veto supplies a guarantee on the Wald branch.
Without ID or the stated sufficient veto event, validity is unresolved.

For a regular fixed H1 alternative separated by positive distance
from the closure of the corresponding null image, assume the pilot
reaches a regular matching H1 representative with nonzero tested delta
and all H1 gates pass with probability tending to one. Then A delta'J
delta is order A, and the holdout adjusted score J delta + mean(r)
has a nonzero limiting vector (mean(r) tends to zero at the matching
law). The squared Wald-type statistic diverges under nonsingular
studentization; no null U-screen passes asymptotically, so a valid veto
cannot reduce this consistency. This is conditional, not a realized
power or finite-sample claim. Neither a finite-sample Wald-branch/null
pass coincidence nor low empirical discrepancies prove or refute ID.
Fixed misspecification separated from the H1 image can be refused
asymptotically; local misfit along the tested direction is not
distinguishable from DIF in general.

## Frozen paired screen: exactly six datasets

Reuse the U1 law 1, N_g=1000, three balanced groups, twelve items, M3/M7
studied, ten anchors, original physical box, reference R, and M3 joint
omnibus sentinel (d=4) only. No other slot or law is run. For each model
use U1's existing stage-1 SHAKE256 domain and indices for replicates
1,2,3 at N_g=1000, law 1, and its certified lexicographic pattern
inversion; these are a prospective subset of U1's planned streams,
not additional independent datasets. If any such response data were
already generated, inspect the immutable ledger first and stop for
reconciliation rather than duplicate or silently reuse them. Order by
replicate then model (3PL then 4PL); keep streams, participant order,
pilot assignment and raw bytes identical between methods within each
dataset. Pilot/holdout per group: 300/700 and 400/600 respectively.
Thus (A,b)=(900,2100) or (1200,1800); n=3000. Never alter assignment
or replace a dataset. Freeze source, seeds and executable manifests
before any draw; independent R replay as in U1.

Exactly one cold pilot H0 candidate and one cold pilot H1 candidate
per dataset. Reuse the H0 output for U1; no additional veto fit is
authorized by this screen. Use mirt 1.2.0 and the exact run() fit
construction in core/python_mirt_dif.py at the parent: strict
InvarianceSpec, reference group reference, max_iter=20000, tol=1e-9,
n_quadpts=61, original deterministic cold initialization and bounds.
For joint omnibus M3, H0 frees M7 a,b and H1 frees both M3/M7 a,b across
groups (as returned by joint_design); all remaining equalities including
shared asymptotes and latent freedoms are unchanged. Validate the actual
design maps and parameter counts before execution. Do not call a
production inference path or fit other scopes. The native fit is a
proposal only: continuous-normal M1 bounds and physical checks remain
required. No retries, warm-start rescue, anchors-only fit, alternative
starts, refits or holdout optimization. Cold H1 feasibility is not
evidence about the proposed anchors-initialized or multi-start veto
implementation; those require a separate protocol.

### Endpoints and curvature distinction

1. U1 sentinel: apply ORTHOGONAL_U1_NULL_PROTOCOL.md exactly, all
   inherited checks and M1 budgets, U-screen, group-centred empirical
   covariance and verified score/tail calculation. Do not remove its
   observed embedded-H1 gate. Engineering outputs are private research
   diagnostics, not reported inferential results. Record every gate
   reached and every refusal. No source/gate relaxation, fabricated
   receipt, or reuse of a refused result.
2. Separate H1 pilot readiness: independently verify its own physical
   chart, feasibility, convergence, KKT/normal residual (including
   <=A^(-3/4)), own-point observed curvature/conditioning, positive
   full expected Fisher, nuisance and tested Schur blocks for pilot
   and holdout weights, wall/ridge/flatness, same source integrity
   and M1 numerical budgets. Use verified physical sign maps and
   condition <=1e8. Perform the exact U1 U-screen at H1 using independent
   holdout counts (signed U and outward comparison, widths <=1/a_g).
   Record whether the candidate passes these pilot checks. This is an
   H1 readiness endpoint, not a completed inference endpoint.
3. For an H1-ready candidate, enclose the pilot switch statistic with
   pilot information J and A total; threshold fixed d+4 log(n).
   Unresolved comparisons are refused. For a score-branch candidate,
   attempt the single verified metric projection onto the feasible
   H0 physical equality set, using the full pilot expected information
   at H1, retaining all coordinates; verify primal feasibility and
   projection optimality/gap independently. Require a certified
   projection displacement error <=A^(-3/4) in physical norm, or
   refuse as unresolved. Record computational-wall and flat-corner
   checks after projection. Recompute expected matrices and holdout
   group-centred covariance at the projected point using U1's
   verified projection and averaging arithmetic. For a Wald-branch
   candidate, use holdout J and raw projected score at H1 for the
   separate proposed Wald geometry. Require verified covariance and
   enclosures with U1 numerical budgets. Record readiness of geometry
   and cost only; do not compute any H1-switch test p-value or
   significance decision. No veto inference or alternate start.
   H1 geometry-readiness and U1 completion are different endpoints,
   not interchangeable power/acceptance metrics.
4. Observed curvature: distinguish the H0 own Hessian, H1 full observed
   matrix at embedded H0 (including all tested/nuisance directions),
   and H1 own Hessian. Record each when reached, with spectral bounds,
   not just a convergence flag. At the H1-projected null, record the
   embedded-H1 observed matrix as a separate research diagnostic;
   a negative eigenvalue cannot become a pass by substituting expected
   Fisher. The H1 readiness endpoint and the proposed score-only
   geometry check use expected Fisher for projection, not for proving
   observed likelihood curvature. No inference gate is removed in
   U1 or LR. H1 pilot own-chart observed curvature is required for
   the present readiness check; an embedded-H1 observed failure is
   recorded and prevents any claim of existing-gate eligibility.
   Do not call H1 readiness a validated replacement for U1.

Report two separate U1 sentinel results with the inherited 97.5%
two-sided exact intervals and the zero-success futility signal.
For H1 readiness/geometry give descriptive counts by model and data
pair, including joint completion, H0 only, H1 only and neither.
Three replicates cannot establish acceptable rates or calibration;
576 correlated parent slots are not replications. No estimate of
power, Type I error, superiority, or sample-size recommendation.
Preserve Holm M=2/6 outside this one-sentinel screen; no family
adjustment/test output from this screen and no release.

Independently verify in R the first dataset per model, both candidates
at identical supplied coefficients through every reached gate,
including early refusal/curvature and switching/geometry where
applicable. If the first completed U1 or H1 geometry per model is
outside these, verify it too. Distinguish identical-input arithmetic
verification from independent optimizer equivalence. Reuse parent
tolerances and separate outward proofs, require compatible enclosures
and exact gate classification. Missing parity or inability to verify
a required step stops progression with partial evidence only.

## Resource and integrity limits

One process worker, single BLAS thread; aggregate Python/R/children
CPU <=90 minutes and elapsed <=180 minutes, <=900 s elapsed per dataset
including both methods and R checks, peak aggregate RSS <=2 GiB.
These are exploratory caps, not expected durations or thresholds for
science. If pilot-only implementation or certified projection cannot
be prepared within the limit, report blocked before generation.
Reserve each planned dataset and each candidate call append-only before
execution and fsync outcomes. Log candidate, run/source/runtime hashes,
gate values, failure codes, per-stage CPU/wall/peak memory and missing
counts. No redraw, retry, extension, replacement or threshold change.
Any identity, infrastructure, timeout, resource or parity failure stops
the screen and preserves all partial evidence. No automatic continuation
of the other eighteen U1 datasets or any size/power study.

Authorization requested only for this six-dataset, two-candidate
feasibility screen after freezing and verifying the executable manifest.
No draws, fits, implementation activation, inference promotion, merge
or historical modification is authorized by this registration.
