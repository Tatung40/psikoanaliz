# Pointwise conservative joint 3PL/4PL likelihood-ratio bound

Status of this document: prospective mathematical protocol, before implementation.
Base: 59b4cd0b6021a439cd2cb4b9c409dc89b0308d16.
No draw, fit, bootstrap, response simulation, pilot, or release is authorized by this document.

## 1. Claim and mathematical assumptions

The claim is pointwise: fix a true parameter in a composite item-specific null.
Assume positive limiting group proportions; an identifiable marginal multigroup
model on the reference N(0,1) metric; finite fixed focal means and strictly positive
finite focal variances; positive-definite efficient residual Fisher information;
and consistent global likelihood maximizers, or accepted numerical maximizers
whose log-likelihood loss is o_p(1). "Accepted" is a mathematical approximation
assumption, not a synonym for a software convergence flag.

Assume the observed-data likelihood and its numerical approximation admit the
pointwise LAN/Chernoff cone expansion with negligible local numerical error.
At the fixed point, a is positive, g<u, and every non-genuine computational wall
is inactive. Genuine g=0 and u=1 faces are allowed. Computational endpoints
a=.1 or 5, |b|=6, g=.5 and u=.5, covariance-ridge activity, and the g=u=.5
flat model are outside the operational release domain.

No uniform claim is made along sequences with vanishing information, disappearing
group proportions, approaching computational walls, or deteriorating numerical
approximation. No uniform positive epsilon/delta is introduced.

For fixed regular parameters, the binary observed-response vector has finitely
many patterns, each with positive marginal probability. Logistic/normal marginal
probabilities have locally dominated derivatives: Gaussian tails integrate the
finite-order polynomial/exponential envelopes arising from logistic derivatives
at finite fixed parameters. A positive-probability local smooth extension of the
finite pattern probabilities gives DQM and LAN, including one-sided asymptote
faces. Identification, positive efficient information, consistent maximizers,
and the numerical approximation conditions remain explicit assumptions. The
box has polyhedral tangent cones, so it is Chernoff regular. These facts give the
pointwise cone likelihood-ratio limit; they do not prove those assumptions for
every project dataset or certify a particular optimizer.

## 2. Nested hypotheses and nuisance count

Within each fit scope all anchor item parameters are shared and estimated.
S={M3,M7}; for the tested item i let T=S minus {i}.
Omnibus H1 frees (a,b) on (S,S), H0 on (T,T).
Uniform H1 frees (a,b) on (empty,S), H0 on (empty,T).
Nonuniform H1 frees (a,b) on (S,S), H0 on (T,S).
Thus the tested dimension is the stored H1-H0 parameter-count difference:
three groups give d=4,2,2; a pair gives d=2,1,1.
The other studied item remains free under the item-specific null.

All 12 g coordinates are free shared nuisances for 3PL; u=1 is fixed.
All 12 g and 12 u coordinates are free shared nuisances for 4PL.
Use the structural upper dimension m=12 or 24 in every scope. It is not
multiplied by the number of groups, estimated from activity, or reduced to the
studied item or to an unproved m_star. Solver active-set steps do not change it.
The registered operational scope has 12 items, three groups and two studied
nonanchors; pairwise subfits retain all items and use the pair's first reference.

## 3. Pointwise Gaussian domination proof

Profile regular, unconstrained nuisance directions. The residual coordinates
are the tested contrast and the free shared asymptotes. Recenter genuine upper
faces using 1-u. Unrestricted tangent cone C1 contains the null tangent cone C0:
the null only adds contrast equalities, leaving the same nuisance restrictions.
For the whitened Gaussian score Z, the cone LR is
  Lambda = dist^2(Z,C0) - dist^2(Z,C1) <= dist^2(Z,C0).

Rotate coordinates so the linear span of C0 is the nuisance subspace.
C0 = {0} x K, with K a nonzero closed convex cone in R^m; any regular inactive
asymptote directions are lines in K. The independent Gaussian blocks are
U~N_d(0,I) and V~N_m(0,I), so
  dist^2((U,V),C0) = ||U||^2 + dist^2(V,K).

A null local nuisance drift eta belongs to K. Since K+eta is a subset of K,
  dist(V+eta,K) <= dist(V,K).
This geometric inequality does not establish a uniform LAN approximation.

Choose any nonzero ray R contained in K. It may depend on the fixed null point;
normal rotational invariance makes its distance law independent of its direction.
  dist^2(V,K) <= dist^2(V,R).
Decompose V into a scalar N(0,1) parallel to the ray and an independent
(m-1)-dimensional perpendicular normal. Squared distance to the ray is
  ||V_perp||^2 + min(V_parallel,0)^2,
with law .5 chi-square_(m-1) + .5 chi-square_m.
Adding independent ||U||^2 gives the envelope
  W ~ .5 chi-square_(d+m-1) + .5 chi-square_(d+m),
and Lambda is stochastically dominated by W. This is an upper envelope,
not an assertion that the LR itself has this mixture distribution.

The envelope has a continuous survival function. Pointwise convergence to the
cone limit and domination imply, for each alpha in (0,1),
  limsup P_theta(p_bound <= alpha) <= alpha,
where
  p_bound = .5 chi2.sf(LR,d+m-1) + .5 chi2.sf(LR,d+m).
Setting an unavailable p to one cannot increase rejection. No assertion of
validity conditional on a data-selected "eligible" event is made.

## 4. Multiplicity

Holm uses its planned family roster, under arbitrary dependence. Its standard
true-null union-bound argument applies to pointwise asymptotically super-uniform
p-values for each true item-specific null, with a fixed finite roster.
It therefore controls pointwise asymptotic FWER. The other studied items remain
unrestricted under each null; this is not merely a complete-null argument.
Use M=2 per three-group family, M=6 per pooled pairwise family across all
three pairs. An unavailable member occupies an internal p=1 slot. Do not pool
different families or shrink M. Public unavailable entries remain empty.
Cross-check observed members against R p.adjust(p,method="holm",n=M).

## 5. Operational diagnostics (not a proof of the mathematical assumptions)

Reuse unchanged numerical gates: successful convergence; finite reported
likelihoods and nonnegative finite signed LR; positive integer df from stored
parameter counts; physical native/common projected KKT <=1e-5/person;
positive information on the registered inactive tangent; condition <=1e8;
curvature stability <=.001; common likelihood and LR agreement <=.001;
latent discrepancy <=.005; mapping <=1e-5 where applicable; verified source,
environment and immutable reference hashes.

Reject every negative LR, including a small negative value: do not clip.
Use the existing 1e-6 tolerance only for identifying numerical activity.
Reject computational-wall activity, native covariance-ridge activity,
nonfinite parameters, g>=u, and flatness. Genuine g=0/u=1 activity is allowed.
No diagnostic proves uniform LAN, global maximization, or finite-sample size.

Evidence must describe the same H0/H1 estimands, data, parameter point,
quadrature and signed LR. An archived model-wide PASS is not a receipt for
new data. Missing current-fit KKT/information or independent R-comparison
evidence means unavailable, not an assumed pass. No R fitting path is introduced
into production. Failures have no chi-square, bootstrap or other p fallback.

## 6. Implementation and public contract

Implement the isolated survival-function primitive
p_boundary_upper_bound(LR,d,model), with fixed 3PL=12,4PL=24.
Separate operational eligibility from this arithmetic primitive.
Maintain original estimator, bounds, anchors, focal latent semantics and
quadrature. Do not refit or change any saved result for this work.

Public eligible tables show LR, df, p, Holm and a standard method description.
Unavailable results say:
Bu veri ve model koşullarında güvenilir p-değeri hesaplanamadı.
The joint public presentation does not expose development-status labels.
Internal provenance and immutable historical evidence are retained.
The detailed guide explains pointwise asymptotic conservatism, computational
versus genuine faces, weak identification and lack of a finite-sample guarantee.

## 7. Deterministic verification only

Test all six registered (d,m) combinations d=1,2,4 and m=12,24, critical roots,
monotonicity, range, invalid inputs, fixed m, diagnostic refusals, and planned
Holm with missing slots. R 4.6.1/mirt 1.48 is the pinned reference environment;
arithmetic cross-checks use pchisq(lower.tail=FALSE) and p.adjust, without fitting.

The prior read-only archive anchors 3PL raw/Holm=10/9 and 4PL=6/4 are arithmetic
regression anchors on all numerically eligible archived LRs, not new scientific
evidence or a claim that each passes the stricter computational-wall release gate.
Retain the numerical-eligibility and release-eligibility denominators separately.
No LR, coefficient, failure, threshold, stopped pilot, licence, historical hash
or any of the 699 scientific statuses is edited.

Commit order: this proof/protocol only; implementation/tests; immutable
archive arithmetic regression and R cross-check; guide/report integration.
Targeted tests and exact-SHA PR CI are required. No automatic merge.
