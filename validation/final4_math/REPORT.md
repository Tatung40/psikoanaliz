# Final four: prospective mathematical falsification (not certification)

Base: 8d12ff5271dcd248951933308128af29fb05dc7d. No production/inventory edits.
Latest user authorizes genuinely new mathematical validation. Old failed instances remain immutable. No calibration/retry, simulations, new qualified scope or merge.

## A: affine geometry and exact KKT

Write v=(beta,rho), length75, with category0 slopes/intercepts zero, pure4+4+4, mean0/unit variances, three free correlations. Use the unchanged GH15^3 normalized correlated quadrature and observed-mask likelihood. Let C0 be the archived validated complete75 covariance and L its nonsingular Cholesky factor. The map v=vbar+L u is bijective:
g_u=L' g_v, I_u=L' I_v L, C_v=L C_u L'. This Hessian identity is exact everywhere because the map is affine. A nonlinear Cholesky map instead requires the score-weighted second-derivative term away from stationarity.

Original item bounds become -b-vbar <= L u <= b-vbar (first72 rows). Positive definiteness of the correlation matrix remains required; it is not replaced by independent rho bounds. A trust-region proposal must enforce these constraints and reject non-PD trials. Whitening cannot create/remove a stationary point or convert a boundary into an interior point.

At a constrained maximum: g_i=0 for free coordinates, g_i>=0 at upper bounds, g_i<=0 at lower bounds. On the critical cone g'd=0, d'H d<=0 is necessary. The diagnostic evaluates the archived N350 point, checks analytic score independently by finite differences, and compares two score Jacobians. It reports multipliers, free/critical curvature and affine conditioning. Conditional strict second-order sufficiency requires exact stationarity, strict active multipliers and negative definite critical Hessian; approximate diagnostics do not prove this exactly.

A nonzero bound multiplier excludes a sufficiently small interior stationary neighborhood by gradient continuity, not other basins. Three profile points or local KKT can never prove global nonexistence. Trust-region fitting is justified only after a demonstrated feasible ascent or reproducible premature termination; no blind solver retry here.

## B: efficient nominal score

For an explicitly specified nested nominal alternative
logit p_jk(theta)=a_jk theta+d_jk+delta_jk h(theta), delta=0 under H0,
the observed score integrates the complete response score over the response/mask-specific posterior on the unchanged quadrature. Missing item factors contribute one; their derivatives contribute zero. Conditioning on masks requires the same ignorable/conditional-design assumptions as the original likelihood.

Partition the full nuisance/alternative information:
U_eff=U_delta-I_delta,eta I_eta,eta^{-1} U_eta,
S=I_delta,delta-I_delta,eta I_eta,eta^{-1} I_eta,delta,
T=U_eff' S^{-1} U_eff.
At a genuine null MLE U_eta=0. Use all nuisance cross-blocks. Refuse singular S or I_eta,eta; no pseudoinverse. Expected information and observed information are distinct conventions and must match the chosen R reference.

Under any category permutation, including reference-category changes, subtract the new baseline logit. This is a nonsingular linear change of contrast coordinates in both nuisance and alternative blocks. Scores transform contragrediently, information by congruence, the Schur complement likewise; T is invariant. This requires transforming the whole alternative subspace, not retaining a single arbitrarily labelled category contrast. Item parameter boxes need not themselves be invariant under rebasing; a permutation proof for an unrestricted/fixed interior probability model does not silently change a bounded calibration's parameter domain.

Falsification: h in span(1,theta) duplicates already free NRM intercept/slope parameters. The efficient information is zero, not a recoverable omnibus test. Null 'the NRM fits' alone does not specify the alternative tangent space or a unique score statistic. h=theta^2-1 below is solely an algebraic test fixture, not an adopted original-cell estimand.

Independent R numDeriv checks marginal scores, full nuisance information and T on complete and partial synthetic frequency tables, including reference swaps. A deliberately perturbed positive fractional table is constructed analytically orthogonal to nuisance scores; no simulated sample and no model fit. This proves algebra/implementation, not original-fixture or coverage validity.

R mirt::lagrange is the genuine generic parameter-release score API, but it tests specified constrained parameters, not an unspecified nominal omnibus. Already free NRM a/d parameters give no new alternative. A non-linear category-logit departure needs an exactly matched existing/custom item model and null fit. No ordinal S-X2 or G2 substitution.

## Execution and outcome

One isolated push-triggered workflow; Python CPU120/wall150; no fit; R independent deterministic check; raw aggregate diagnostic uploaded before comparison. Missing/expired archived inputs, derivative or PD failures stop. All699 statuses remain unchanged pending original gates. No global nonexistence, equivalence, PASS, timing or recovery is claimed until actual evidence exists.
