# Preregistered protocol: 3PL/4PL joint DIF likelihood ratios at active asymptote bounds

Base commit (immutable for this file): `59b4cd0b6021a439cd2cb4b9c409dc89b0308d16`.

This commit is the protocol. It contains only derivations. It authorizes no IRT Monte Carlo, no bootstrap size study, no refit, and no change to production code, evidence, statuses, or pull requests.

Scope: joint likelihood-ratio DIF for logistic 3PL and 4PL when a shared lower asymptote `g` and/or upper asymptote `u` lies on a genuine model boundary. `G=3` in the omnibus fit. Pairwise fits are the committed two-group subfits. Anchors, boxes, quadrature settings, and thresholds already in the base are not moved.

## 0. Objects inspected at the base, and not edited

`analyze_joint` (`core/python_mirt_dif.py`) fixes the reference group at `N(0,1)`, frees every other group mean and variance, and keeps anchors equal in all groups. Metadata identification string: `3PL/4PL c/u equal in all groups`. Those asymptotes are not members of `free_discrimination` or `free_intercepts`. Families are Omnibus, Uniform, and Nonuniform. A pairwise scope relabels the pair's first group as `N(0,1)`; the estimand is pair-specific.

`gate` returns `df` as the difference of stored parameter counts. Because `g` and `u` are present under both hypotheses, they do not enter `df`. For one studied item and `G` groups in the fitted scope, the tested dimension is `d=(G-1)k` with `k=2` (omnibus), `k=1` (uniform or nonuniform). Pairwise scopes have `G=2`, so `d=k`.

At this base, `analyze_joint` sets `p=np.nan` unconditionally and appends `Inference WITHHELD: model x family x design not certified`. `planned_holm` keeps the planned family size. No chi-bar `p` is computed.

`_active_bounds` flags an item coordinate within `1e-6` of the library box, and `native_latent_bounds` flags a non-reference covariance eigenvalue at most `REGULARIZATION_EPSILON+1e-6` with `REGULARIZATION_EPSILON=1e-6`. The box in `mirt.estimation.base._ITEM_PARAMETER_BOUNDS` is `a∈[0.1,5]`, `b∈[-6,6]`, `g∈[0,0.5]`, `u∈[0.5,1]`.

`JOINT_R_EQUIVALENCE` at this base labels `'3PL':'PASS'` and `'4PL':'PASS'`. The archived summaries at the same base say `numerically_recovered: false`, `boundary_contrasts: 24` of `24`, and `inference: WITHHELD (boundary-active contrasts)`. That label contradiction is recorded here and is not altered. Archived 3PL dominant failure: row 56, GH201 KKT `3.0483339494331572e-05`, estimate `g=4.37548732673888e-06` (outside the `1e-6` window), curvature `LinAlgError`. Archived 4PL is numerically unrecovered (max GH201 KKT `5.033785220027124e-03`). Those fits are not rerun.

The link used below is the logistic `Ψ(η)=1/(1+e^{-η})`, matching `mirt.models.dichotomous`.

## 1. Classification of active coordinates

Let `P=g+(u-g)Ψ(a(θ-b))` (3PL is `u=1`). `δ` denotes the tested DIF contrast (group differences of slopes and/or difficulties of one studied item). `δ=0` is an interior point of the contrast space. Asymptotes are shared nuisances, present under both `H0` and `H1`.

| Coordinate | Class | Consequence |
|---|---|---|
| `g=0` | Genuine model boundary (`g≥0` is the probability constraint) | Cone analysis applies if the residual information is nonsingular |
| `u=1` | Genuine model boundary | Same, for the local coordinate `1-u≥0` |
| `g=0.5`, `u=0.5`, `a∈{0.1,5}`, `\|b\|=6` | Computational box, not a model boundary | The statistical parameter remains interior to the box. A fit on the box is not by itself a chi-bar null |
| `g=u=0.5` | Flat likelihood | `P≡1/2`, `(a,b)` unidentified, information singular, chi-bar inapplicable |
| `g>0` small but not within `1e-6` (row 56) | Not an active bound under the committed rule | Stationarity failed. Do not reclassify it as active in order to explain the KKT value |
| Focal mean | Unbounded in default mirt 1.2.0 | Not a cone coordinate |
| Focal covariance at the `1e-6` ridge | Algorithmic floor | Not the model boundary `σ²>0` |
| Fixed `a=1` | Not near `0.1` or `5` | Not flagged; outside this protocol |

`g=0` is not an unidentified nuisance in a one-item block. At `g=0`, `u=1`, `a≠0`,

`I_{gg}=E[e^{-a(θ-b)}]>0`, `I_{bg}=E[-a(1-Ψ)]<0`,

and at `b=0`, `θ~N(0,1)`, `I_{ag}=E[θ(1-Ψ(aθ))]<0` because `θ(1-2Ψ(aθ))<0` for `θ>0` and the standard normal is even. The conditional directions

`d_g=√((1-Ψ)/Ψ)`, `d_u=√(Ψ/(1-Ψ))`, `d_b=-a√(Ψ(1-Ψ))`, `d_a=(θ-b)√(Ψ(1-Ψ))`

are linearly independent on any open `θ` interval: a linear relation, multiplied by `√(Ψ(1-Ψ))`, tends to the coefficients of `g` and of `u` at `∓∞`, forcing those coefficients to `0`, then the linear factor in `(a,b)` to `0`. Hence the one-item `3×3` information at `g=0` and the `4×4` information at `(g,u)=(0,1)` are nonsingular for any full-support latent law. This does not certify the archived multigroup Hessians. Condition numbers in the archived 3PL/4PL summaries reach `2.3×10^5` and `1.4×10^6`. Near-singularity of that order is a weak-identification regime in which the local-asymptotic normal limit is not granted by the eigenvalue proof above.

## 2. Tangent cones

Localize a genuine bound at `0` after a sign change so the feasible set is `γ≥0`, with `γ` the vector of active shared asymptotes (`m=1` or `m=2`). Interior nuisances (common item parameters, anchor parameters, free focal means and variances) are profiled. Write `I` for the residual Fisher information of `(δ,γ)` at the true null point, assumed nonsingular, and write the Schur complement of `γ` out of `δ` as `S≻0`.

**Equal-law orthogonality (proved).** If every group has the same true latent law, then each group's single-person information for a shared parameter is the same matrix `i`. For a contrast defined by `b_f=β+δ` (uniform) or `a_f=α+δ` (nonuniform), or both (omnibus), the score of `δ` in the focal group is `π_f` times the score of the common parameter. After projection onto the common item parameters, the efficient score of `δ` is orthogonal to every shared asymptote score. Thus the profiled cross-information is `0`, the cones below decouple, and the likelihood-ratio limit is `χ²_d`. Equality of latent laws is a proper subset of the committed null. The null is item-parameter equality with focal `(μ,σ²)` free, including values other than `(0,1)`.

**Unequal-law counterexample (proved; deterministic Gauss–Hermite, not a Monte Carlo of responses).** Logistic 3PL, two groups, one person-weight each, two anchors `(a,b,g)=(1,±1,0)` with anchor `g` fixed, studied item `(a,b,g)=(1,0,0)` with shared `g` free, common studied slope free, uniform contrast `δ` on the focal difficulty, focal latent parameters `(μ,log σ)` free. Reference `N(0,1)`. Quadrature `hermgauss` orders `48, 80, 120` agree to `1e-12` on the profiled block at focal `N(0,1.5²)`:

`S_{δδ}=0.059729450795`, `S_{gg}=0.024969759269`, `S_{δg}=-0.026887347893`,

`ρ=S_{δg}/√(S_{δδ}S_{gg})=-0.696220053160`, `κ=ρ/√(1-ρ²)=-0.969897590812`.

The same design with focal `N(0,1)` returns `|ρ|<5×10^{-15}`, confirming the equal-law theorem and the integrator. Minimum eigenvalues of the full information were positive (`≈0.0013` at `σ=1.5`).

Same design, other families, `n=96`, focal `N(0,1.5²)`, correlation of each contrast with `g`:

- nonuniform: `-0.225532`
- two-group omnibus `(δ_a,δ_b)`: `-0.225532` and `-0.696220`

Three-group uniform omnibus, focals `N(0,1.5²)` and `N(0.5,1)`, `n=64`, profiled correlations of `(δ_1,δ_2)` with `g`: `-0.583897` and `+0.099939`. The whitened cross-vector has `‖κ‖=0.767415`. So every committed family has a null point inside the maintained hypothesis at which the profiled cross-information is not zero.

At the symmetric two-group design, the profiled block for a 4PL upper asymptote `u=1` (g fixed at 0) printed identically to the `g` block. That coincidence is not used as an identity. The 4PL corner with both `g` and `u` free had residual correlations `corr(δ,g)=corr(δ,u)=-0.696220` and `corr(g,u)=0.89827`, minimum eigenvalue `≈4.1×10^{-4}`.

**Cone for one active asymptote.** Whiten `u=S^{1/2}δ∈R^d` and `v=√b η`, where `η=γ+(cᵀ/b)δ` and `c` is the cross-information. The constraint `γ≥0` becomes the half-space

`C_1={(u,v): v≥κᵀu}`, `κ=S^{-1/2}c/√b`, `‖κ‖=|ρ|/√(1-ρ²)`.

The null cone is the ray `C_0={u=0, v≥0}⊂C_1`. Both cones are closed, convex, and Chernoff regular. Under local asymptotic normality with this nonsingular `I`,

`Λ=‖Z-Π_{C_0}Z‖²-‖Z-Π_{C_1}Z‖²=‖u‖²+min(v,0)²-1_{v<κᵀu}(κᵀu-v)²/(1+‖κ‖²)`,

where `(u,v)` is standard normal in `R^{d+1}` (Self and Liang 1987; Geyer 1994; Andrews 1999). This is a generalized chi-bar-square. Its face weights are orthant probabilities of a Gaussian whose covariance depends on `κ`. They are not functions of `(d,m)` alone.

**Special cases.**

- `κ=0`: the penalty cancels and `Λ=‖u‖²~χ²_d`.
- Finite `κ≠0`: `{Λ=0}` is contained in a finite union of hyperplanes and rays, so `P(Λ=0)=0`.
- `d=1`, `|κ|→∞`: `Λ→V²1_{U>0,V<0}` plus `(U²+V²1_{V<0})1_{U≤0}`.

**Mean identity (proved).** Distance to a half-space through the origin has expectation `1/2`. Distance to the ray `C_0` has expectation `d+1/2`. Hence `E[Λ]=d` for every finite `κ`. The mean cannot separate this law from `χ²_d`.

**Second-moment identity at infinity (proved, `d=1`).** Independence and `E[Z^4 1_{Z<0}]=3/2`, `E[Z² 1_{Z<0}]=1/2` give

`E[Λ²]→1/2·3/2 + 3/2 + 1/2·3/2 + 2·(1/2)·(1/2)=7/2`.

`χ²_1` has second moment `3≠7/2`. Therefore no `κ`-free law, and in particular not `χ²_1`, can be the limit for every null.

**Finite-`κ` second moment (Gauss–Legendre on the conical pieces, box `[-8,8]²`, tail of `(U²+V²)²` beyond radius `8` at most `5.6×10^{-11}`).** Orders `48, 80, 120` agree to `<10^{-12}`: at `κ=0`, `E=1`, `E[Λ²]=3`; at `|κ|=0.969897590812`, `E=1`, `E[Λ²]=3.0205207537`; at `|κ|=1`, `E[Λ²]=3.0225351707`. The design value differs from `3` by `0.02052`, which is outside the tail and the node discrepancy. A `2×10^7` normal Monte Carlo at that `κ` gave a `95%` tail `0.050152` (binomial SE `4.9×10^{-5}`) against the `χ²_1` critical value `3.841458820694124`. The level error of a nominal `5%` test is about `1.5×10^{-4}` at this particular `κ`. It is not zero, and it is far smaller than `0.02`. At `|κ|→∞` the exact `5%` rejection probability is

`Φ(-√c)+(1/4)exp(-c/2)=0.061625`

at `c=χ²_{1;0.95}`. Large `|κ|` is not hypothetical: `‖κ‖=|ρ|/√(1-ρ²)` diverges as the residual correlation tends to `1`, which is the weak-identification regime already suggested by archived condition numbers. The second-moment gap for the three-group omnibus vector `‖κ‖=0.767` was estimated as `0.0079` with Monte Carlo SE `0.0033` (`3×10^7` draws). That gap is not certified. The pairwise uniform cell is the certified marginal separation.

**Geometric point, independent of the IRT integral.** For `I=[[2,1],[1,2]]` and unconstrained `(δ̃,γ̃)=(0,-1)`, both cones force `γ=0` and `Λ=1/2`, while any statistic that is a function of `δ̃` alone is `0`. A Wald statistic in the contrast does not reproduce the likelihood ratio when the nuisance is on the boundary and correlated with the contrast.

**Two active asymptotes.** `C_1` is a rotated orthant in the two nuisance directions, times a free `δ`. Ambient dimension is at least `3`. Face weights depend on the full residual correlation. There is no elementary weight table that is free of that correlation. The usual mixture `1/4 χ²_0+1/2 χ²_1+1/4 χ²_2` is the orthogonal-orthant mixture for a different hypothesis (the tested parameter itself on a quadrant). It is not the null of `δ=0`.

## 3. What each proposed reference does

Proved statements are marked as such. Anything not marked is not claimed.

1. **`χ²_d`.** Proved at `κ=0` (equal latent laws; or any null whose profiled cross-information vanishes). Proved false as a universal null by `E[Λ²]→7/2` and by the explicit cell `E[Λ²]=3.0205207537≠3`. A `p`-value is a distribution function, not a `5%` point. Matching `E[Λ]=d` does not validate `scipy.stats.chi2.sf`. At the explicit cell the `5%` level shift is only about `1.5×10^{-4}`; at infinite correlation it is about `+0.0116`. No proof was obtained that `χ²_d` is stochastically conservative for every `κ`.

2. **`χ²_{d-1}`.** Proved false: its mean is `d-1`, while `E[Λ]=d`.

3. **Naive `1/2 χ²_0+1/2 χ²_1`, and any mixture with a `κ`-free atom at `0`.** Proved false for every finite `κ`: `P(Λ=0)=0`, and the displayed mixture has mean `1/2≠1` when `d=1`. The same mean mismatch kills `1/2 χ²_{d-1}+1/2 χ²_d` (mean `d-1/2`).

4. **Analytical chi-bar weights.** The representation exists when LAN and Chernoff regularity hold. The weights are not identified as constants of the model. They depend on `κ`, and `κ` depends on the unknown null `(a,b,μ,σ²)` and on the anchors. The base exposes no validated multigroup Hessian. Plugging in an estimated active set or an estimated `κ` is not a preregistered pivotal limit.

5. **Score test.** Same cones, plus a requirement for the efficient information. Logit-scale gradients are not the physical scores whose KKT conditions define the box. Not available from the committed public API.

6. **`g=ε²` or `1-u=ε²`.** At `ε=0`, `∂P/∂ε=0`. The model is not differentiable in quadratic mean in `ε`; the rate is not `√n`. This reparameterization does not restore Wilks.

7. **Conditioning on the estimated active set, or fixing `g=0` and calling the fit a 2PL.** The committed estimand keeps `g` free and equal. The event `{ĝ≤10^{-6}}` is a function of the same Gaussian limit that determines `Λ`. The conditional law of `Λ` given that event is not the unconditional cone law whenever `κ≠0`. It answers a different question.

8. **Least-favorable `χ²`.** Interior `g∈(0,0.5)` makes the bound asymptotically inactive, so the limit is `χ²_d` if the remaining information is nonsingular. The boundary null is the `κ`-law. These differ when `κ≠0`. There is therefore no single critical value that is exact at every null point. That the boundary is least favorable was not proved.

9. **Constrained parametric bootstrap of the likelihood ratio.** Draw responses from the fitted null, re-optimize with the original box (`g` free in `[0,0.5]`, `u` free in `[0.5,1]`, no coordinate frozen), and compare the original likelihood ratio to that bootstrap law. This is the only procedure among those examined that targets the cone law without requiring a closed form for `κ`. It is not valid by default. It fails if: the truth is interior but the fit lies on the box; a local optimum is treated as the global MLE (multimodality of the 3PL); the bootstrap measure is a quadrature model different from the continuous integral or from the other engine's grid; residual information tends to zero; or the estimated active set is frozen. None of these failures is removed by the numerical agreement of two optimizers.

Clipping, pseudo-counts, moving a bound, and replacing `df` by `df-1` change the estimand or the critical value without deriving a limit. They are refused.

## 4. Recommendation

**WITHHOLD.** No `p`-value and no Holm adjustment is released for a 3PL or 4PL joint contrast when a fitted asymptote is on `g=0` or `u=1`, nor when a computational box coordinate is active, nor when stationarity or curvature fails.

No reference distribution that is free of the unknown residual correlation survives the falsifications in §3. The committed implementation already stores `p` as missing; this protocol does not change that store. `JOINT_R_EQUIVALENCE` labels are not evidence that a `χ²` reference has been derived, and they are not edited here.

A likelihood ratio may still be reported as a descriptive statistic. It is not a `p`-value.

## 5. Smallest decisive simulation (not run, not authorized by this commit)

The Gaussian identities in §2 are derivations of the limit experiment. They are not this simulation. A further response-level simulation is required only for a future claim that a finite-sample `p`-value is valid.

Design, fixed in advance, matching the certified cell: `G=2` pairwise uniform scope; `N` per group `4000`; items and true parameters of the `σ=1.5` cell in §2; `g=0`; no DIF; production box; `max_iter=20000`, `tol=1e-9`, `n_quadpts=61`. One likelihood-ratio per replicate, `4000` replicates. Control cell: the same design with `g=0.2`, where the limit theory says `χ²_1`. Third cell: `g=0` but responses generated from a `201`-point Gauss–Hermite grid and fitted at `61` points.

Gates, each preregistered:

- More than `1%` nonconvergence or nonfinite likelihood ratios in a cell: that cell is inconclusive. Do not impute.
- `χ²` is refused in the boundary cell if a normal-interval for `E[Λ²]` of half-width equal to twice the Monte Carlo standard error excludes `3`, or if the same interval excludes the cone value `3.0205207537`. Refusal of `3` without agreement with the cone value is a refusal of both references.
- The interior cell refuses `χ²` if its interval excludes `3`.
- The quadrature-shift cell refuses any bootstrap or `χ²` claim calibrated on the fitting grid if its interval excludes both `3` and `3.0205207537`.
- A gate of the form `|α̂-0.05|≤0.02` with `1000` replicates is not an acceptance gate. At the certified `κ` the asymptotic level error is about `1.5×10^{-4}`, and `1000` binomial draws have standard error about `0.007`. That gate would accept a false `χ²` reference.

`t_fit` on this three-item design has not been measured. CPU is `4000×2×3×t_fit` for the three cells and the constrained and unconstrained fits, if both are stored. This protocol does not assume a number for `t_fit`. No bootstrap loop (`B≥199`) is included; adding one multiplies CPU by about `B` and inherits the failure modes in §3.9.

Acceptance of a `p`-value requires every applicable gate to pass and requires a separate commit that points at this protocol. This commit does not accept one.

## 6. Separation of status

Proved: classification of `g=0` and `u=1` as model boundaries; nonsingularity of the one-item corner information; orthogonality under equal latent laws; explicit unequal-law correlations above; cone representation; `E[Λ]=d`; atom `0`; falsification of `χ²_{d-1}` and of every `κ`-free `0`-atom mixture by the mean; `E[Λ²]→7/2`; the pairwise uniform second moment `3.0205207537`; failure of `g=ε²`; active-set conditioning changes the law when `κ≠0`.

Not proved: joint nonsingularity of every archived multigroup information; that `g=0` is least favorable; a useful stochastic bound of the `κ`-law by `χ²_d`; the three-group omnibus second-moment gap; bootstrap consistency for this item-response likelihood; any finite-sample size.
