# theta (jfonsecarivera/theta) — IRT audit

Target: release `v0.1.1` = `main` `23f7d18` (they differ only in README).
Supported (verified in code): 1PL (one shared slope), 2PL, 3PL, 4PL; MMLE-EM on 61-point Gauss–Hermite with a fixed N(μ,σ) latent prior; default Beta priors on c and slip; item SEs from the AD Hessian of the marginal log-likelihood; person scoring EAP / MAP / ML.
**Not implemented:** WLE, item/test information functions, expected (Fisher) information.
Reference: R 4.3.3; mirt 1.48 built from source (Deriv pinned to 4.1.3 for R 4.3; a `SimDesign` stub exporting `manageWarnings`, used only by `mirt::fixedCalib`, which was never called). Python 3.13, JAX 0.12.1.
Fixtures are deterministic expected-frequency data: each pattern appears round(N·P(pattern)) times. No Monte Carlo.

Tags: **E** exact proof · **N** numerical evidence · **H** unresolved hypothesis.

## Verified correct (no defect)
* **N:** marginal logL, JAX gradient and Hessian vs 50-digit Fisher/Louis identities: 1.8e-12, 6.8e-13, 4.8e-16 (relative). `evidence/ev_exact_2pl_1pl.txt`
* **N:** 2PL vs mirt (TOL 1e-10): within 0.004 SE at the default tol and 1e-8 at tol 1e-10; SEs agree to 3.6e-4 (observed/Oakes).
* **E+N:** 1PL (shared a) ≡ mirt Rasch reparameterized (a = sd θ): a 1.099674 vs 1.099668.
* **N:** EAP (61-point GH) vs exact integral: ≤ 2.4e-9. 2PL ML/MAP and 3PL MAP vs 40-digit oracle (64 patterns): ≤ 5e-9.
* **N:** 3PL MAP estimate maximizes the declared objective (theta −10953.027 > mirt −10953.115); the mirt difference is a reference mismatch. The Jacobian hypothesis is falsified.
* **E+N:** ML SE uses observed information, as mirt does (0.9095 vs 0.909); for the 2PL, observed = expected exactly.
* **N:** sigmoid via tanh: relative error ≤ 1.5e-7 where P ≥ 1e-9, which is not meaningful.
* 3PL/4PL asymptote weak identification is **inherent** and not classified as a defect.

## Confirmed defects (corrections in `theta_corrections.diff`, tests in `tests/`)

**T1 — ML scoring is not equivariant under the ability metric — SEND**
*E:* the likelihood is invariant under θ′ = sθ + t, a′ = a/s, b′ = sb + t, hence θ̂′_ML = sθ̂_ML + t. The code clips ML to the absolute box [−6, 6].
*N:* model fitted with `prior_mean=50, prior_sd=10`: every ML score is 6.0 (expected 52.58 / 72.52 / 40.94), SE ratios 27–45 instead of 10.
*Fix:* box = μ ± 6σ.

**T2 — `IRTModel.score` ignores the calibrated metric — SEND**
*N:* on a T-metric model, EAP/MAP return ≈ 0.34 instead of ≈ 51.3; the method applies N(0,1).
*Fix:* default μ, σ from the model's own quadrature. This is exact, since GH integrates moments up to degree 2Q−1.

**T3 — 3PL/4PL ML returns non-maxima and non-existent MLEs as finite values — SEND**
*E (theorem):* two 3PL items with common a, c and b₁ < b₂, pattern (0, 1). With u = e^{aθ}, α = e^{ab₁}, β = e^{ab₂}: d log L/dθ < 0 ⇔ u² + 2cβu + cβ² − (1−c)αβ > 0. This holds for all u > 0 when e^{a(b₂−b₁)} ≥ (1−c)/c. Then log L is strictly decreasing and the MLE does not exist. The original returns −6 with SE 43.5.
*N (64 patterns, 40-digit oracle):* 11 wrong finite values:
* the true MLE (−6.65) truncated to −6;
* sup at −∞ reported as −6;
* pattern 001110 returned −0.213 = the EAP start. There dlogL/dθ = +0.045 with positive curvature, a local maximum exists at 0.188, and the sup is at −∞. Mechanism: curvature is clamped to 1e-3 with backtracking only over {1, .5, .25, .1, 0}, so t = 0 is chosen for all 12 fixed iterations.

*Fix:*
* geometric backtracking (descent guaranteed when g ≠ 0);
* 50 steps;
* convergence test (h > 0, g²/h < 1e-12, interior point);
* exact existence test vs the closed-form limits Σ x log c + (1−x) log(1−c) (θ → −∞), and the same with d (θ → +∞);
* NaN plus a warning otherwise.

Patched: 0 wrong finite values; the correct ones within 4.5e-8.
*Decision for maintainers:* 4 patterns whose MLE exists below −6σ now return NaN instead of a truncated value (the box is kept).

**T4 — Item SE reported as exactly 0 — SEND**
*E:* the SE is computed from the likelihood Hessian at the **MAP** point. ∇ℓ ≠ 0 there, so −∇²ℓ need not be PD; `clip(diag(inv H), 0)` then turns negative variances into SE = 0.
*N:* 3PL fixture: min eigenvalue −0.014, SE(a) = SE(c) = 0.000 for items 1 and 3, at both tol 1e-4 and 1e-9. This falsifies the docstring claim that weak asymptotes "show large SEs".
*Fix:* NaN plus a warning (no clipping); opt-in `information="posterior"` (Hessian of the objective the MAP maximizes), which gives finite SEs (SE(c) 0.12–0.13).

## HOLD (not sent)
* **H:** mirt 3PL SE(g) with `expbeta` (≈ 0.013) is 10× smaller than the posterior-Laplace SE (≈ 0.12). The mirt estimand is unresolved.
* **H:** P clipping at 1e-9 in the likelihood flattens extreme tails; no material effect was seen on any fixture.
* AIC/BIC use the likelihood at the MAP for 3PL/4PL (documented MAP behaviour; not a defect claim).
* `__version__` is "0.1.0" in the 0.1.1 release (not scientific).

## Validation
* `tests/test_audit_regressions.py` (new oracle file `oracle_3pl_scores.json`; no existing fixture altered): original 1/7 pass, patched 7/7.
* Repository suite: 28/28 on both trees.
* Scripts assume `/home/claude/irt` (harness) and `/home/claude/src2/theta`; adjust paths.
