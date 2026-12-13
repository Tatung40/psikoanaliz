# factor_analyzer — CFA optimizer closure audit

Base: `EducationalTestingService/factor_analyzer` main `de933d2`. Isolated evidence branch; no upstream submission, no production change.
Environment: Python 3.13, numpy 2.5.3, scipy 1.18.1, pandas 2.x (pandas 3 crashes in spec parsing), R 4, lavaan 0.6-17, psych 2.4.1, GPArotation.

* `corrections.diff`: apply with `patch -p0` inside a copy of the package directory (`factor_analyzer/`).
* `harness/`: oracle (`oracle.py`: analytic score, expected information, 40-digit Hessian) and first-round reproducers (original package).
* `closure/`: closure harness, lavaan/GPArotation references (`*.R`, `lav_*.csv`), evidence logs `evidence_*.txt`.
  Scripts assume `/home/claude/audit` (harness + `patched/`) and `/home/claude/src/factor_analyzer`; adjust paths.

Tags: **E** exact identity · **L** holds under stated local assumptions · **N** numerical evidence.

## 0. Correction of the earlier likelihood statement
`_objective` clips f = −ℓ = (N/2)[p log 2π + log|Σ| + tr(SΣ⁻¹)] at 0; `log_likelihood_ = −f`.
Saturated optimum: f_sat = (N/2)[p(1+log 2π) + log|S|] < 0 ⇔ |S|^{1/p} < 1/(2πe) (E).
Restricted optimum: f̂ = f_sat + (N/2)·F_ML(Σ̂, S), F_ML ≥ 0, so the determinant condition is necessary, not sufficient (E).
Scale-family fixture: the restricted optimum is clipped iff c < c* = exp(ℓ̂(1)/(Np)) = 0.26956 (E). At c = 0.5 (f̂ = +1482.76) the failure comes from the second mechanism: indefinite Σ with det > 0, where f is unbounded below (N: eigenvalues −0.033, −0.014).

## 1. Corrected estimator (`_fit_fisher_scoring`)
Parameters θ = (free λ, ψ, ρ); factor variances ≡ 1 (the original's estimand, since it applied cov2cor). Runs on R = D⁻¹SD⁻¹.
* Direction (E): with K = Σ⁻¹⊗Σ⁻¹ ≻ 0, g = Δ′K vec(Σ−S), H = Δ′KΔ = E[∇²F] = 2·I. Hence g ∈ range(Δ′) = range(H), and d = −H⁺g gives g′d = −g′H⁺g < 0 whenever g ≠ 0, including rank-deficient H and every free sub-block.
* Step-halving (E in exact arithmetic): Ω = {θ: Σ(θ) ≻ 0} is open and F ∈ C^∞(Ω) ⇒ Armijo holds for all small α ⇒ halving terminates. With bounds: projected step with the ε-active set (Bertsekas 1982), Armijo along the projection arc.
* Convergence (L): every limit point is stationary if the level set is compact in Ω and H_FF is uniformly PD. The rate is quadratic at exact fit (H_obs = H_exp when S = Σ̂) and linear otherwise, with factor O(‖S−Σ̂‖). N: the Heywood valley needs 224 iterations, so the `max_iter` default was raised from 200 to 1000.
* Diagnostics: KKT residual = g_F′H_FF⁺g_F + Σ_A g_i(θ_i − P(θ_i − g_i/H_ii)), which is affine-invariant; tol 1e-12 ⇒ parameter accuracy ≈ 1e-6 (N). On failure: `converged_=False` plus a warning (max_iter or line search). New attributes: `converged_`, `n_iter_`, `kkt_residual_`.
* PD (E): every accepted iterate has a Cholesky-certified Σ ≻ 0. Φ and Ψ are **not** constrained (lavaan default estimand); a non-PD Φ or ψ < 0 raises a warning. N: the Φ fixture matches lavaan to 5.6e-9 and both warn; the Heywood fixture matches the closed form λ = (√90, .3/√90, .3/√90), ψ_a = −89 to 5e-13.
* Bounds / fixed parameters (`x0` layout kept; the length assertion is kept):
  * λ and ψ bounds are rescaled exactly (λ/d, ψ/d²). N: equivariance 8.9e-16.
  * Factor-variance bounds are ignored with a warning. In the original they could not change Σ either (E).
  * Factor-covariance bounds are mapped to ρ. This is a semantic decision: in the original, ρ = c/√(v_j v_k) with v free, so c-bounds constrained only sign(ρ) (E).
  * lo = hi ⇒ fixed: SE = 0 and excluded from the information (N: lavaan `0.8*a`, 6e-10).
  * Active inequality bound ⇒ treated as fixed for SEs (lavaan convention; boundary asymptotics are non-standard; warning). N: 5.5e-9 vs lavaan `va>0.005`. Independent constrained oracle 9.8e-9, ∂F/∂ψ_a = +0.0196 > 0 (KKT).
  * API limits are unchanged: loadings are only free or fixed at 0 (or fixed through bounds), error variances are always free, all ρ are free.

## 2. Identification-aware standard errors
* Rank decisions use the standardized information I_s = A I A, A = diag(d for λ, d² for ψ, 1 for ρ, d for means). They are therefore scale-invariant (E).
* Order condition: free covariance parameters > p(p+1)/2 ⇒ all SEs NaN plus a warning (E). N: two-indicator CFA, original SEs 4.3e6, patched NaN, lavaan refuses.
* Rank deficiency (tol n·eps·λmax) ⇒ NaN for non-estimable coordinates, i.e. those with a component in the null space. Estimable SEs from the Moore–Penrose inverse equal those from any g-inverse (E: c′I⁻c is invariant for c ∈ range I); N: equal to the reduced-inverse oracle to 0.0.
* `abs()` removed: diag(I⁺) ≥ 0 (E).
* **Limitation:** at an exactly singular *empirical* point (ridge fixture, λ̂_a = 0), λmin/λmax = 2.6e-15 is 1.3× the tolerance. It is reported as ill-conditioned (cond 3.8e14) with finite, huge SEs, while lavaan refuses. The threshold was not tuned to the fixture.

## 3. Free-parameter count and fit statistics
k = q_λ + p + m(m−1)/2 + p (saturated means). An independent count, rank ∂(μ, vech Σ)/∂(μ, θ) from the oracle's analytic derivatives, equals k and lavaan `npar` (meanstructure=TRUE) on test11/12/13/14/phi/hey: 25/17/30/123/19/9 (N). For covariance input, lavaan without a mean structure differs by the constant 2p, so model comparisons are unaffected (E). logL, AIC and BIC match lavaan to ≤ 1.3e-7 on test11–14 (N).

## 4. Scale invariance
F_ML(DSD; Dλ, D²ψ, ρ) = F_ML(S; λ, ψ, ρ) and ℓ shifts by −N log|D| (E). The algorithm reads only D⁻¹SD⁻¹ and the scaled bounds, so the iterate sequence is identical (E up to rounding). N: 10 iterations at every c ∈ {0.01, 0.1, 0.27, 0.5, 1, 10} and for D-scaled data; ΔlogL vs oracle 9e-11.

## 5. Sufficiency (EFA)
Λ_rot = Λ₀(T′)⁻¹PS and Φ = SP′T′TPS ⇒ diag(ΛΦΛ′) = diag(Λ₀Λ₀′) (E), so ψ and the ML χ² are rotation-invariant **only if both** the communality fix (D5) and the Φ reordering (D4) are applied.
N (`evidence_sufficiency.txt`):

| Version | Oblique χ² | Unrotated χ² | Invariance |
|---|---|---|---|
| Original | 22.85 | 4.31 | — |
| D5 only | 8.23 | 4.31 | not removed |
| D4 + D5 | 4.3131 | 4.3131 | ≤ 8e-16, 6 rotations |

## 6. Codex findings: independent verification (`evidence_codex_findings.txt`; own fixtures, same mechanisms)

| Finding | Original | Patched | Reference |
|---|---|---|---|
| Fixed loading via bounds | SE(λ_a) = .0598 ≠ 0 | 0; others 6e-10 | lavaan |
| Refit on 500 of 1000 rows | n_obs 1000, SE .032659 (√2 too small) | 500, .046187 | lavaan .046187 |
| Two-indicator CFA | SEs 4.3e6 | NaN (order condition) | lavaan refuses |
| Oblimin γ = .5 | Φ ≈ I (bug: `diag(full(1,p))` broadcasts p·1) | GPArotation 5e-15 | GPArotation |

## 7. Repository test suite on the patched copy
98/101 pass (`evidence_repo_tests.txt`). The three failures are reference artifacts:
* test11: one factor score near zero (|Δ| = 1.9e-5, relative tolerance 0.1). The stored values come from the old optimizer, which is 2e-4 from the MLE (patched vs lavaan 6e-7).
* equamax: the stored output equals quartimax (5e-7); current psych::equamax differs by 0.254.
* oblimin γ: the stored output equals the buggy output (5.5e-7, Φ off-diagonal 0.0000).

## Limitations
* Codex's fixtures were not available in this workspace; validation is against lavaan, GPArotation and the repo and own exact-moment fixtures.
* The Heywood SE differs from lavaan by 0.77 in absolute terms (relative 1e-4 to 3e-3). Explanation: lavaan's estimate is 2.8e-4 off the closed form, amplified by cond 2.7e12.
* Upstream issues #46/#90/#146/#150/#151 could not be read from this session (no API access to the upstream repository); no overlap check beyond Codex's note.
* No Monte Carlo was used.
