# psych 2.6.9 `schmid()` (cran/psych f0e9e6f, R/schmid.R:177-200): Grok finding REJECTED as an implementation bug

**What the code computes.**
- `uniq2 = diag(model) − (diag(model) − B∘B) − (B·diag(g))∘(B·diag(g)) = B∘B · diag(1 − g²)`.
- Therefore `sm = B·diag(√(1 − g²))`, with entries clamped to 0 where g² > 1.
- The g loadings are `Bg`.
- So `F = [Bg, B·diag(√(1 − g²))]`. This is exactly the Schmid–Leiman (1957) transformation.

**Identity.** Let Ψ = diag(max(1 − g², 0)) and E = Φ − ggᵀ − Ψ. Then:
- FFᵀ = B(ggᵀ + Ψ)Bᵀ = BΦBᵀ − BEBᵀ.
- The reported h² = diag(BΦBᵀ), invariant to rotation.
- Hence h² − rowSums(F²) = diag(BEBᵀ) = Σ_{j≠l} b_ij b_il E_jl + Σ_j b_ij² E_jj.

**What follows from the identity.**
- **Exact case:** SL is exact iff the second-order model fits (E = 0). With k = 3 the model is just-identified; with k = 2 the `option` constraint applies. In both, E = 0.
- **Simple structure:** without cross-loadings and without Heywood cases, diag(E) = 0, so the row sums equal h² exactly. Only the off-diagonal reproduction BΦBᵀ is approximate.
- **Where a gap appears:** an h² ≠ Σ sl² gap such as the claimed .94 vs .73 can arise only from cross-loadings combined with second-order misfit, or from a Heywood case (g² > 1, clamped).

**Why this is not a bug.** The off-diagonal residual E cannot be carried by orthogonal group factors that each map to one primary factor. Ignoring it is the defining approximation of SL, not a coding error. `S.Phi` (the pseudo-inverse Φ) is the existing diagnostic for this non-orthogonality. No correction is warranted; changing `sm` would no longer be Schmid–Leiman.

**Executable evidence** (`sl_identity.R`, `RESULTS.txt`):
- Identity holds to ≤ 1.7e-16 in all cases: k = 3 exact; k = 4 misfit (max|E| = .15, max|FFᵀ − BΦBᵀ| = .096, row gap 0); k = 4 with a cross-loading (gap .001); k = 2; Heywood case (g = 1.003, gap .004).
- Reported h² = diag(BΦBᵀ) to 1e-15.

**Downstream impact.**
- `omega.tot` uses u2 = diag(R) − h²: unaffected.
- `omega_h` uses the g column, which carries second-order fit uncertainty as in any SL.
- Group omegas and `com` use F rows, so rows with cross-loadings under misfit inherit the SL approximation.
- `schmid()` itself returns no factor scores (only `fact$scores` from `fa`).

**Optional documentation note for the maintainer (not a bug):**
- the `sl` row sums equal h² only when E = 0 or the structure is simple;
- Heywood g > 1 is silently clamped.

**EMAIL: HOLD.** There is no defect to report.
