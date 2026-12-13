# Historical recovery A/B and broad S — archived evidence report

**Correction (13 December 2026):** lbfgsb3c A+S was NOT validated. The archived package experiment tested A alone in Fortran. Its C++ engine and shared-driver status correction remain unvalidated here. The new isolated `../recovery_final/` candidate combines restricted A with narrow R v4, not the broad S below; compiled results are pending. B remains rejected and is not executed by that workflow.

Scope: Moré–Thuente `dcstep` case 1 (fp > fx), the interpolation branch that produced the exact zero step.

## Proven (exact arithmetic)
With γ² − θ² = −dx·dp, γ + θ = dx·dp/(θ − γ), so p = −dx·((θ − γ) − dp)/(θ − γ) whenever θ ≠ γ.
When θγ < 0, the denominator θ − γ is a sum of magnitudes, so the γ + θ cancellation is removed.
For forward orientation stp > stx (γ > 0), dx < 0, fp > fx, θ < dx+dp. The extra claim dx+dp < 0 is justified only when dp < 0. For dp >= 0 the following argument additionally assumes θ < 0 (opposite-sign activation):
- dp ≥ 0: the factor (γ − θ + dp)/(γ − θ) ≥ 1.
- dp < 0: γ < |θ| and |θ| > |dx| + |dp|, so the factor is 1 − |dp|/(γ + |θ|) ∈ (1/2, 1). The infimum 1/2 is approached as dx → 0, θ → dp.

Hence p > 0 and the exact cubic step is strictly positive. This is consistent with, and tighter than, the reported 2√3 − 3 ≈ 0.4641 bound. A grid check also gave infimum 0.5000000038.
**Not proven:** reverse orientation (stp < stx) or cases 2–4. The archived A gate did not exclude the reverse orientation, so this proof did not cover its entire activation domain. Its product sign test and unscaled arithmetic also need range guards. The final candidate explicitly restricts activation to the proved forward domain and safe normalized binary64 intermediates; exclusions retain upstream arithmetic.

## Executed (compiled engines; R 4.3.3 toolchain; R trunk lbfgsb.c; lbfgsb3c 2026-3.5 Fortran)
Harness validation: variant O reproduces stock optim bitwise on 295/296 archived battery runs. The remaining run errors in both, with different error text.

| Variant (R engine) | Nash n=1 & coupled n=2,5,10 (factr 1e7 and 0) | Battery: changed vs O / 296 |
|---|---|---|
| O | x=0.5, conv 0 (spurious), projg 0.5 | — |
| A | x=0.6 exactly, PGTOL convergence, 5 fn | 1 (helical; same f=0) |
| B | x=0.6, 4 fn | 83 (22 slightly higher f, 5 lower): **REJECTED** (activates on ordinary rounding-limited trials) |
| S | x=0.5, code 51 ROUNDING ERRORS | 33 (status only; values identical) |
| ABS | x=0.6, 4 fn | 87 (inherits B) — rejected |
| **A+S** | **x=0.6, PGTOL, 5 fn** | identical to S except the same 1 helical case |

Precedence: pgtol=1 → PGTOL at x0 for every variant. A+S, maxit=0 → code 1; maxit=1 → recovers within the single iteration.
S alone turns maxit=0/1 into 51 because the first line search fails before any NEW_X. This is for Codex to rule on.

lbfgsb3c Fortran engine, Nash n=1 and coupled n=2,5,10:
- Original, default reltol: x=0.5, "Parameters differences below …", conv 0.
- Original, factr=reltol=0: x=0.5, REL_REDUCTION, conv 0.
- A only: x=0.6 exactly, PGTOL, 5 fn in all 8 cases.
- A vs original on the 13 archived problems: bitwise identical, 13/13.

## Limitations
- A guarantees a strictly positive interpolated step; it does not guarantee a step that moves x. Recovery here came from Moré–Thuente's own bisection safeguard (Python port: 1.67e-101 → 0.5 → 0.2).
- No claim of Wolfe convergence from sufficient decrease alone.
- B is not recommended: its null-trial trigger also fires in ordinary rounding-limited line searches.
- S is still needed. A cannot prevent stagnation where no representable decreasing step exists.
- Single platform (x86-64, gcc/gfortran). No upstream R-devel build was run here (earlier R-devel evidence covers S only).

## Prior art
The rationalized identity is textbook cancellation avoidance (cf. Higham, ASNA). Fletcher's sectioning safeguard (1987) underlies B. No novelty is claimed for either. What is offered is the exact mechanism in `dcstep` case 1, the scoped positivity proof with infimum 1/2, the gating rule, and archived compiled evidence for A+older broad S in the R harness, and for A alone in lbfgsb3c Fortran. It does not validate lbfgsb3c A+S, narrow v4+A, or the C++ port. The historical one-run battery difference remains evidence, not a promise of universal unchanged trajectories.
