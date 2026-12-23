# Upstream and mathematical-review verification

Verified on 23 December 2026. No report or email has been sent.

## 1. catR weighted-likelihood multiple roots

**Status:** Ready to send.

- Environment: R 4.3.3, catR 3.17.
- Independent sign-changing roots:
  `-0.872758934736400`, `0.377195150045959`,
  `0.684835015953275`.
- `thetaEst(method="WL")` reaches the corresponding roots to within
  `6.66e-6` when the search interval is changed.
- Classification: numerical roots are accurate; the report concerns silent
  nonuniqueness and the undocumented selection outcome.
- Evidence:
  https://github.com/Tatung40/psikoanaliz/actions/runs/51352565464

## 2. TAM fixed-beta initialization

**Status:** Ready to send.

The same deterministic reproducer passed for TAM 4.3-25 and current 4.4-2
under R 4.6.1.

| Quantity | TAM 4.3-25 | TAM 4.4-2 |
|---|---:|---:|
| Returned beta without `beta.inits` | 0.7 | 0.7 |
| Returned beta with `beta.inits` | 0.7 | 0.7 |
| Deviance without `beta.inits` | 23.3034981211829 | 23.3034981211829 |
| Deviance with `beta.inits` | 24.3360415195875 | 24.3360415195875 |
| Absolute deviance gap | 1.03254339840454 | 1.03254339840454 |

All item parameters and the variance were fixed; `maxiter=1`. The report is
limited to initialization / returned-state consistency and makes no general
optimizer claim.

- Workflow:
  https://github.com/Tatung40/psikoanaliz/actions/runs/51374402210
- Artifact digests:
  - CRAN 4.3-25:
    `sha256:3bec4c0a0bfe6904097d0ef3e8b5004b5872b8ba59173e7146e8726a39bda46c`
  - r-universe 4.4-2:
    `sha256:02ff58607b55a5513562c07fff8e2dabefc524c4b3456853e551b01dc17d1ece`

## 3. Conditional cone calibration theorem

**Status:** Ready for independent mathematical review, not production use.

The corrected protocol and algebra establish the claim only in the Gaussian
experiment with fixed, known finite geometry `(R, K)`. The requested review
is specifically for the conjugacy/strong-convexity and atomlessness steps.

The material does **not** justify same-response plug-in geometry, finite-sample
3PL/4PL inference, or Holm publication.
