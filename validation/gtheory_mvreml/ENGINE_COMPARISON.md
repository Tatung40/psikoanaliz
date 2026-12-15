# #297 engine vs #298 canonical engine (`core/multivariate_reml.py`, unchanged by #298)

Compared only on the existing registered fixtures; no new fixtures. The "canonical" engine is the one #298 routes the UI to.

| Fixture | Canonical (#298 route) | #297 `gtheory_multivariate_reml` |
|---|---|---|
| F1 (2400 scores, interior) | **Refuses**: size limit of 256 scores | Interior REML. Gradient 1.8e-6, Hessian positive definite (condition 145), all original R gates PASS, exact-R objective identity 2e-12 |
| F2 (4388 scores, MCAR, interior) | **Refuses**: size limit | Interior REML. Gradient 3.6e-7, condition 183, exact-R identity 2e-12. Original glmmTMB Σ gate FAIL preserved; resolved under Protocol C |
| D4 subset (249 scores, boundary) | EXPERIMENTAL estimate at the boundary: free score 1.6e-13, KKT dual ≥ −4.5e-14, complementarity 6.8e-14. Independent constrained-KKT certificate PASS (E1) | Correct refusal (NOT CERTIFIED); matrices 1.7e-8 from the canonical estimate; REML value equal to 1e-7 |
| PRMSE/VAR | Not provided | Haberman/Feinberg–Wainer; verified against an explicit R covariance construction to 1.9e-15 |
| CPU (process seconds) | 1.36 (subset) | 1.08 (subset), 2.8 (F1), 1.6 (F2) |

## Recommendation
The #298 screen should remain the only user-facing implementation. Neither engine covers the other's validated scope:
- **Interior solutions, any size:** the #297 engine is the stronger validated route. It has independent R references, an exact-objective identity, analytical gradient and Hessian certificates, and PRMSE/VAR.
- **Boundary solutions, ≤ 256 scores:** only the canonical engine produces an estimate, KKT-certified on D4. It has no R reference at the registered fixture sizes and no PRMSE/VAR.

Proposed routing inside #298's single screen:
1. Call the #297 engine first.
2. If it returns NOT CERTIFIED and the data have ≤ 256 scores, fall back to the canonical boundary solver, labelled as such.
3. Otherwise refuse.

That routing would be a change to #298 and needs its own registered validation; this PR does not make it.
