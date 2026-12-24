# Prospective span-orthogonal holdout score

Base 2765fd096fe8b9b932fcdb0bc496039f71a86a4e. Research only.
This is a separate test, never a fallback for LR or conditional calibration.
No method choice after seeing results. No production, UI, historical,
selection, scientific gate or inference changes.

## Primary design

Inherit SPLIT_SCORE_PROTOCOL.md for the response-independent assignment,
population and completeness requirements, fixed hypothesis maps and
anchors, pilot-only deterministic H0 candidate, refusal rules, pilot
gap <= log(a), exact physical average normal residual <= a^(-3/4),
positive and conditioned information, M1 numerical controls, source and
parity obligations and planned Holm. Keep every applicable pre-existing
gate. Missing required diagnostics refuse. Neither an expected matrix
nor a score replaces failed observed information or an LR receipt.
The archived observed failures at 45 and 77 remain failures.

Pilot size per group floor(n_g^(2/3)), same participant assignments
across hypotheses. No branch choice on the holdout, no retry, refitting,
reverse split or cross-fitting in the primary design. Use the embedded
H0 pilot point c and **holdout** group fractions in the expected full
physical H1 Fisher matrix I and holdout raw score Z=sum score_i/sqrt(b).
Order coordinates as delta, gamma, phi, with all 12/24 physical genuine
directions and common levels as registered. Let eta=(gamma,phi).
Use verified linear solves for

    W = I_delta,eta I_eta,eta^{-1}
    J = I_delta,delta - W I_eta,delta
    Q = (Z_delta-W Z_eta)' solve(J, Z_delta-W Z_eta).

Project onto the full linear span, even at genuine endpoints. No
interior classification, transformed asymptote derivatives, deletion,
ridge, clipping or pseudoinverse. Require verified positive full,
nuisance and efficient information and condition upper <=1e8 in addition
to existing checks. Use the upper endpoint of the central chi-square_d
survival enclosure for this score statistic only. Retain the parent
numerical width rule and averaged score and information error budgets.
M2 cone integration is not part of Q. No M2 gate is waived on its own
method. A noncentral correction, full-sample reuse or an alternate
selection method is not authorized by a refusal. Count refusal internally
as one and retain all M=2/6 slots. No public inference.

## Only immediate verification

Use retained complete-alphabet expected matrix intervals for embedded
omnibus rows 45 and 77 only. No likelihood, quadrature, fit or response
execution. Compare direct delta versus all-nuisance elimination on the
Python full matrices with staged gamma elimination on the R residual
matrices. Bind input files by hash. Bound solve errors by a residual
identity. Require each resulting 4 by 4 matrix independently positive
and condition <=1e8, and all corresponding intervals compatible.
Report actual failures. This does not test null size, solver success,
other families or acceptance. All future response experiments require
separate preregistration and authorization.
