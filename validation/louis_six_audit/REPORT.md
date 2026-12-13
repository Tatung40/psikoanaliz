# Six Louis-information Wald candidates
Base ca41df9c52996041b43a52d345e09cf8131868ac. Recovered original cells: zero. All six remain REQUIRES INFERENTIAL VALIDATION; all 699 IDs and statuses untouched.

## What is verified
Reused the prior sprint's executed analytical Louis computation and actual R mirt1.48 full joint covariance. The prior tool call took 6.8s wall time; CPU was not metered. No new fits, R calls, simulations or repeated numerical probe.

GRM uses logistic cumulative probabilities with discrimination a and thresholds b=-d/a. GPCM uses category logits a*(k*theta-sum steps), steps=-diff(d)/a. Derivatives include mixed discrimination/step terms. NRM uses category0 slopes/intercepts zero and fixed R a1=1, with 48 free coordinates. Latent mean0/variance1 fixes location/scale; common NRM orientation is a discrete reflection and slope covariance signs must transform together, not independently by item. No additional free latent or reference-category coordinates are included.

R covariance transforms by J V J^T, including slope/intercept cross blocks. Archived analytic J agrees with two central differences: GRM1.1244e-9, GPCM6.0679e-10, NRM2.0177e-11 (<1e-8). Archived centers unchanged and all numerical gates true. Full joint observed information is -E[complete Hessian|responses]-Cov(complete score|responses); no item-block diagonal approximation.

The executed probe agrees with transformed R covariance with maximum standardized discrepancies 4.07764e-8 / 1.05180e-7 / 2.62940e-8. Scores/person 3.21831e-9 / 6.97875e-9 / 1.53369e-9. GH61 sensitivities <=6.57083e-5, below .001. SE discrepancy acceptance ratios <=.031806. These are numerical checks at the archived centers.

## Why none can be promoted
Original cells request other_regular_complete Wald CI95. P4-C1 covers N2000/J10/C4, GH21, max500, tol1e-4 and its registered generator; archived centers are N300/J8/C4 and a different numerical profile. The original coverage [.925,.975], Bonferroni2.690 cluster interval inside that range, MCSE<=.004 and refusal<=.01 have no matching new evidence. No exact finite-sample pivot has been established for these marginal likelihood Wald statistics.

core/polytomous_observed_uncertainty.py checks archived stationarity, current dimensions/settings, convergence, finite bounds, covariance/SE diagonal consistency and PD/condition. It does not compute the current response-data score or derivative stability. fit.converged and covariance PD cannot supply those missing checks. core/polytomous_certification.py independently refuses these N300 intervals. Existing qualified P4-C1 evidence is preserved.

Thus current-data admission would still require matched full score, coordinate/identification checks, full information, condition, boundaries and derivative stability on the actual data. Even implementing those checks would not establish original inferential coverage. No production amendment is justified by this audit.

## Executable archive
replay.cjs serializes the previously executed JavaScript algorithm, using Node zlib instead of the sprint's inline inflater. It verifies exact base file bytes with git show and decompressed fixture SHA256, then recomputes only deterministic frozen-center quantities. The packaged Node entry point has not itself been executed; prior numerical results and newly executed inventory/archive assertions are separately identified in RESULTS.json. It prints only aggregates, never responses.

RESULTS.json preserves the prior raw aggregate outputs. No CPU number is fabricated. This audit performed only six-ID/699-ID/status and archived gate assertions, all passed.
