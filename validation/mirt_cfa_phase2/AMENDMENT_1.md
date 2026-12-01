# Amendment 1 — targeted convergence retest (registered before execution)

Trigger: Nihai_2F_GPCM (N=248, sparse lowest categories) — both engines converged, parameters within .001, but category probability (2.1e-4), IIF (1.1e-3) and EAP (1.0e-3) exceed registered gates, while same-parameter cross-scoring agrees to 1e-14 (scoring identical; difference arises in calibration). Common-grid logLik differs by 2.7e-6.

Hypothesis: the discrepancy is convergence-tolerance limited on a flat likelihood (|ΔLL|<1e-7 stopping), not an estimator difference.

Test (one continuation per engine, no cross-engine information): each engine restarts from ITS OWN saved solution with tol 1e-10 and max_iter 5000; identical data, estimand, bounds, quadrature, optimizer and gates. The original FAIL is retained unchanged. If the continued solutions pass, the root cause is supported and the case is reported as PASS-after-continuation (original FAIL kept). If not, the case remains FAIL.

M255_2F_GPCM is not retested: its EAP/SD and native-LL failures are scoring-objective differences already isolated without refitting (Python mirt 1.2.0 floors response probabilities at PROB_EPSILON=1e-10 in log-likelihoods; one aberrant pattern has probabilities ~1e-42 on posterior-relevant nodes). A tighter tolerance cannot change that; no retest is justified.
