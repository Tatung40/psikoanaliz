# Crossed multivariate REML readiness

Scope is one random person factor, one random facet and a vector residual, independent Gaussian components with an intercept per dimension. Missing scalar coordinates must be absent rows under an ignorable mask. This is a matrix estimator only. No D-study, CI, PRMSE, VAR or blanket admission is implied.

## Identification and numerical domain

Write H_k for the person, facet and event incidence Gram matrices on the observed scalar rows. K is the fixed-effect space spanned by dimension indicators. Each dimension must appear. For each unordered dimension pair (a,b), restrict every H_k to rows of a and columns of b and double-center. Those three rectangular matrices must have rank three when vectorized as columns. This is necessary and sufficient for identification of the linear contrast covariance model because distinct symmetric pairs occupy disjoint residual blocks after within-dimension centering. The rank check concerns the unrestricted linear map. Reject deficient maps even when a particular face could be identifiable under extra constraints.

For orthonormal Q spanning the complement of K, require QᵀVQ positive definite and numerically full rank. V sums H_k multiplied entrywise by the component covariances indexed by dimension. No component inverse, jitter or eigenvalue clipping is required. With P=Q(QᵀVQ)⁻¹Qᵀ, the derivative of negative restricted log likelihood in component k is Xᵀ[H_k ⊙ (P−PyyᵀP)]X/2, X the dimension indicators. The normalization includes log det(XᵀX)/2. A singular residual is admissible only when the observed contrasts remain nonsingular.

## Dispatch and checks

For a nonempty missing set occupying at most a quarter of the Cartesian grid, compute conditional scatters via the verified missing-block formula from UNBALANCED.md. Require monotone EM, strictly positive covariance updates and the registered interior score. Compare the objective and gradient to observed-space calculations, and require local curvature. An infeasible M-step, an exhausted EM loop or a larger missing set takes the observed-space path with a fresh feasible factor start. A failed numerical or identification check raises an error. This implementation retains dense identification and audit checks and deliberately caps input at 256 observed scalars. No production scalability claim.

The initializer optimizes square factors, using 2GL as the gradient. The dual suggests a trial rank. Pivoted QR of Lᵀ selects independent rows and a basis for a new local factor chart. The first r selected rows form a triangular block after permutation. A zero-rank component has no chart coordinates. A weak or wrong rank proposal is not a final result. Re-optimize and require rank consistency, positive chart curvature, matrix PSD, dual feasibility, complementarity and a positive minimum eigenvalue of C+G for each block. Under strict complementarity these check a local solution. They do not give a global optimum guarantee. Weakly complementary boundaries are refused. The initial gradient and rank-selection cutoffs are algorithmic, separate from the final gates.

## Reproduction

Use the isolated workflow audit-mv-readiness.yml from the pinned audit branch. It verifies the prospective protocol commit and unchanged production and inventory paths, then stages reml_candidate.py temporarily as core/reml_candidate.py. The API uses multivariate(data, person, facet, dimension, score). It accepts long-form input, returns ordered covariance matrices and dimension labels, observed counts, settings, digest and diagnostics. Keep the matrix-only adapter separate from the legacy mean-based composite path. The workflow exports aggregate metrics only.

The R solver uses scalar incidence and an independent QR basis, upper triangular factors, nlminb initialization and a separate Newton score/curvature gate. The reference consumes only observations. The tests compare each covariance matrix and compare the objective and full matrix gradient at the R result. Two constructed cases have known normal-cone scores. For the component directions D_j solve the Gram system for a dual perturbation T with tr(TD_j)=2⟨G,δC_j⟩. Subtract VTV from the centered scatter in BOUNDARY.md. Then the negative restricted score equals the prescribed G. This construction is for deterministic verification only.

## Executed results and review decision

The protocol was committed at b794c6b1b03ae887d46c186620fff34fd55d2285 before implementation. [Run 49132922175](https://github.com/Tatung40/psikoanaliz/actions/runs/49132922175) executed 9e6010e89574d8166bff74b2e4bd8c1070882939. See RESULTS.json for raw aggregates, including timings, covariance matrices, convergence diagnostics and the artifact SHA256.

| New case | Route | Estimated ranks U,F,E | Largest absolute covariance gap from R | Fit wall seconds |
|---|---|---|---|---|
| Two different missing scalar scores | Sparse, 29 EM iterations | 2,2,2 | 1.496e-11 | 0.01854 |
| Partial 3D, zero universe | Observed | 0,2,3 | 1.688e-14 | 2.32303 |
| Partial 3D, singular residual | Observed | 3,3,2 | 6.440e-15 | 1.71740 |

Both rank-two charts selected zero-based pivot rows 2 and 1. The largest likelihood and matrix gradient gaps across the three independent comparisons were 2.061e-12 and 2.275e-11. Maximum complementarity residual across the two boundary fits was 1.679e-13. Both Python BFGS initializers stopped with code 2 (precision loss). All three R nlminb initializers returned code 1. These preliminary exits did not establish convergence. Subsequent rank-chart Newton checks in Python and the independent R Newton stage passed the prospective final tests. R final maximum factor score was 3.437e-12 or less. The measured total driver and child CPU was 9.21223 seconds, including offline replay, excluding setup. This is not a speed comparison.

Run checks include duplicate rows, infinite values, a single dimension, aliased labels and a singular contrast law. All three outputs passed ordered matrix CSV and XLSX round trips in ZIP plus experiment status/settings checks using the existing helper definitions extracted by AST. The zero-universe case passed actual core recorder capture, fresh isolated Python execution of the bundled analysis, numerical parity and source-tamper refusal. These are runner-only tests. No real Streamlit route was installed. No browser, academic-report or production CI claim follows.

**Review:** suitable for review as an isolated experimental estimator. Hold production integration and original promotion. Only the crossed two-factor adapter with dimension intercepts was tested here. The prior three-factor boundary research remains separate. Four- and five-dimensional behavior, arbitrary designs, scale sensitivity, large masks, borderline rank transitions and real UI admission are unverified. The adapter returns observed-grid counts, no population mean and no eligibility for legacy derived coefficients. It must not be wired directly into the existing composite handler. Pre-existing inventory, kernels, app and fixtures were diff-checked unchanged against ca41df9. No evidence transfer to other cells.

## Prospective production review plan (unexecuted)

Before collecting further evidence, separately freeze exact future design files, coordinate masks, labels, component truths, reference environment and hashes. Include independent 4D and 5D cases, different orderings of the same dimensions, partially observed vector designs with missing pairs, a change from an interior to an active optimum in the EM dispatch, identifiability failures, and coherent unit rescalings. Predeclare fixed resource bounds, document refusals, and retain every failed initializer and final outcome. For added effects require a separately verified incidence specification. Require matrix-by-matrix R parity, derivative checks, strict complementarity and all original scientific-policy checks. Rank-deficient and nonunique results may not inherit new certification. No extrapolation from diagnostic examples.

Before exposing any estimator, bind its explicit method, design, coordinate order, data hash, mask and source to the cache and offline bundle. Disable unsupported secondary computations. Require an explicit warning and method in both languages, report and export round trips, stale-cache and actual browser tests, a clean offline replay, independent source review, unchanged inventory and full required CI. A separate decision is required for the broad parent. This plan grants no retrospective certification.
