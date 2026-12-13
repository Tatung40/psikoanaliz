# Matrix boundary audit for h699:25bc2f18d4bcd90ac4d1

Base ca41df9. Prior unbalanced interior evidence 19c32baa was reused. The new checks executed at c09b45d, run 49131958891. See boundary_results.json. Reproduce with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 validation/recovery42_reml/boundary.py using the isolated workflow environment. Run node validation/recovery42_reml/bounds.cjs for the separate proof constants. No production files or canonical inventory entries change.

## Domain and solver

For complete vector measurements on arbitrary observed events, X is the dimension intercept design. An orthonormal basis Q for its orthogonal complement yields z=Qᵀy and Vc=QᵀVQ. Factor Vc directly. There is no determinant or inverse of any individual covariance component. A singular residual is allowed exactly when the contrast law remains nonsingular and component directions are identified. The driver rejects rank-deficient contrast covariance and incidence aliasing. An observed 2×2 cycle with singular residual fails, whereas disconnected trees with independent positive definite person and item effects admit a singular residual. A tree incidence matrix has full row rank by successive leaf elimination. The likelihood includes log det(XᵀX)/2 for the same REML convention as before.

The derivative of negative restricted log likelihood with respect to Vc is (W−WzzᵀW)/2 with W=Vc⁻¹. Contract it with each projected incidence kernel for the symmetric gradient G of each component C. Python optimizes feasible C=LLᵀ with gradient 2GL. A positive dual direction proposes a reduced rank chart, followed by a feasible Newton solve on that chart. It must pass curvature, PSD, G PSD and GC=0 tests. The chart-selection heuristic is not a scientific acceptance threshold. Rank zero, alternative pivots and general dimensions are not implemented in this bivariate solver. No clipping, jitter or relaxed gates. The prior missing-coordinate reduction remains preferable for sparse omissions with invertible residual. This observed-event solver is a separate dense fallback; it does not support partially observed vectors.

R independently builds random-effect incidence using model matrices, QR contrasts, reverse triangular factors and an analytic score. Both preliminary nlminb returns were code 1 and cannot be counted as converged. The separate Newton stage completed both fits with positive definite factor Hessians, factor scores below 1.1e−14, matrix dual feasibility and complementarity. The driver did not log the preliminary Python BFGS status; its result is only an initializer. The verified result is the final matrix solution. Numerical checks retain 1e−10 analytic and 1e−8 cross-engine tolerances. No third-party multivariate REML package was used.

## Why the two deterministic optima are unique

These are constructed diagnostics, separate from existing fixtures. Per independent block there are d scalar measurements, r=d+2 blocks, common intercept design X within each block and target block covariance V. For the three-edge tree the residual is rank one. For the four-event incomplete person × item × rater design all three main effects, all three two-way interactions and the residual are estimated, and the person component is rank one. Its universe covariance is [[1,.5],[.5,.25]]. Both constructions have independent block incidence labels and a common dimension mean. The incidence Gram matrices are invertible.

Write H_i for block incidence kernels. For active index k, choose M in their span with tr(M H_i)=δ_ik. Put D=M⊗wwᵀ with w=(−.5,1) perpendicular to the active loading (1,.5). The deterministic Helmert construction gives zero sum of block vectors and scatter

    S = rV − X(XᵀV⁻¹X)⁻¹Xᵀ − VDV/4.

The executed Cholesky and scatter checks establish feasibility. Differentiating the restricted likelihood gives all gradients zero except wwᵀ/8 at k, proving dual feasibility and complementarity. The following global argument is specific to these constructed exact scatters.

For any feasible competitor B, singular B cannot have a nonsingular contrast law since a difference between blocks would have a null direction. Set A=V^(.5) B⁻¹ V^(.5), P the orthogonal projector onto V^(−.5)X and T=V^(.5) D V^(.5)/4. Write h(a)=a−1−log a. Twice the negative restricted likelihood difference is

    r tr h(A) + log det(A compressed to P) − tr P(A−I) − tr T(A−I).

By log concavity on compression (diagonalize the compression, then use scalar Jensen on each eigenvector), this is at least (r−1) tr h(A) − tr T(A−I). The independent bounds script computes c=||T||_F/(r−1) via tr(DVDV), giving c<.15 in both cases. Feasibility gives tr T(A⁻¹−I)=tr D(B−V)/4 ≥ 0. If every eigenvalue a≥.25, then

    tr T(A−I) ≤ tr T(A+A⁻¹−2I) ≤ ||T||_F Σ (a−1)²/a ≤ 5 ||T||_F Σ h(a).

The last inequality follows by integrating the derivative ratio 1+1/a from 1. Since 5c<1 this proves strict increase unless A=I. If some a<.25, use the lower bound Σ[h(a)−c|a−1|] after division by r−1. That single term exceeds h(.25)−.75c. All others are at least log(1−c)+c by scalar minimization. Even at d=8,c=.15 the total is positive. Hence V uniquely minimizes the exact objective. Independent incidence kernels give unique components. Floating-point fits were compared with the analytical targets, with no assertion of exact equality in machine arithmetic.

## Admission decision

Original group other_unvalidated_designs remains UNSUPPORTED RUNTIME. The existing validation/gtheory_advanced/PROTOCOL.json limits multivariate evidence to balanced matrix moments and explicitly defers general multivariate REML. Its boundary comparisons are descriptive. No registered universal admission gate is supplied for this parent. We preserved the original rules and made no new qualification. The independent R agreement, verified interior cases and boundary examples are numerical evidence only. The experimental implementation does not establish general-design or boundary optimizer coverage, production admission, output/export/replay support or a matched production runtime baseline. No PRMSE or VAR claim follows. No inferential campaign was run.

Single-run Python elapsed times were 38 and 226 ms including setup. Successful driver and R child CPU totaled 0.832 s excluding provisioning and imports. These are diagnostic measurements only.
