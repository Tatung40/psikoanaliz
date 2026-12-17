# Independent four-cell Grok falsification — prospective experiment

Pinned main: 26b04672696a76ec3937919ce951ec61e54f0807. Only h699:a7e96ba1baf141f7e781, h699:5a2aa8815711a2d2f930, h699:5a6b67f30c2bc611151d, h699:fb58e213ab018a42055d are targets. No inventory/status, production or historical-evidence changes in this experiment.

## What was independently falsified

1. Off-pattern slopes are not generally null directions of an unrestricted nominal information matrix. They expand the statistical model. Reference-category shifts (common category slope vector plus common intercept) are genuine response-probability invariances. Pure CFA zero restrictions and fixed latent moments remove continuous coordinate ambiguity; residual sign symmetries are discrete. Positive complete-data conditional item information does not prove positive marginal observed information or existence of a finite MLE.
2. The redundant chart has 192 item coordinates PLUS THREE correlations, not one. Let L be the192x72 item selection matrix and J=diag(L,I3). Full restricted information is J' I_redundant J, including all item–correlation cross-blocks. L' I_item L alone is not the full75 information.
3. Three profile values approaching5 establish local improvement, not global nonexistence. A better unboxed optimizer can be attempted; however core/irt_mirt_3d_nominal_information.py and MASTER_THIRD_NOMINAL_PROTOCOL.json explicitly retain |a|<4.9999 and |d|<5.9999 admission. These gates cannot be removed by declaring old boxes irrelevant. Optimization uses no item bounds; a root outside those original gates is reported as a failed original recovery.
4. Grok's ordinal pooling example has an arithmetic error. With O=(8,1,8), E=(6,.5,10.5), unpooled Pearson=1.7619047619047619; legal adjacent pooling produces1.5567765567765568 or1.0303030303030303 across category permutations. The claimed .5151515152 is not obtained. The qualitative noninvariance remains correct. These arithmetic values were independently evaluated in JavaScript before the experiment.
5. Pinned mirt1.48 itemfit.R (tag commit a95523595be1d3d1df60b425fab42a1a02ce612d, file blob recorded in protocol) pools only inside its return.tables branch for X2/G2. The scalar return.tables=FALSE path used by the original Batch4 G2 reference does NOT pool, even with default mincell.X2=2. Do not change mincell.X2 to force agreement. Direct scalar X2 is the matching reference; returned-table pooling is archived only as a diagnostic.
6. One full finite-difference Hessian is not one likelihood evaluation. Reuse exact pure-factor posterior contractions for final75-coordinate Richardson information. No additional R EM calibration is scientifically required for the covariance reference at the same stationary center; use the existing unchanged mirt probtrace/customGroup/numDeriv evaluator.

## Exact full observed information

For pattern i, node q, define t_iq=sum_observed log p_jy(theta_q)+log w_q(rho), where w is the SAME normalized GH15^3 N(0,R) reweighting as archived. Let pi_iq=softmax_q(t_iq), s_iq=gradient t_iq and H_iq=Hessian t_iq.
Then g=sum_i f_i E_pi(s_iq), and
I=-sum_i f_i [E_pi(H_iq)+Cov_pi(s_iq)].
This formula includes all75 coordinates. Item–rho complete-data Hessian blocks vanish in physical fixed-node coordinates, but observed cross-information is -sum_i f_i Cov_pi(s_item,s_rho), generally nonzero.

For item j, category k>0, xi=(theta_loaded,1), score=(1[y=k]-p_k)xi; item complete-data Hessian is -[diag(p_free)-p_free p_free'] tensor xi xi', with the72 coordinates ordered three slopes then three intercepts per item. Missing-item contributions are identically zero.

Let K=R^-1 and E_r be the symmetric matrix with ones in the correlation's two positions. For the unnormalized normal log density:
d_r=-tr(K E_r)/2+theta' K E_r K theta/2,
H_rs=tr(K E_s K E_r)/2-theta'(K E_s K E_r K+K E_r K E_s K)theta/2.
For normalized grid masses, subtract E_w(d) from d and subtract E_w(H)+Cov_w(d) from H. Omitting grid-normalization derivatives changes the archived estimand.

The experiment uses the already verified full analytic score for Newton; central score Jacobians include every cross-block. Final admission uses the ORIGINAL scalar Richardson .01/.005 formula and full covariance, not a slopes-only approximation.

## Exact correlation chart

Physical rho=(a,b,c), l=sqrt(1-a²), k=(c-ab)/l, m=sqrt(1-b²-k²). The R computational coordinates are eta=(a/l,b/m,k/m).
dk=(-b/l+(c-ab)a/l³,-a/l,1/l);
dm=(-[0,b,0]-k dk)/m.
The exact Jacobian rows are ((1-a²)^(-3/2),0,0), (0,1,0)/m-b dm/m², dk/m-k dm/m².
The full transform is diag(I72,deta/drho). Away from stationarity H_eta=J' H_rho J+sum_r score_r Hessian(rho_r); dropping the second term is invalid. The new optimizer stays in physical coordinates and rejects non-PD R, avoiding this omission and a duplicate chart. Existing R numerical-Jacobian check1e-8 remains required.

## Nominal null and identity

Given original frozen theta bins, E=n p at their original mean theta, r=O-E. For free multinomial logits with reference category0:
I_eta=n[diag(p_free)-p_free p_free']; I_eta^-1=[diag(1/p_free)+11'/p0]/n.
Thus r_free' I_eta^-1 r_free=sum_c r_c²/E_c, including O_c=0. Category permutations leave the statistic unchanged when all observed/expected cells are permuted together. This is a simple grouped multinomial score/Pearson statistic at plugged-in fitted probabilities, NOT the nuisance-adjusted efficient score test of the fitted NRM. The original census only specifies nominal R API/null matching and invariance; no promotion is authorized by this experiment alone if review finds a stronger original null.

Reuse the frozen Batch4 data/parameters/EAP and exact missing mask, existing grouping function and count tables; require original G2 reproduction as input identity. No new item fit, scoring, imputation, grouping/pooling rule, p-value or inferential claim.

## Prospective budget and stopping

NRM: deterministic saved-point Python/R checks only. MNRM: reuse archived N1050 generation hash and failed75-coordinate center from run48163482355/artifact16217582525. Rebuild identical registered bytes only; mismatch stops before recovery. ONE safeguarded Newton/trust-region optimization, at most20 iterations, no item boxes and no L-BFGS-B retry. Native CPU cap600s reserves at least roughly300s for R; aggregate native+R+driver hard budget900 CPU-seconds. Every actual process cost is recorded; no invented cost or PASS.

Preserve every original score, interior, probability, center, Jacobian, PD, condition1e8, SE1e-5+.001|R|, stdcov.001, Richardson.001, likelihood1e-6 and contraction1e-8 gate. R runs only if native passed. Archive raw aggregate failures BEFORE comparison; never upload response rows, masks, CONFIG or stdout containing them. No new statuses or PR until actual independent passing evidence is reviewed.
