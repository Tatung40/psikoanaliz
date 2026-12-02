# Prospective micro-closure: fixed-parameter numerical outputs
Baseline 3dcf2a3c9f0195b76c978b4168f7bbe131e46415. Commit this protocol before execution.
Policy D; numerical kernel equivalence only, no item calibration or inference certification.

## Frozen inputs / independent evaluation
Use ONLY cached R mirt1.48 parameter tables from the original M255 MGPCM and
the successful high-precision EFA MGPCM in validation/mirt_numerical_closure/EVIDENCE.json.
Verify every archive SHA256 before restoring. Do not alter that archive.
Use 32 NEW deterministic complete C5 patterns:
x[n,i]=(n*(i+1)+i*i+floor(n/5)) mod5, n=0..31.
These are diagnostic patterns, NOT a representative population or the private M255 cohort.
Trace grid {-3,-2,-1,0,1,2,3}^2. Posterior grid native GH15^2,
N(0,S) and zero mean, identical Cholesky convention. Complete data only.
Evaluate original R raw coefficients with all item/group estimates fixed;
reuse reference.R evaluate_saved and actual probtrace/iteminfo. No M-step.
Only person-mode optimization is permitted, not item refitting.

## Prospective gates, distinct from archived end-to-end measurements
- Preserve all existing criteria.json gates; none changed.
- IIF at identical coefficients: existing mapping_information=1e-8.
- TIF component absolute bound J*1e-8, derived by triangle inequality from
  J separate IIF component bounds, not a relaxed IIF criterion.
- Posterior full covariance at identical coefficients and same finite grid:
  absolute 1e-10 latent-unit squared. This is the existing production moment
  identity accuracy, testing weighted centered sums against independent R
  sums, with finite weights/nodes, normalization, symmetry and PSD checks.
  This does NOT certify integration-grid accuracy or frequentist coverage.
- MAP: shared N(0,S) log posterior, box[-6,6]^2, stable unfloored GPCM
  log-softmax. Existing 0.001 latent-unit engineering target is reused for
  coordinate agreement (same scale as calibration_EAP), NOT as a new coverage
  criterion. Require all R optim convergence codes0, finite objective values,
  and max projected-gradient norm <=1e-5 at BOTH engines' modes.
  For fixed GPCM slopes, negative log posterior is strongly convex:
  Hessian=S^-1+sum_i Var(category_i|theta)*a_i*a_i'.
  Require positive definiteness and verify analytic scores/Hessians against
  independent central differences at h=1e-4 and5e-5, errors<=1e-5 and1e-4.
  Report objective differences and boundary coordinates; no global-mode claim
  for other families. The native public MAP API exposes no optimizer flag;
  independent KKT audit is mandatory and cannot be replaced by close scores.
- ID/order exact, probabilities unchanged, no item parameter mutation.

Every output is judged separately. Failures remain FAIL/WITHHELD, never
promoted by another passing output. No tolerance amendments after results.
One execution batch, two frozen parameter sets, no retries/alternative starts.
No Monte Carlo. No general EFA/CFA/MAP/bifactor or M255 calibration promotion.
No automatic production registry promotion for arbitrary user fits.

## Deliberately withheld
M255 private1365-person responses are absent: real-data calibration closure
cannot be established. Overriding only scoring likelihood cannot repair both
native E-step and separately prepared/clipped M-step objectives. No new
calibration engine, global monkeypatch or unvalidated calibration substitution.
Existing unsuccessful binary/PCM bifactor and four Phase3 profiles unchanged.
No new efficient, equivalently constrained 3D NRM route has been demonstrated;
the two600s attempts are not repeated.
