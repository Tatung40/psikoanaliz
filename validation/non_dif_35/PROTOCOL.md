# Non-DIF numerical recovery • prospective validation only

Base and exclusive target IDs in baseline.json. The seven source differences
from the much older protected manifest already exist at e1e4fbf. Require
exact baseline blobs. No production, inference, parent or status change.
Owner separately authorized one B instance and seven C profiles. No other
new profile. In particular the old ML boundary failures and 4PL c/d closures
remain. A is already limited evidence. Results below cannot transfer
coverage to another estimator or constitute global-optimum certificates.

## Ordered, single-use checks

Python mirt 1.2.0, normal GH61, original physical a,b,c,d blocks, independent
N(0,1), box [.1,5], [-6,6], [0,.5], [.5,1], c<d. ML no prior. MAP normalized
independent LogNormal(0,.5), Normal(0,2), Beta(2,8), Beta(8,2) as applicable.
Native cold EM without SE computation (replaced by full observed information).
No truth initializations. Preserve raw LL, log posterior, convergence,
iterations and coefficients. Require matching LL and applicable objective
within 1e-6, before any polish. No acceptance on EM failure. Newton maximum
40 steps, full physical outward KKT signs, target absolute projected score
1e-7, monotone backtracking (compare log likelihood ratios at rounding
scale), retain nonpositive-curvature failures. No ridge. Save every refusal.

A in order 3ML, 3MAP, 4MAP on the two B11 ok CSVs. Prespecified separate
starts from tol 1e-4 and 1e-10 (5000 and 50000 cycles respectively).
Require polished agreement 1e-9, 3ML LL -22596.29017964 within 1e-6.
Separate negative 4ML control tol 1e-4 only, after original refine_outcome
(no widening at our initiative). Check active a9, c1/2/10/11, d1/3/5/6/8/10.
No ordinary SE at a boundary. Check deterministic masked near-boundary
likelihood, gradient and information via >=40 decimal digits within 1e-12
relative to max(1, magnitude). No substitution for a failed check.

B one masked T2 ML N45000 J12, a=1.8..2.4 odd positions first then even,
b=-.3...3, c=.15, d=.87. Independent normal then conditional uniform responses.
Native mirt NaN input, 50000 cycles tol 1e-10. This is an experimental
interior instance only. No substitute data for historical boundary results.

C parity in this order, eight items, equally spaced a (odd positions first)
and b. Each line is one profile. Fixed mask where specified.
1. ML complete N18000 3PL a=2..2.6 b=.5..1.5 c=.25
2. Same partial
3. Same ML X and independent Y, Y slope a/1.15 and b'=1.15b+.25.
   Both links require LINK3PL_INSTANCE_PROTOCOL gates and equateIRT 2.5.2.
4. MAP complete N30000 3PL a=1.2..1.8 b=0..1 c=.20 (b,c only)
5. Same partial (all three blocks)
6. MAP complete N100000 4PL T2 ranges
7. Same partial

SeedSequence([20261225,319,35001,index,stage,rep,form]), B index 0,
C 1..7, parity stage 0 rep 0, confirmation stage 1 reps 0..4999,
form 0 except Y=1, PCG64. Fixed response-independent missingness uses
default_rng(2026120502).random((N,J))<.05 exactly as MASTER_BINWALD,
a design constant only. No replacement or redraw. C uses continuous-normal
pattern integration, independent multinomial draws by mask (integer
inverse CDF), certified total variation error <1e-7 per dataset. Fit GH61
as above with 3PL 1000 cycles tol 1e-8, 4PL 50000 tol 1e-10. Compare
expanded and count likelihood/score/information, stopping, SE, endpoints,
refusals and ordering. Preserve native fitting including its pattern
compression, no shortcut replacing EM. No extra data for this check.

## Independent checks and stops

Retain MAP4PL_PROTOCOL physical gates for every interior case, adapted to
existing coordinates. Require distance >1e-4 to each box face, d-c>.05,
score/N <=1e-5, PD, condition <=1e8, Richardson at 1e-4 and 5e-5 times
max(1,abs(parameter)), stability and Louis identity <=.001. Independent R
4.6.1 physical objective, analytic gradient, cold a=1,b=0,c=.2,d=.8,
SLSQP then up to 10 Newton steps using central score Jacobian. Logits
only for MAP solver as in map4pl_reference_v3.R. Require positive converged
solver status 1..4, physical score/N <=1e-9, full two-scale score Jacobian
Richardson covariance, independently of Python. Require actual R mirt
1.48 common-point probtrace, physical-to-native Jacobian and Oakes check.
Transform likelihood Hessian including second derivatives of -ab and
logits at nonzero score, add physical prior Hessian separately. No Oakes
rescue by alternate derivative. Same-point center <=1e-12, probability
<=1e-10, Jacobian <=1e-8, likelihood <=1e-6. Independent parameters and
objective <=.001, GH121 objective gap <=.001 with Python deficit <=.0001.
SE abs <=1e-5+.001|R|, covariance discrepancy divided by outer R SE
<=.001, including Oakes. Raw R failures retained. No retries. A check
on each independently eligible primary point even if secondary fails.
Any gate failure closes that profile. Independent profiles can proceed.
No Oakes at blocked faces. No inference from common-point checks alone.

Single-thread, 1800 CPU-s target, 3600 hard inclusive of R. Reserve before
each operation, measure process CPU and peak RSS. A per native run 180 CPU-s,
B 480, C native 120 per form, R A/B 240, C 75 (link 240/form).
Preserve incomplete work. No repeat after timeout or exception.
Apply MASTER_BINWALD admission 1.5 × measured end-to-end native CPU ×
5000 + 120 per profile, cumulative remaining budget, in order. Require
separate confirmation-start commit after parity and count checks. No start
without all prerequisites. For any admitted profile fixed 5000 independent
dataset clusters. Uncovered on refusal, no pooling items as replicates.
Block means and itemwise diagnostics, <=1% refusals, MCSE <=.004,
coverage ±2.690 cluster MCSE inside [.925,.975] and point error <=.02.
Wald ±1.96 curvature SD, link ellipse <=5.991465. No historical promotion,
inference release or fallback. Absent prerequisite = unresolved.
