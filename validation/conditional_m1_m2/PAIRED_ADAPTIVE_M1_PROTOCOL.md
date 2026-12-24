# Candidate-adaptive M1 enclosure and continuation protocol

Parent 2dfadadd709c26ffa3b93b627558b2e9e0651f6a. Prospective, research
only, authorization pending. Extends the numerical proof domain for the
paired screen. No change to native or common quadrature, optimizer, LR,
design, seeds, M1/M2 or U1 budgets, refusal rules, Holm, historical
failures or 699 statuses. Preserve the continuous-normal estimand.

## Per-point rule

Apply separately to every group at every actual pilot or projected
point. Bind the exact physical parameters, latent mean and variance
(including outward square root), chart, equality map and group. Require
the parent feasibility gates. With directed arithmetic let

    A = upper max_j a_j,   B = upper sum_j a_j,
    D = upper max_j |mu-b_j|,   0 < v <= sigma <= V.
    s = round_down(min(1/2, 3/(2 A V))).
    C = round_up(max(1, A, D+s V, V, B, 2/v)).

Require positive s and verify A V s <= 3/2 < pi/2. No fixed upper SD
cutoff. For z=x+iy in the strip, all exponential logit factors have
nonnegative real part. Logistic and complementary logistic thus have
modulus <=1. For E=exp(a(theta-b)),
|g+uE| <= |1+E| by expansion of squares, also for the complements.
Products are bounded by one. At fixed theta the physical a,b,g,1-u
derivatives are bounded respectively by D+V(|x|+s), A, 1, 1.
Moving-node mu and SD derivatives are bounded by B and B(|x|+s).
Fixed-theta density derivatives after variable substitution have factors
z/sigma and (z^2-1)/sigma. Consequently C(1+|x|)^2 dominates every
per-group probability and first derivative integrand before the standard
Gaussian density. Sum sharing through the physical map after enclosure.
This proof covers expected Fisher via derivatives, never observed Hessians.

For trapezoidal step 1/k, integer truncation L>=2 and both endpoints
included, bound absolute integration error per scalar by

    Estrip = 8 C exp(s^2/2) / (exp(2 pi s k)-1)
    Etail  = 4 C (L+1/L) phi(L).

The shifted contour bound uses E(1+|Z|)^2 <=4 on each edge and Gaussian
decay at infinity. For omitted nodes the real majorant is decreasing
beyond L. Directly integrate the polynomial on [L,infinity). In particular
integral (1+x)^2 phi(x) dx <= (L+2+2/L) phi(L) <= 2(L+1/L) phi(L)
there, by the Gaussian tail inequality. Double for both sides.

Before evaluating responses, choose the smallest integer k >=24 and
L>=12 in Python with each term <=2^-91, independently >=27 and >=13
in R. Use directed comparisons and increase the corresponding integer
until proved. Reuse the existing nodes when sufficient. Add both errors
outward in addition to roundoff. Use certified range reduction for exp
(increase binary scaling until the Taylor argument is within [-1,1]),
MPFR directed endpoints in R. Preserve the dot-product dimension proof
by checked blocking and interval summation. Independent implementations
use fixed-theta versus moving-node derivatives. No grid agreement as proof.

Propagate intervals through positive cell probabilities, derivative
sums, log likelihood, physical score, full expected information, Schur
solves, U, projection, studentization and tail as applicable. Keep
average score, information and empirical covariance errors <= b^(-3/4),
U and threshold widths <=1/a_g, projection norm error <= A_pilot^(-3/4)
and every tighter parent requirement. Here A_pilot counts pilot persons,
distinct from A above. If arithmetic widths require refinement, double
precision and k, increment L by one, using only the same fixed point.
Never rerun the estimator. Stop on failed identity, incompatible
certificates, inability to prove a required comparison or budget stop.
Freeze executable/dependency hashes and verify analytic fixtures before
any resumed work. No change to other gate classifications.

## Immutable checkpoint and prospective continuation

Dataset 3-1, H0 converged at iteration 354. Preserve the original stop
at the old strip guard (F1 SD 1.2733150993264468). The separate existing
M1 certificate used s=1/2, C=32, grids (24,12) and (27,13), proving
per-scalar truncation plus discretization below 2^-90. Its maximum
score and information radii were below 1.81e-10 and 2.18e-9.
Retain those results without retrospective relabeling or recomputation.
Local SHA-256 anchors follow, relative to tools/cone-audit.

    paired_2dfadadd/manifest.json 206f027d5f5a58d130e8ecb9b0a2f7f0c953a51c117f7c980533cc0e61fd9d91
    paired_2dfadadd/screen/attempts.jsonl 31e47776c9be11e17ae697f7bd223d9346d7a6aeff2d597a2c2a3bfcd4f29b54
    retained responses (C order uint8) e6a524891536e6f00ea679e971cae743522db71d3fb4f31aeb56af2f746ffb49
    m1_3_1_h0/check.py aaafdc4f3d65128c8d3974b9483927ee626726d888cca094fad7df6efa43035a
    m1_3_1_h0/check.R b4eba34a984f561315ba0c3de5e551c5bd0137a75b09f144de2e4c7c63d22516
    m1_3_1_h0/result.json b9571050256dd76e9ec164f80470c5e04c3cba8aca9b172bf31915ae6604f48b
    m1_3_1_h0/point.bin 4900ed969e1c95be33e242edf749b8d2d8e1d4baf5dbb63856aa4602208d8c88
    m1_3_1_h0/R.bin 3e79327105d00041a24eb4add074264f72126622c80b6ec855478c57e9d7c72a

After approval only, hash-check all artifacts and bind a new append-only
fsynced continuation ledger to the original stopped ledger. Load existing
3-1 replay files, verify the response hash, split and exact H0 bytes.
No stream regeneration, re-reservation, H0 fit or replacement result.
Use retained interval arrays where available. Only evaluate missing
downstream quantities and mandatory independent checks at that point.
Record supplemental diagnostics separately. Preserve the original
interruption in all reporting. Next unattempted fit is 3-1 H1. Then
4-1, 3-2, 4-2, 3-3, 4-3 once each under the original manifest.
At most five first generations and eleven first fits. Retain 90 CPU
minutes, 180 elapsed active minutes, 900 s per dataset and 2 GiB peak
including prior work. Debit the original 8.84375 CPU and 16.266 wall
seconds plus any other attributable overhead and verification. Bound
unmetered work conservatively before continuing or stop if the remaining
allowance cannot be established. No automatic execution or promotion.
