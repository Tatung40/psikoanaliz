# Stage A closure at 891303510d95dd721c6dac9f590a0d2aa7b5dc55

**FUTILE.** No Stage B or C. Both independent calculations exclude the
required .80 null acceptance for every slot under the original pilot.
These are upper bounds on probabilities over hypothetical samples,
never measured rates. The supplied scratch path was unavailable. This
reproduces the protocol from source, without attributing numbers to a
scratch implementation.

|model|per-group N|largest null upper, rounded up|largest alternative upper, rounded up|
|---|---:|---:|---:|
|3PL|1000|.001955|.002503|
|3PL|8000|3.782e-12|6.059e-12|
|4PL|1000|.0001745|.0002510|
|4PL|8000|9.676e-15|2.634e-14|

## Independent certificates

All 96 scope/law/size bounds use M5,M6 singleton discordances. Given
ability, membership in a fixed union of ten-item strata leaves the anchor
pair independent. Conditional mixing preserves nonnegative covariance
by monotonicity. For each realized table the KL inequality holds for
every such union, hence also the selected one. Conditional pooling costs
at least (r+t) times binary entropy, at least 2 log(2) min(r,t).
Acceptance therefore requires min(r,t) <= floor(log_4(A)) in each group.
The protocol's Poissonization uses independence only across strata
before conditioning. Divide by the exact-total probability, union bound
orientations, multiply independent groups. Python uses balanced truncated
generating functions, R sequential CDF recursion. Largest absolute
endpoint difference 3.094e-13 or less.

All 96 null charts pass independently. Full ranks for joint omnibus,
uniform and nonuniform are 48/44/48 (3PL), 60/56/60 (4PL). Pair ranks
42/40/42 and 54/52/54. Tested dimensions 4/2/2 and 2/1/1. All H0 ranks
equal full minus d. Every efficient minimum eigenvalue exceeds .0019132,
all certified condition uppers below 1,152,573. These are witnesses at
the registered truths only.

For pair reference SD s, pull derivatives back from the original metric
by 1/s for a and s for b, focal mean and focal SD. Genuine coordinates
are unchanged. Affine shifts drop out. For all null truths a' in
[.8,1.8], |b'|<=2.1, no flatness or computational wall. Derivatives for
upper asymptotes are with respect to 1-u. Both implementations use the
FISHER_RESULTS.md independent complete-alphabet integrations. At all
new truths including alternatives a<=1.7, |b|<=1.6, |mu|<=.5,
.9<=SD<=1.2. On strip 3/8, 1.7*1.2*3/8 < pi/2, logistic factors and
complements have modulus <=1. The same 4096(1+|Re z|)^4 majorant covers
fixed and moving first derivatives. The ARCHIVE_RESULTS.md error formula
at (24,12) and (27,13) remains below 2^-58. Python real logistic
exponents have magnitude <29, normal exponent is split. All integrated
null cells positive, total mass and derivative checks passed.

For each chart verify the two eliminations (regular block and entire
nuisance block) from the full matrix. The congruence for a proposed W
exceeds the true Schur complement by R C^-1 R' with R=B-WC. Charge the
squared residual Frobenius bound divided by a certified lower eigenvalue
of C. Use the existing independent spectral tests. No rank follows from
overlap alone. After matching coordinates, all 98,304 probabilities,
231,488 full entries, 40,656 first Schur entries and 336 final entries
were compatible. Largest final midpoint gap 4.674e-10 or less.

## Audit trail

Initial Python reshaping selected M1,M2. Discard its preliminary .547433
bound. Recompute the pooling only from the unchanged probabilities.
Initial R nonuniform labeling tied the studied b and produced full
dimension 46 instead of 48 in the first joint case. Reject that run.
Correct the mapping and recompute in R. The independent roster and
matrix comparison caught both errors. R issued locale warnings. Python
integration and corrected pooling took 9.78125 + 2.1875 process CPU s,
peak 111779840 bytes. R corrected run 14.63 CPU s, peak 205516800 bytes,
earlier rejected R run 22.74 CPU s. Timers are internal, excluding setup
and comparison. No fit, response sample, RNG, or LR gate change.

To reproduce in an isolated Windows research scratch directory with
the parent dependencies, direct.dll and single-threaded BLAS, run
python stage_a.py, Rscript --vanilla stage_a.R, python stage_compare.py
in order, assertions enabled. The final scripts incorporate the repairs.
Fresh timings differ. stage_a_results.json records U by model-law-N-groups
(Python then R), ranks by added item and family (0 omnibus, 1 uniform,
2 nonuniform), and scratch binary digests. Each rank entry includes full
dimension and d, then certificates for full, phi, phi-profile, H0 and
efficient. Python tuples are minimum lower/upper, maximum upper and
condition upper. R tuples are minimum lower, maximum upper, condition
upper and descriptive midpoint minimum. Original evidence is unchanged.
