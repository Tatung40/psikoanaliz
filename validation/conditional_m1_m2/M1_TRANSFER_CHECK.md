# Prospective M1 full-jet check

Parent 809b8167. Research only. Retain all earlier failures and gates.
No production likelihood, inference, response fit or M2 execution.

Use the registered group 1 (zero based), shift 0, alternating pattern,
face 1 for 3PL and face 5 for 4PL. Evaluate p, the complete log score
and observed negative log Hessian in per-group coordinates (a,b,g[,1-u])
in item order then mean and variance. No deletion of boundary directions.
Require positive probability, full 38/50 dimensions, finite outward
intervals, p width <=1e-10, and agreement with the original continuous
probability, summed b score and b-by-b curvature by enclosure consistency.
Check every entry between languages. Agreement detects errors only.
Derive separate analytic integration errors plus arithmetic in each engine.
Use k=7+ceil(q/14), A=ceil(sqrt(120+2q)), q=ceil(log2 n),
step 1/k and truncation A. Evaluate full jets at n=1024. Check schedules
also at n=2^20,2^40. Independent Python product derivatives and R log-factor
derivatives. No observed information positivity inference from a single
pattern. Record maximum Euclidean and Frobenius error radii and resources.

Exercise the profiling inequalities on a separate deterministic positive
block example with nuisance identity, residual identity and cross block
[ I 0 ]/2 (pad nuisance if necessary). Use a unit nuisance score. Check
the bound under a dyadic perturbation and retain a singular refusal.
Check the exact one-dimensional constrained quadratic loss bound, the
fixed residual and separated local optimum counterexamples and the original
Bernoulli bias trap. Analytic fixtures only, no empirical localization claims.
