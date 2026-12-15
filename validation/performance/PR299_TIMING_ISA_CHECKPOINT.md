# PR299 isolated timing/ISA checkpoint

Base PR299 HEAD: be9b2bfc1ce29791fa18ddc0d429f16eb52e85c9; branch fix/pr299-production-timing-isa.
Licensing files and PR299 branch are untouched.

Actual failed run49496060018/job152391087346: original kernel median0.15277400499999771s, current0.25578026300000545s; bitwise equality true; no bounded-comparison refits. Full replay35.408760516s passed deadline60s and target48s. Three production contracts PASS; only strict kernel-benefit assertion FAIL.

Candidate removes advanced-index read/write temporaries with masked, in-place sequential additions. Exact item/row/coordinate arithmetic, prior, logsumexp, Richardson scales, model validation and historical source reversals are retained. New tests include all-missing rows/items and NaN/+Inf/-Inf encodings across four binary parameterizations. No speed or scientific PASS is claimed until the isolated automatic workflow executes unchanged four-test MAP3PL production contracts.

Actual run49496060037: same_environment SUCCESS; historical job152391095401 BLOCKED before calibration by missing host AVX-512; d4 job152391204014 failed solely on historical prerequisite. No numerical D4 defect established. Required flags avx512f/dq/bw/vl, actual NumPy AND SciPy SkylakeX dispatch, single threading, and all SIX immutable historical hashes remain mandatory. Generic ubuntu-24.04 does not guarantee ISA. Existing D4_HISTORICAL_RUNNER repository variable must identify a provisioned eligible runner; no verified eligible label is available through the connected tools. Hardware provisioning remains an external blocker; no speculative label, emulation, historical skip or archived PASS substitution.

Next: inspect isolated CI once after completion. Integrate only a passing timing commit by cherry-pick into Claude's then-current branch, preserving concurrent licensing work. Hardware gate requires an eligible runner and actual historical reproduction. No merge; all699 statuses and historical hash literals unchanged.
