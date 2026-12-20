# Pilot infrastructure (not an execution record)

No scientific pilot has been executed by adding this infrastructure. The committed
protocol, generator manifest, seeds, cells and thresholds are unchanged. All public
inference and decisions remain WITHHELD. `pilot_p` and `pilot_Holm` are explicitly
pilot-only diagnostic quantities for eligible fits; they are not certifications.

## Components

- `pilot_runner.py`: exact committed-source/runtime/CI preflight, manifest-only
  generator, fixed 4500-attempt schedule, separate worker processes, fit/contrast
  diagnostics and source/runtime receipts. Calling the CLI without `--execute`
  refuses before any draw. An uncommitted runner cannot pass preflight.
- `pilot_runtime.py`: exclusive OS-locked, hash-chained, fsynced append-only JSONL
  ledger; process-tree CPU accounting and forced Windows Job Object termination.
  The worker is created suspended and attached before it can generate data. Job
  affinity is one accessible core, with kernel user-time limit and combined
  user+kernel/supervisor monitoring. Wall and CPU ceilings come from the protocol.
  A .25-second shutdown/bookkeeping reserve stops earlier than a ceiling; it does
  not alter a scientific threshold. Both measured and conservatively charged CPU
  are recorded. Exhausted aggregate allowance stops before another attempt.
- `pilot_diagnostics.py`: physical native GH61 likelihood and analytic scores for
  1PL/2PL/GRM/PCM/GPCM, with independent finite-difference tests; dedicated RSM
  retains its existing global-step likelihood. Missing/invalid information, active
  bounds, invalid df/LR, failed derivative checks, mapping errors and failed KKT
  refuse pilot p-values. Stable binary/GRM tails are evaluated without clipping.
- `pilot_summary.py`: conservative attempted-denominator rates, separate refusal
  and bound counts, exact Clopper–Pearson intervals, per-replication familywise
  events and bias separated by fit specification/parameter. It never treats
  unattempted replications as refusals, pools dependent contrasts as binomial
  draws, or promotes inference. R comparisons remain NOT EXECUTED in Phase B.

## Resume and evidence

Every attempt is reserved and fsynced before launch. Its seed entropy, immutable
task, synthetic response/latent NPZ, stdout/stderr, partial fit diagnostics, final
result/exception and resource accounting are retained. Artifact files use exclusive
creation. A missing terminal record becomes an additive INTERRUPTED result with
the full CPU reservation charged conservatively; its seed is never tried again.
An invalid chain, torn record, changed source/runtime context or unledgered existing
directory stops execution without deleting or rewriting evidence.

An immutable workspace campaign registry also binds the protocol/manifest to one
output directory. Changing the output path cannot silently restart seeds or obtain
a second aggregate CPU allowance. The registry is not created by imports or tests
against the real workspace; test registries live only in temporary toy directories.

The main ledger accounts all reserved/terminal attempts, including externally
reserved R tasks if added later. Phase C/D execution is not implemented or enabled
by this Phase-B runner. R tasks must use the same budget ledger, not an independent
60-hour allowance. Source changes require an explicit reviewed resume strategy;
the current implementation refuses silent context migration.

Pairwise fits preserve their pair-specific estimands. Bias is currently reported
only for finite feasible converged omnibus fits on the registered reference metric;
pairwise bias is explicitly unavailable rather than borrowed from a different
fixed-slope reference metric. All raw fit diagnostics remain in the artifacts.

## Verification only

`python -m pytest -q tests/test_joint_pilot_infrastructure.py` uses tiny deterministic
arrays, injected fake RNG/jobs and short non-scientific Windows CPU-loop tests.
It does not run the scientific pilot. Linux CI runs the deterministic/fake-backend
tests and skips only the two Windows-native process-tree smoke tests.

Scientific execution must wait for the infrastructure's own exact-SHA CI. No
confirmation campaign, new PR, merge or automatic inference release is enabled.

## Commit-only handoff when the managed session cannot write .git

Run in normal PowerShell from the repository. These commands do not execute a
pilot. Review that no unrelated files were already staged before each commit.

```powershell
git -c core.autocrlf=false add -- validation/python_mirt_dif_joint/pilot_runner.py validation/python_mirt_dif_joint/pilot_runtime.py validation/python_mirt_dif_joint/pilot_diagnostics.py validation/python_mirt_dif_joint/pilot_summary.py validation/python_mirt_dif_joint/PILOT_INFRASTRUCTURE.md
git diff --cached --check
git diff --cached --stat
git commit -m "Add fail-closed joint DIF pilot infrastructure"
git -c core.autocrlf=false add -- tests/test_joint_pilot_infrastructure.py tests/test_joint_ci_selection.py tests/pr_suite.txt .github/workflows/python-mirt-dif-joint-reference.yml
git diff --cached --check
git diff --cached --stat
git commit -m "Test pilot budgets resume and inference withholding in PR CI"
git push origin research/dif-joint-multigroup
git rev-parse HEAD
git ls-remote origin refs/heads/research/dif-joint-multigroup
```

Wait for required checks on the final exact SHA. The intermediate code-only commit
cannot pass execution preflight without the committed infrastructure test and its
CI selection. Do not start a scientific draw as part of this handoff.
