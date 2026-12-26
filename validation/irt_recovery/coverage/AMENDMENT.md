# Amendment 1 to protocol 2: outcome-blind continuation

Dated 2026-12-26. Approved by the project owner before the coverage ledger was opened. Written and hashed before any continuation draw.

**Original protocol.** Its result is final and stays as recorded: **INCOMPLETE, no claim.** 4,825 of 5,000 sets ended before the 1,150 s cap. This amendment does not change that and does not make the original protocol pass.

**Known at this date.** Progress, CPU time and refusal reasons only. The 12 refusals are reps 422, 702, 1092, 1147, 1744, 1793, 3354, 3451, 3861, 4177, 4348 and 4623. Interval hits were packed by a script but never displayed, summarised or used.

**Why it was needed.** Other verification jobs ran alongside the campaign and raised the cost per set. The cause is unrelated to any outcome.

**Continuation.** Exactly the 175 planned sets that did not finish: rep = 0 mod 3 from 4896, 1 mod 3 from 4816, 2 mod 3 from 4766, each up to 4999. Same seed rule, population, mask, estimator, code hashes, event, blocks and gates as protocol 2. One process, ascending order, nothing else running. No replacement seed, retry, solver change or gate change. A refusal, error or missing result is uncovered for all 32 parameters.

**Supplemental cap.** 180 CPU-seconds: 90 for the 175 sets and 90 for the R check. If either cap is reached, the continuation is also incomplete, yields no claim, and is not extended again.

**Independent R.** The planned check on reps 0, 1250, 2500 and 3750 with the frozen script and tolerances, before evaluation. The four fits are regenerated from their seeds and must match the ledger.

**Evaluation.** Only after all 5,000 sets are terminal and the R check is done, once, with the frozen `analyse.py`, on the three original files plus the continuation file. All outcomes are reported, whatever they are.

**Standing.** A pass would be the result of the amended continuation, not of the original protocol. It covers this design, this solver and its limits only. Any new qualification needs an independent review by Codex of this amendment and its evidence. No status changes here.
