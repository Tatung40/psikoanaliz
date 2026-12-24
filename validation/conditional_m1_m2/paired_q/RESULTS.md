# Paired pilot feasibility at 41b97d51

Six registered law-1 datasets, N=1000/group, joint M3 omnibus only.
Retained 3-1 data and H0, five new dataset reservations and eleven
cold calls, eleven fit outputs, six terminal records. All twelve fits
converged, including the retained H0. Earlier stops remain recorded.
The retained H0 passed linked-data identity, feasibility, walls, both
physical KKT and observed information checks, continuous normal, U,
expected Fisher, studentization, solve/tail enclosure and independent R
checks in the supplemental record. No historical status change.

|model|U1 completed (97.5% exact interval)|H1 ready|H1 geometry completed|positive projected observed curvature|
|---|---|---|---|---|
|3PL|3/3 [.232079,1]|3/3|3/3|1/3|
|4PL|0/3 [0,.767921]|0/3|0/3|unreached|

Both complete in all three 3PL pairs, neither in all three 4PL pairs.
No discordant pair. H1 readiness is a different endpoint from U1.
All three 3PL H1 switches entered the projection branch. Projected
observed minima (native / common) in order were .024899/.024899,
-2.335634/-2.335634 and -.668926/-.668926. The last two fail observed
curvature for existing-gate eligibility. No H1 inference or adjustment.

All 4PL candidates were feasible but refused for computational walls.

|replicate|H0|H1|
|---|---|---|
|1|M1 a=5, M11 u=.5|same|
|2|M1 a=5 and g=.5, M4 and M11 a=5|M1 g=.5, M9 and M11 a=5|
|3|M1, M8 and F2 M7 a=5|same|

R checked identical-input first pairs per model through reached gates,
including both 4PL wall refusals. First completed 3PL slots were in
that pair. No 4PL completion. All new streams were independently replayed,
with the original replay record retained for 3-1. No independent refit.
The 4PL zero-success rule signals futility for this sentinel. No
generalization to size, power, superiority or certification.

|dataset|continuation worker CPU s|wall s|peak job memory bytes|
|---|---:|---:|---:|
|3-1|22.578125|46.891|345227264|
|4-1|381.703125|618.078|271450112|
|3-2|12.265625|33.782|257232896|
|4-2|28.15625|75.062|271712256|
|3-3|12.625|41.313|255881216|
|4-3|181.53125|334.610|272683008|

Worker sums 638.859375 CPU s, 1149.736 wall s. Prior debits 4000 CPU
and 1150 active wall seconds, including 650 seconds charged against
3-1. Launcher separately deducts its CPU when allocating jobs. Windows
peak job committed memory is a conservative resource diagnostic, not
a direct RSS measurement. No budget stop.

Executed research sources archived here for inspection. Requires the
isolated Windows scratch environment, parent M1/M2 sources, native
dependencies, exact pinned core modules and local retained files.
Do not rerun the consumed streams. Original ledgers and the new ledger
remain local. SHA-256 of paired_q/continuation.json
df27f6d3291b054bd5ec2ec084f786a916f864f2b7e76e24e39aad728e12c5bf
and paired_q/screen/attempts.jsonl
0177592e0b7dd33c168e9caaad4502f78aea336266598daa8cef631320268d20.
