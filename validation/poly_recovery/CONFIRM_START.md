# Admission decision

Commit fa4a1c2. Admit **only masked GRM, index 2**, 5000 cold datasets.
Pilot CPU .43203125 s per dataset including reporting and decision.
Prediction 3360.234375 CPU-s including reserve. Cap this process at
3390 CPU-s under the original supervisor and 3900 total. Stage 1 passed
20/20, parity and point replay passed. Block 1 is the eight slopes,
block 2 the 24 thresholds, in parameter-table order. Apply all limits
of PROTOCOL.md separately. No interim inspection of hit rates.
Any interrupted campaign is incomplete. No runtime CI change.

Masked GPCM passed 20/20 but predicts 9055.546875 s. Additional J10
GRM requires 3752.8125 s, exceeding remaining budget at admission.
Retain these numerical checks only. No other admissions.
