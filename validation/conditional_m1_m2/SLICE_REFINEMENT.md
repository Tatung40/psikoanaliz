# Prospective last-cell refinement

After the first Python slice run, the d=4,m=24,t=4.5 width was
0.01049204 (rounded). Keep the initial 4096-slice results in both languages.
Only for d=4,m=24 evaluate a second bound at both thresholds using the same
4096 center witnesses. Divide each interval into eight for mass integration,
without any additional projection per subinterval. Bound s^2+2sk by its
endpoint maximum. Replace the Frobenius-square upper bound for ||RP||op^2
by sqrt(trace((P R'R P)^2)), valid by summing squared nonnegative eigenvalues.
This changes only the rigorously bounding quadratic. Preserve all projection
directions, .01 criterion and failed initial widths. No further tuning.
Report both stages. Python can regenerate the same center proposals if they
were discarded, recording the extra CPU.