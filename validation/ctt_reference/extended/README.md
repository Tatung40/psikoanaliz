# Extended reliability reference

These scripts regenerate the R values archived in `validation/global_output_closure/MASTER_CTT_R_REFERENCE.json`. The archive was produced in
PR #202, but its generating scripts were not part of the main branch.

```
mkdir -p out
PYTHONPATH=. python validation/ctt_reference/extended/python_values.py out
Rscript validation/ctt_reference/extended/r_values.R out        # psych, lavaan, reliacoef, jsonlite
python validation/ctt_reference/extended/compare.py out         # exit 1 on any disagreement
```

Rerun on 2026-12-28 with psych 2.6.9, lavaan 0.7.4 and reliacoef 1.0.1: all 25 statistics agree within the archived tolerances, and no R value
differs from the archive by more than 2.4e-12. The archive used lavaan 0.7.3.

The comparison covers point values on two complete simulated data sets (6 polytomous and 10 binary items, 400 persons). It is a numerical check. It
does not validate confidence intervals, incomplete data, ordinal omega or multidimensional scales, and it changes no certification status.
