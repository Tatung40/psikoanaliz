# catR issue draft: weighted-likelihood estimation can have multiple roots

## Summary

For a finite 12-item 4PL example, the Warm weighted-likelihood estimating
equation has three sign-changing roots. `thetaEst(..., method="WL")` returns
one accurate scalar but does not report that other roots exist. Changing the
search interval selects a different root.

This is a request for an explicit nonuniqueness diagnostic or documented root
selection rule; it is not a claim that the returned numerical root is
inaccurate.

## Environment

- R 4.3.3
- catR 3.17 from the CRAN source archive
- Linux x86_64

## Reproducer

The self-contained script is:

https://github.com/Tatung40/psikoanaliz/blob/research/conditional-cone-catr-wle/validation/upstream_audit/catr_wle_multiroot_reproducer.R

It independently evaluates the physical 4PL Warm equation, enumerates all
sign-changing roots on ([-12,12]), and calls `thetaEst` on the full and
three isolating intervals.

## Result

Independent roots:

```
-0.872758934736400
 0.377195150045959
 0.684835015953275
```

`thetaEst` results:

```
range = c(-12, 12): -0.8727592820846930
range = c(-1, -0.7): -0.8727620184932993
range = c(0.3, 0.5): 0.3771884928884359
range = c(0.6, 0.8): 0.6848333486513550
```

The maximum absolute difference from the corresponding independently computed
root is (6.66\times10^{-6}). Thus the numerical roots agree; the concern is
silent nonuniqueness.

Pinned execution evidence:

https://github.com/Tatung40/psikoanaliz/actions/runs/51352565464

## Suggested behavior

Would you consider one of the following?

1. return or attach a multiple-root/nonunique status;
2. warn when more than one sign-changing root is detected in the requested
   interval;
3. document the root-selection rule and optionally expose all detected roots.

No particular root is proposed as universally preferable.
