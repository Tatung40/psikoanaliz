# catR report draft: weighted-likelihood estimation can have multiple roots

**To:** Cheng Hua <chuabest@gmail.com>  
**Subject:** `thetaEst(method="WL")`: multiple 4PL roots are returned as one scalar without a diagnostic

Dear catR maintainer,

Thank you for maintaining catR. I found a reproducible 4PL case in which the
Warm weighted-likelihood estimating equation has three sign-changing roots.
`thetaEst(..., method="WL")` returns an accurate scalar root, but the result
does not indicate that other roots exist. Changing the requested search
interval selects a different valid root.

Environment:

- R 4.3.3
- catR 3.17 from the CRAN source package
- Linux x86_64

Self-contained reproducer:

https://github.com/Tatung40/psikoanaliz/blob/main/validation/upstream_audit/catr_wle_multiroot_reproducer.R

Independent roots:

```text
-0.872758934736400
 0.377195150045959
 0.684835015953275
```

`thetaEst` results:

```text
range = c(-12, 12): -0.8727592820846930
range = c(-1, -0.7): -0.8727620184932993
range = c(0.3, 0.5): 0.3771884928884359
range = c(0.6, 0.8): 0.6848333486513550
```

The maximum absolute discrepancy from the corresponding independently
computed root is \(6.66\times10^{-6}\). Thus this is not a complaint about
numerical root accuracy; the concern is silent nonuniqueness.

Pinned execution evidence:

https://github.com/Tatung40/psikoanaliz/actions/runs/51352565464

Would you consider adding a nonunique/multiple-root diagnostic, documenting the
selection rule, or optionally exposing all detected roots? I do not assume that
one particular root is universally preferable.

Best regards,

Mehmet Taha Eser
