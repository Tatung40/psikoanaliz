# TAM report draft: fixed beta initialization

**To:** Alexander Robitzsch <robitzsch@leibniz-ipn.de>  
**Subject:** `tam.mml`: `beta.fixed` is not used for the initial E-step unless `beta.inits` is also supplied

Dear Professor Robitzsch,

Thank you for maintaining TAM. I found a small reproducible case in which a
fixed regression coefficient is returned correctly, but the first likelihood
evaluation depends on whether the same value is also supplied through
`beta.inits`.

The example has two binary items and eight persons. All item parameters, the
latent variance, and the regression coefficient are fixed; `maxiter=1`.
I compare:

1. `beta.fixed = 0.7`; and
2. `beta.fixed = 0.7` together with `beta.inits = 0.7`.

In both TAM 4.3-25 and 4.4-2, both calls return `beta = 0.7`, but the
reported deviances are:

```text
beta.fixed only:               23.3034981211829
beta.fixed plus beta.inits:    24.3360415195875
absolute difference:            1.03254339840454
```

The results are identical across the two tested TAM versions under R 4.6.1.

Minimal reproducer:

https://github.com/Tatung40/psikoanaliz/blob/b3bf70c210d8b303bc0b345a4fd3eca111418c7b/validation/upstream_audit/tam_beta_fixed_initialization_reproducer.R

Pinned execution evidence:

https://github.com/Tatung40/psikoanaliz/actions/runs/51374402210

My reading of the initialization path is that beta starts at zero when
`beta.inits` is absent, while `beta.fixed` is applied to the returned
coefficient state. I therefore interpret this narrowly as an initialization /
returned-state consistency issue, not as a general optimizer failure.

Would you consider initializing fixed beta entries from `beta.fixed`, or
documenting that matching `beta.inits` must also be supplied when the initial
E-step is expected to use the fixed value?

Best regards,

Mehmet Taha Eser
