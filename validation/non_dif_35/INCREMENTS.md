# Before B and C only

No A rerun or replacement. The loose 3PL MAP and both 4PL MAP starts
reached the step limit in the archived implementation d28e8dd9. Taking
differences of independently rounded log probabilities can obscure the
sign of near-stationary steps. Use the exact logistic difference identity
in kernel.py prospectively for small predictor increments (absolute
increment at most .1 for evaluation only). This changes neither the
objective nor the acceptance test. Keep the original step limit, tolerances,
gates and seeds. B authorized separately for validation only.
