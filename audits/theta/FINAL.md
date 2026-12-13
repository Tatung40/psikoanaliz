2026-12-13 · 09ea5d3 supplement. GitHub issues?state=all (includes PRs) returned []. v0.1.1 3f1591b and main 23f7d18 differ only in README. Python 3.12 JAX 0.8.1. From this evidence directory with a clean upstream clone at $repo run

```sh
git -C "$repo" checkout --detach 3f1591b
sed '/^for s in/,$d' final.py | PYTHONPATH="$repo/src" python
git -C "$repo" checkout --detach 23f7d18
git -C "$repo" apply --directory=src "$PWD/theta_corrections.diff"
PYTHONPATH="$repo/src" python final.py
```

See original.txt and final.txt. T3 fails both. L(2.5)>L(returned)>both limits proves a finite maximum exists and the returned one is inferior. Stationarity and tail checks cannot certify globality. Finite backtracking also gives no universal descent guarantee.

T1 symmetric mixed pair has information 1/(2s²) at zero. Patched SE caps at 10000 instead of 14142.14 because curvature floors at 1e−8. T2 explicit overrides and all-missing controls pass. ML NaNs on empty patterns are appropriate. These model wrapper controls use synthetic quadrature moments.

T4 archived negative variances are real. Patched singular all-missing information warns then raises. Injected indefinite block has eigenvalues −3,1 and inverse diagonal 1/3,1/3. Finite SEs survive despite invalid joint covariance. This tests guard logic only. Reject invalid information before inversion and distinguish posterior curvature. SEND original T1–T4. HOLD general patch endorsement.
