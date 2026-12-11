# Guarded 4PL production checkpoint

Inherited PASS: source 3efc4edd1876a21ac908dc5039928aef67ac1943,
run48561954812, artifact16411469361 (ZIP SHA256
fb8efd8eb3e33973637901498fbf37af997da10b72aeb4f71387c0ad4b83cd38).
Both registered D4 fixtures matched all trajectories and full numeric outputs
bitwise. Four paired end-to-end speedups: 1.798479, 1.784786, 1.719848, 1.777199.
These are archived measurements, not new timings.

Production candidate integration:
- Exact same numerical function bodies in core/irt_4pl_batch.py.
- Single original public fit_mirt call with call/thread-local dispatch.
- Complete cold/default-prior 4PL MAP N3000/J12, GH61/max50000/tol1e-10 only.
- Linux x86_64/Python3.11/numpy2.2.6/scipy1.15.3/mirt1.2.0, pinned source
  identities/native RC signature, no -O, declared single-thread libraries only.
- Unsupported profile/ABI/source retains the original serial path. Once active,
  numerical invariant errors propagate; no hidden refit/retry.
- No new scientific admission. Independent R, stationarity, covariance,
  SE/CI withholding, missingness and all 699 IDs/statuses remain unchanged.

SOURCE_REVERSALS.json removes only the adapter hook and exact verifier bridges.
Historical source digests and evidence bytes remain untouched. The existing
MIRT archive view and global-fit production/standalone auditors use those exact
reversed bytes. SOURCE_AMENDMENTS.json records both byte-SHA256 and Git-blob
digest transitions. New code identities are bound in PRODUCTION_AMENDMENT.json.

CI reuses the original artifact, runs source/refusal/thread/replay tests and one
production call checked against the saved seed416 full-output hashes.
No D4 paired benchmark, synthetic prototype, R fit or Monte Carlo is repeated.
Generated screen inventory is regenerated and required to be unchanged.
Production integration and new-HEAD required CI: PENDING.
Local executor unavailable. Stop after push; no polling.
