# Scoped configuration-source amendment impact
Original protected core/irt_multidim_general.py git blob: 8a506ce0650f4891ad7425f8e63f0035d6eeab99.
Current source git blob: 6a7c8d4a4d5a01a4b7dee14fe4493f0ada38e167. Both were read from GitHub; original OWNERSHIP.json is unchanged.

The entire byte suffix starting at Specification.unpack is unchanged. This covers physical parameter decoding, covariance and its derivatives, stable log probabilities, response probabilities/information, Objective construction/masses/evaluation, L-BFGS-B settings/convergence metadata and EAP. No production estimation/scoring kernel or scientific threshold is modified.

Only configuration changes: optional declared bound fields plus validation/refusal of invalid or unsupported bound regions. The original default boxes and all certified configurations keep their prior starts, bounds, probabilities and information exactly. New refusals at a fixed counterpart touching a free bound concern unsupported configurations, not an inherited numerical certificate. Widened joint-free c/u is rejected rather than pretending an unimplemented coupled constraint.

The baseline source is preserved verbatim in BASELINE_GENERAL.py.txt; tests verify its original blob, exact kernel-suffix equality, default numerical identities and the amendment checker's rejection of any unapproved digest. SOURCE_AMENDMENTS.json receives an explicit exact-digest, evidence-impact entry through the existing project mechanism; OWNERSHIP pins and all old source hashes are NOT rewritten. No check is skipped or weakened.

Evidence: prospective audit c0383c7f; actual cache-reconstruction run46718549571 (2 Python/0 R); cached-only final diagnostic run46729289616 (0 fits). Original numerical thresholds remain unchanged; no old evidence is silently declared current-source population validation. Scientific outputs retain their scoped/experimental restrictions. No new statistical fit is needed for this source-equivalence proof.

## Matching R configuration source
Original R reference git blob 5154074500f3a96d7fbf06cf7bcc533475c600b9; configured reference blob 13eafc53010e8bf0b530dcf25a1f5dd145fa2a13. The ONLY difference is optional cfg$c_bounds/cfg$u_bounds with the exact prior defaults. A test reverses those declarations/assignments and reproduces the ENTIRE baseline reference byte-for-byte; it then runs the complete existing protected-source/archive audit, not only the first source. No old pinned digest or checker changes. This exhausts the two changed protected paths identified by intersecting the PR diff with OWNERSHIP.json.
