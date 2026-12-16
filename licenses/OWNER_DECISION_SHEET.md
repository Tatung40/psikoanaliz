# Owner decision sheet (PR #299). Nothing is decided by this audit.
| ID | Decision | Options | Evidence |
|---|---|---|---|
| D7 / D4 | **EXECUTED under the owner directive of 2026-12-15 (confirm at review).** Licence patch applied | apply `licenses/proposed_changes.gpl-3.0-or-later.patch` after legal review (GPLv3 LICENSE; README states own code GPL-3.0-or-later, combined work GPL-3.0-only, prior MIT grants kept; SPDX and attribution headers on 3 adapted files) / reject / replace the adapted code by a validated clean-room route | GPL_LICENSING_PROPOSAL.md, GROK_AUDIT_RECONCILIATION.md #1-2 |
| D8 | LSAT6 derived files (public) | keep / remove from the tip with a sealed copy and hashes / history rewrite (not done here) | LSAT6_RIGHTS.md |
| D10 | Source route before conveying the image | ship sources / 3-year written offer (template ready) / equivalent download access. Must cover GPL-2-only R packages and the GCC runtime libraries; obtain the GCC version from numpy/scipy build records | DISTRIBUTION_NOTICE.md, container_source_manifest.csv |
| D11 | **EXECUTED: technical approval** for each of the 7, with conditions (licenses/policy.json `approved`). Legal clearance is NOT given | RECORDED_EXCEPTIONS_VERIFICATION.md |
| D12 | Nondeterministic `production-contract` benchmark | keep as gate / re-run / redesign | LICENSE_COMPLIANCE_REPORT.md |
| D13 | **EXECUTED:** bilingual in-app page added. In-app notices for the hosted deployment (elkjs EPL §3.2, Streamlit NOTICES, FTL credit) | add a "Licences" link or page in the UI / rely on the public repository | DISTRIBUTION_NOTICE.md |

**Legal review:**
- whether the kequate- and mirt-based code are derivative works (the equate code is a literal adaptation);
- rights in the LSAT6 summary statistics;
- whether GPL-2-only and GPL-3 R packages can share one process;
- the earlier items L1-L6.

## Remaining after round 7
- **D8 (blocker for the GitHub channel only):** LSAT6 derived files are public and their rights are unverified. They cannot be removed without breaking a regression test (tests/test_phase2_browser_data.py) or rewriting history. Options: make the repository private, accept the residual risk, or remove them from the tip and amend that test.
- **D10 (blocker for Docker conveyance):** assemble sources or sign the written offer. GPL-2-only R packages and the GCC runtime are included; the GCC version must come from the numpy/scipy build records.
- **D12:** performance benchmark gate; plus the hardware-gated `historical`/`d4` jobs, which need an AVX-512 runner.
- **Confirm at review:** executed decisions D4/D7, D11 and D13.

## Round 8 (owner directive 2026-12-15 12:03 +03)
- **D8: RESOLVED.** LSAT6 is withdrawn from the tree; the exact blobs are hash-bound in history and the regression assertions are unchanged.
- **D10: EXECUTED.** Corresponding source was assembled and verified for every Debian, CRAN and PyPI component of image sha256:c0b2c0c8… (run 49504036758).
- **D10: remaining BLOCKER.** The exact source release of the GCC runtimes grafted into the numpy/scipy wheels cannot be verified, so **Docker conveyance stays blocked**. Unblock by obtaining the numpy/scipy build provenance that names the exact GCC release, or by switching to verifiable builds with re-validation.

## Round 9
- **D10: RESOLVED.** The GCC runtimes were binary-matched to exact RPMs, and their source RPMs are in the archive. The corresponding source is complete for image sha256:567e282e… (run 49516977181). Docker may be conveyed together with that archive.
