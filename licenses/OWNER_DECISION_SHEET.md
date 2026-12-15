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
