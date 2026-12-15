# Initial license compliance review
Date: 2026-12-15. Reviewed main 8d12ff5271dcd248951933308128af29fb05dc7d. Scope: selected repository files, declared dependencies, exact upstream metadata for key engines, and distribution design. No full source clone, installed dependency graph, deployed image inventory, similarity scan or legal opinion was available. No infringement finding or complete compliance conclusion is asserted.

| ID | Priority | Evidence | Required action / status |
|---|---|---|---|
| L01 | High | core/rater_reliability.py imports GPL-family krippendorff; Pingouin license also requires exact verification | LEGAL REVIEW REQUIRED: establish actual combined distribution and license compatibility; do not remove validated estimators or change thresholds |
| L02 | High | Dockerfile installs R, TAM, R mirt and native libraries | UNKNOWN: identify every image distributed to recipients, image digest, installed packages, full notices and corresponding-source obligations; a hosted service is distinct from conveying an image |
| L03 | Medium | core/reproducible.py bundles project sources without a central notice | REMEDIATION REQUIRED: include approved scoped license, applicable upstream notices, citations and provenance; inventory each included file |
| L04 | Medium | README declares MIT; root LICENSE absent | OWNER REVIEW REQUIRED: confirm rights and scope, institutional/contributor rights if applicable, and final license; do not revoke existing grants or relabel third-party code |
| L05 | Medium | Existing references distributed across modules | PARTIAL REMEDIATION: central credits and preserved upstream notices added; exact release artifacts and complete citations pending |
| L06 | Medium | AI-assisted implementations, audit patches, datasets, assets and history not fully audited | UNKNOWN: complete file-level provenance and rights review |
| L07 | High | Floating dependency ranges and unrecorded transitive/runtime components | REMEDIATION REQUIRED: release-specific SBOM and actual license texts, including frontend/native/OS packages |

## Release policy proposal (owner review)
Do not publish new packages or downloadable container distributions until L01/L02/L04/L07 are resolved for that artifact and appropriate source/notice delivery is in place. Review current downloads promptly. Ordinary GPL does not automatically impose a network-use source requirement; AGPL or other terms may differ. MIT and GPL-compatible licenses may coexist, but combined work distribution must satisfy applicable copyleft obligations. Separate processes are relevant, not a categorical exemption. Preserve prior permissions; avoid destructive history rewrites or unverified accusations.

Recommended choices for review: MIT for independently owned separable original code, with exact third-party terms preserved; GPLv3-compatible distribution terms for any combined work that requires them; alternatively independently validated permissive replacements after a prospective scientific protocol. Final decision requires owner and qualified legal review. See https://www.gnu.org/licenses/gpl-faq.html and https://www.gnu.org/licenses/gpl-3.0.html.

See RELEASE_LICENSE_CHECKLIST.md for concrete acceptance gates. This is documentation-only remediation; no estimator, data, historical evidence or original699 status changes.
