# Initial license compliance review
Date: 2026-12-15. Reviewed main 8d12ff5271dcd248951933308128af29fb05dc7d. Scope: selected repository files, declared dependencies, exact upstream metadata for key engines, and distribution design. No full source clone, installed dependency graph, deployed image inventory, similarity scan or legal opinion was available. No infringement finding or complete compliance conclusion is asserted.

| ID | Priority | Evidence | Required action / status |
|---|---|---|---|
| L01 | High | Verified (2026-12-15): pingouin 0.6.1 is GPL-3.0 and is imported in core/rater_reliability.py and core/ctt_dual_engine.py; krippendorff 0.9.0 is GPL-3.0-or-later and is imported in core/rater_reliability.py | LEGAL REVIEW REQUIRED: establish actual combined distribution and license compatibility; do not remove validated estimators or change thresholds |
| L02 | High | Dockerfile installs R, TAM, R mirt and native libraries | UNKNOWN: identify every image distributed to recipients, image digest, installed packages, full notices and corresponding-source obligations; a hosted service is distinct from conveying an image |
| L03 | Medium | core/reproducible.py bundles project sources without a central notice | REMEDIATION REQUIRED: include approved scoped license, applicable upstream notices, citations and provenance; inventory each included file |
| L04 | Medium | README declares MIT; root LICENSE absent | OWNER REVIEW REQUIRED: confirm rights and scope, institutional/contributor rights if applicable, and final license; do not revoke existing grants or relabel third-party code |
| L05 | Medium | Existing references distributed across modules | PARTIAL REMEDIATION: central credits and preserved upstream notices added; exact release artifacts and complete citations pending |
| L06 | Medium | AI-assisted implementations, audit patches, datasets, assets and history not fully audited | UNKNOWN: complete file-level provenance and rights review |
| L07 | High | Floating dependency ranges and unrecorded transitive/runtime components | PARTIALLY RESOLVED for Python: resolved 70-package inventory, CycloneDX SBOM and fail-closed CI (`tools/license_inventory.py`, `.github/workflows/license-compliance.yml`). Still open: R packages and their dependencies, OS/native libraries, the Streamlit/JS frontend bundle and Rust crates inside wheels, captured per released artifact |
| L08 | Medium | Offline reproducibility ZIP (`core/reproducible.py`) conveys project sources | RESOLVED: the ZIP now carries COPYRIGHT_NOTICE.md, THIRD_PARTY_LICENSES.md, REFERENCES.md, CITATION.cff and licenses/upstream. A project LICENSE is added automatically once the owner commits one |
| L09 | Medium | The Dockerfile does not install lme4, although scripts/gtheory_reml.R requires lme4 2.1-0 | OPERATIONAL: fix before an image is offered; once it is installed, the image redistributes lme4 (GPL >= 2) |

## GPL obligations by use mode (an engineering summary, not legal advice)
These summaries rest on the license texts and the FSF GPL FAQ. They are not legal conclusions; see the matters for legal review.

| Mode | pingouin / krippendorff (GPL-3) | R mirt (GPL≥3), TAM and lme4 (GPL≥2) |
|---|---|---|
| Hosted web service only (no copy conveyed) | GPLv3 source obligations are triggered by conveying copies; remote interaction alone is not conveying under GPLv3 (that is AGPL's §13). Notices are still good practice. | Same |
| Public source repository (no third-party code vendored) | The repository does not contain their code. Whether project modules that `import` them form a single combined work is a contested question; the FSF treats in-process linking or import as combination. Distributing the project's own files under a GPL-3.0-compatible license avoids the conflict. | The R scripts call the package APIs through library(); the same FSF position applies to those scripts. The Python side talks to R through a separate Rscript process, which the FSF treats as relevant evidence of separate programs, though not as a categorical exemption. |
| Downloadable reproducibility ZIP | It contains project sources, not the libraries. The same combination question applies to the bundled modules that import them. Notices are now included. | Same |
| Container image distributed to others | The image conveys the GPL packages themselves. This requires the license texts, the preserved notices, and complete corresponding source (or a written offer, or equivalent access under GPLv3 §6) for every GPL component, including R, the R packages and the OS packages. | Same; TAM/mirt are currently installed from CRAN source at build time, but those sources are not retained in or alongside the image |

Release policy proposal (owner review)
Do not publish new packages or downloadable container distributions until L01/L02/L04/L07 are resolved for that artifact and appropriate source/notice delivery is in place. Review current downloads promptly. Ordinary GPL does not automatically impose a network-use source requirement; AGPL or other terms may differ. MIT and GPL-compatible licenses may coexist, but combined work distribution must satisfy applicable copyleft obligations. Separate processes are relevant, not a categorical exemption. Preserve prior permissions; avoid destructive history rewrites or unverified accusations.

Recommended choices for review:
- Lowest-conflict arrangement: license the project's own code under GPL-3.0-or-later. That is compatible with every copyleft dependency found (GPL-3.0 Pingouin, GPL-3.0-or-later krippendorff, GPL≥3 mirt, GPL≥2 TAM/lme4) and with the permissive ones. Already-granted MIT permissions for previously published versions cannot be withdrawn and must be respected.
- Keeping MIT for the project files is also possible, but combined distributions must then still meet GPL-3.0 terms, and the combination question for in-process imports remains open.
- Alternatively, replace Pingouin and krippendorff with independently validated permissive implementations under a prospective scientific protocol, without changing any thresholds. Final decision requires owner and qualified legal review. See https://www.gnu.org/licenses/gpl-faq.html and https://www.gnu.org/licenses/gpl-3.0.html.

See RELEASE_LICENSE_CHECKLIST.md for concrete acceptance gates. This is documentation-only remediation; no estimator, data, historical evidence or original699 status changes.
