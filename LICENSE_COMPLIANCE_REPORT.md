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
| L07 | High | Floating dependency ranges and unrecorded transitive/runtime components | RESOLVED for Python: a 70-package inventory evaluated with strict SPDX expressions (wheel License-Expression, strict-SPDX License fields, or manual determinations pinned to the version and the licence-file SHA-256; bundled `License:` lines are included), a CycloneDX SBOM, and fail-closed CI. Rust: python mirt's embedded SBOM has 34 crates, all permissive. Container OS/R: the `container-inventory` CI job and `tools/container_inventory.sh` produce it per image digest; no image has been inventoried yet. Frontend: the Streamlit wheel ships no third-party notices (open) |
| L08 | Medium | Offline reproducibility ZIP (`core/reproducible.py`) conveys project sources | RESOLVED: the ZIP now carries COPYRIGHT_NOTICE.md, THIRD_PARTY_LICENSES.md, REFERENCES.md, CITATION.cff and licenses/upstream. A project LICENSE is added automatically once the owner commits one |
| L10 | High | `core/equating_ctt.py` says it is ported from R equate 2.0.9 (GPL-3); `core/equating_kernel.py` says it is ported from R kequate 1.6.4 (GPL-2 \| GPL-3); licences verified from the cran mirror DESCRIPTION files. Trace (licenses/EQUATING_PORT_PROVENANCE.md): `equip_freq`/`circle_arc` are line-level translations of equate `equip`/`circlearc` (code adaptation); the kernel module is a declared port, not yet excluded as an adaptation | OWNER/LEGAL DECISION (OWNER_LICENSE_DECISIONS.md D4); code unchanged |
| L11 | Medium | Strict SPDX evaluation found more non-permissive terms bundled in wheels: the GCC runtime (GPL-3.0-or-later WITH GCC-exception-3.1) in numpy/scipy, libquadmath (LGPL-2.1-or-later) in scipy, font and other licences in matplotlib, ZPL-2.1 and one unidentified BSD-style text in pyarrow | RECORDED, not approved; `--release` fails until the owner approves them |
| L12 | Medium | File-level provenance (`licenses/provenance_register.csv`, 3711 files from full history): 892 AI-assisted (commit metadata), 495 datasets/assets with unverified rights, 4 upstream patches (R base `src/appl/lbfgsb.c`), 17 third-party indicators | INVENTORIED; rights decisions open (D5, D6). Squash merges can hide AI trailers, so absence of a marker proves nothing |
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

## Round 3 additions (053ff47 →)
- **L13 Streamlit frontend notices.** The Streamlit 1.68.0 wheel ships no third-party notices. The upstream `NOTICES` file (tag 1.68.0, commit 0dfc24a6, 430 entries) is now kept verbatim, together with its LICENSE and font licences, in `licenses/third_party/streamlit-1.68.0/`. It includes elkjs (EPL-2.0, with GPL-3.0-or-later as secondary licence) and jszip (MIT OR GPL-3.0-or-later), each with a permissive option available. Those notices must be distributed with any conveyed image.
- **L14 Data provenance.** `tools/data_provenance.py` writes `licenses/data_provenance.csv` (sha256, first commit, evidence) for the 495 rights-unverified files:

  | Tier | Files | Evidence |
  |---|---|---|
  | GENERATED | 133 | file-level generator evidence |
  | GENERATED-GROUP | 151 | a seeded or simulating script writes into the directory |
  | EXTERNAL-NAMED | 3 | LSAT6 data; rights need confirmation |
  | UNRESOLVED | 208 | first-commit subject recorded; no provenance was inferred |

  The tiers are evidence, not rights clearance.
- **L15 GPL proposal.** A scoped proposal is in `licenses/GPL_LICENSING_PROPOSAL.md`. It is not applied and needs owner and legal approval.

## Round 4 (74a41de →)
- **L14 resolved:** 0 of 495 records remain UNRESOLVED.

  | Tier | Files |
  |---|---|
  | GENERATED | 133 |
  | GENERATED-GROUP | 151 |
  | COMMIT-GENERATOR | 97 |
  | PATTERN-GENERATOR | 49 |
  | CURATED-VERIFIED (exact writer lines, historical writers included) | 48 |
  | CURATED-DOCUMENTED (protocol hash or report only; writer not retained) | 15 |
  | EXTERNAL-NAMED (LSAT6 aggregates) | 2 |

  `poly_ordinal.csv` was corrected from external to simulated. The automatic tiers are heuristic evidence; the curated tiers cite lines (`licenses/data_provenance_curated.json`).
- **L16 LSAT6:** redistribution rights cannot be verified (`licenses/LSAT6_RIGHTS.md`). The four derived files are excluded from the container build context and from `git archive`, and kept in the repository (`licenses/public_distribution_exclusions.txt`, test `tests/test_public_distribution_exclusions.py`).
- **L10 refined:**
  - equate-derived functions: literal adaptation.
  - kequate-derived module: non-literal adaptation (function-level table in `licenses/EQUATING_PORT_PROVENANCE.md`).
  - Exact headers are prepared in `licenses/proposed_headers/` and not applied.
- **L17 exceptions:** each of the 7 is verified in `licenses/RECORDED_EXCEPTIONS_VERIFICATION.md`.
  - certifi: wording corrected (certifi itself ships a modified ca-bundle).
  - pyarrow: the "unidentified" BSD text is protobuf's BSD-3-Clause.
  - matplotlib: the FreeType FTL option and the Yorick notice are recorded.
  - None is approved.
- **L18 container:** inventory verified (hash-matched); components are fully identified and no sources are assembled yet (SOURCE_DISTRIBUTION_PLAN.md).
- **L19 owner confirmation needed:**
  - `core/irt_itemfit.py` says it is "Based on the separately supplied reference implementation". The origin is not in the repository.
  - `validation/performance/batched_4pl_candidate.py` was adapted from an archived ChatGPT prototype (AI-assisted).
  - Neither origin is inferred here.

## Round 5 (f7f41db →)
- **Pingouin and krippendorff:** verbatim licence texts added to licenses/upstream, with authors, URLs, Thomas Grill's credit and a note that the corresponding source is complete (pure-Python wheels). COPYRIGHT_NOTICE.md updated. The ZIP export bundles licenses/upstream.
- **D9 resolved:** core/irt_itemfit.py is adapted from mirt 1.48 (GPL ≥3) via an AI-written prototype (licenses/IRT_ITEMFIT_PROVENANCE.md). Its attribution header is in the D7 patch.
- **Distribution notice** prepared: licenses/DISTRIBUTION_NOTICE.md, covering GPL-3.0 terms for a combined conveyance, the required notices, the corresponding-source options and a written-offer template.
- **CI:** `production-contract` (map3pl-production.yml) runs because this PR touches core/reproducible.py. Its benchmark assertion `current_median < baseline_median` compares wall-clock times on a shared runner.
  - It passed at 053ff47 and failed at 74a41de and f7f41db, which changed no timed code (the univariate kernels are untouched).
  - The bitwise-equality assertions in the same test passed.
  - This is runner timing variance, not a defect introduced here. The threshold is not relaxed.
- **CI final (ade916b):** 23 checks pass and 4 are skipped by design. The one failure is `production-contract`, whose wall-clock benchmark assertion is non-deterministic. Over 12 runs on this branch it passed 5 times and failed 7, with alternating results on commits that did not touch the timed code: 6347c1c passed while 14a02b7 failed, and f7f41db passed on attempt 3. The bitwise assertions passed on every run. Changing the benchmark (repeats or criterion) would alter a validation contract, so it is left as an owner decision (D12).

## Round 6
Reconciled with the independent audit: licenses/GROK_AUDIT_RECONCILIATION.md. Decisions: licenses/OWNER_DECISION_SHEET.md.

## Round 7 (owner directive 2026-12-15 10:49 +03)
- **Licensing:** verbatim GPLv3 LICENSE, README, SPDX and attribution headers on 5 files, REUSE.toml.
  - Comment-only changes to pinned engine sources are bound to their certified evidence through documented exact reversals: `equating_ctt.py` → blob cb7df16a; `reproducible.py` notice block → D4 pin. The GA, 4PL and D4 source checks pass.
- **Dependency decisions:** technical approval for each of the 7 recorded licences, with conditions and an approver/date/reference record (licenses/policy.json). Legal clearance is NOT given. The `--release` gate passes and runs in CI.
- **Hosted app:** bilingual page "13. Lisanslar ve Akademik Atıflar" (tests/test_licenses_page.py); i18n audit COMPLETE.
- **CI at a7603fb:** 32 checks succeed, 4 are skipped by design, and 3 fail. None of the 3 is a licence, scientific or code regression:
  - `production-contract`: wall-clock benchmark (D12; current kernel median not consistently below baseline).
  - `historical`: hardware gate; it requires an AVX-512 SkylakeX runner and refuses PASS otherwise. The same gate passed on other branches when such a runner was assigned.
  - `d4`: aggregates `historical`.
  - A re-run did not change any of the three.

## Round 8
- **D8 resolved:** LSAT6 withdrawn from the tree (licenses/LSAT6_RIGHTS.md).
- **D10:** corresponding source verified complete except the wheel-bundled GCC runtimes (licenses/DISTRIBUTION_NOTICE.md). Docker conveyance is blocked on that one component.

## Round 9
- **D10 resolved:** exact GCC runtime sources identified by binary match and included; the Docker corresponding-source archive is complete (licenses/DISTRIBUTION_NOTICE.md).

## Round 10 (2026-12-28, main 3bc8f534)
- **Failed gate on main:** krippendorff 0.10.0 was published on 2026-12-28 05:47 UTC. `requirements.txt` accepted any version below 1.0, so CI resolved it and `--check` failed closed as designed.
  - Licence evidence (wheel and sdist verified against the PyPI sha256): GPL-3.0-or-later, as for 0.9.0. The licence did not change.
  - The release adds new code (bootstrap intervals, further metrics, result types) that has no numerical validation in this project. The reviewed version, the Docker lock and the source archive all use 0.9.0.
  - **Resolution:** `requirements.txt` pins krippendorff 0.9.0 and pingouin 0.6.1, the two GPL-3 engines that are imported in-process. No approval was added or changed. 0.10.0 needs its own review and an owner decision.
- **Reconciliation of the other reviewed dependencies:** the Docker lock had moved past the inventory of 2026-12-15 for 10 of 70 distributions: plotly 7.3.0, protobuf 7.37.1, Pygments 2.21.1, pyparsing 3.3.4, python-multipart 0.0.37, starlette 1.11.2, streamlit 1.69.0, urllib3 2.8.1, uvicorn 0.58.0 and XlsxWriter 3.3.7.
  - All 10 declare permissive licences. The 7 approved non-permissive packages have the approved versions.
  - Inventory, SBOM and resolved list were regenerated from an environment installed with `--require-hashes` from the lock: 63 allowed, 7 approved, 0 unknown.
  - Streamlit 1.69.0 changed its frontend notices. They are added in `licenses/third_party/streamlit-1.69.0/`, and the app page serves them.
- **Receipt binding:** the joint-DIF parity receipt records the hash of `requirements.txt` and an exact GitHub runner platform. It could not match a hosted or Docker runtime before this change, and it is not regenerated or edited here. Its absence only withholds output.
- **Container evidence:** the image now includes lme4 2.1-0 and five further R packages (minqa, rbibutils, RcppEigen, Rdpack, reformulas). Inventory (280 Debian, 105 R, 73 Python), source manifest (458 rows) and corresponding-source archive were rebuilt for commit 2252b846 without gaps. Details: `licenses/DISTRIBUTION_NOTICE.md`.
- **Verdict:** the technical licence gates pass. This is not legal clearance. Ownership, legal review and release approval remain with the owner.
