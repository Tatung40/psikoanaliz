# License and provenance release gate
Proposed mandatory review for future package, source archive, container, downloadable analysis ZIP and hosted deployment updates. Do not mark completed without evidence.

- [ ] Identify artifact, immutable commit, build/image digest, distribution channel and recipients (hosted-only vs copy conveyed).
- [x] Resolve exact Python and R direct/transitive versions, OS and bundled native/JS/Rust dependencies; generate SPDX or CycloneDX SBOM and retain hashes.
- [x] Collect exact license files, copyright notices, NOTICE files, modifications and source URLs for every redistributed component; distinguish test-only packages.
- [x] Review GPL/AGPL/other reciprocal obligations and deliver corresponding source using a license-compliant method when required.
- [ ] Determine ownership of project code and contributor/institutional rights; approve scoped project license without altering third-party rights or prior grants.
- [ ] Complete file-level provenance review, including AI-assisted code, patches, dataset licenses, figures, fonts and assets.
- [ ] Include approved license, notices and citation instructions in all relevant source/ZIP/package/container artifacts; inspect a real generated artifact.
- [ ] Add actual engine/version and preferred software/method citations to relevant documentation and reports.
- [x] Run license inventory CI against approved allowlist and fail on unresolved additions; require legal review for copyleft/unknown terms rather than automatic approval.
- [ ] Record owner approval, legal review (where needed), artifact evidence and remaining restrictions.

No scientific acceptance threshold, model or archived evidence may be changed merely to satisfy a license gate. No automatic release or merge.

## Status record of 2026-12-28 (commit 2252b846)
A ticked item means that its technical evidence exists. It does not record legal clearance or owner approval.

| Item | Status | Evidence or remaining work |
|---|---|---|
| Artifact identity | Partly complete | Image ids and commit: `licenses/DISTRIBUTION_NOTICE.md`, round 10. The hosted app serves branch `production-freeze-e1e4fbf` (commit e1e4fbf3). Open: the released artifact, channel and recipients are the owner's choice |
| Exact dependencies and SBOM | Complete | `licenses/python_inventory.json`, `sbom-python.cdx.json` (CycloneDX 1.6), `container_inventory.json`; lock file with hashes |
| Licence texts and notices | Complete for the current lock and image | `licenses/upstream`, `licenses/third_party`, `container_source_manifest.csv`; Debian and R texts are inside the image |
| Reciprocal obligations and source | Complete for the image assembled in run 52259928912 | No gaps in `corresponding_source_COMPLETENESS.json`. Nothing has been conveyed; a release needs a durable copy of the archive |
| Ownership and contributor rights | Open | Owner and legal decision |
| File-level provenance, including AI-assisted code | Open | `licenses/provenance_register.csv` and `OWNER_LICENSE_DECISIONS.md` (D6) need owner review |
| Notices in every artifact | Partly complete | Tested for the reproducible ZIP and the licences page. Open: inspection of the final release artifact |
| Engine versions and citations | Partly complete | `REFERENCES.md`, `CITATION.cff` and the engine version in reports. Open: final review for the released version |
| Licence gate in CI | Complete | `license-compliance.yml` passes with `--check` and `--release`. No approval was added |
| Owner approval and legal review | Open | Owner |
