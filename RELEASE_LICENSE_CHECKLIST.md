# License and provenance release gate
Proposed mandatory review for future package, source archive, container, downloadable analysis ZIP and hosted deployment updates. Do not mark completed without evidence.

- [ ] Identify artifact, immutable commit, build/image digest, distribution channel and recipients (hosted-only vs copy conveyed).
- [ ] Resolve exact Python and R direct/transitive versions, OS and bundled native/JS/Rust dependencies; generate SPDX or CycloneDX SBOM and retain hashes.
- [ ] Collect exact license files, copyright notices, NOTICE files, modifications and source URLs for every redistributed component; distinguish test-only packages.
- [ ] Review GPL/AGPL/other reciprocal obligations and deliver corresponding source using a license-compliant method when required.
- [ ] Determine ownership of project code and contributor/institutional rights; approve scoped project license without altering third-party rights or prior grants.
- [ ] Complete file-level provenance review, including AI-assisted code, patches, dataset licenses, figures, fonts and assets.
- [ ] Include approved license, notices and citation instructions in all relevant source/ZIP/package/container artifacts; inspect a real generated artifact.
- [ ] Add actual engine/version and preferred software/method citations to relevant documentation and reports.
- [ ] Run license inventory CI against approved allowlist and fail on unresolved additions; require legal review for copyleft/unknown terms rather than automatic approval.
- [ ] Record owner approval, legal review (where needed), artifact evidence and remaining restrictions.

No scientific acceptance threshold, model or archived evidence may be changed merely to satisfy a license gate. No automatic release or merge.
