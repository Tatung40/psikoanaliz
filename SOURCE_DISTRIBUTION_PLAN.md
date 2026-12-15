# Corresponding-source plan for distributed artifacts (proposal; owner decision D3)

This plan applies only when copies are conveyed: container images, packages or installers. A hosted-only service is not covered (GPL, not AGPL).

1. **Inventory each image.** Run the `container-inventory` job (`.github/workflows/license-compliance.yml`, using `tools/container_inventory.sh`). It records:
   - every Debian package with its source package/version and `/usr/share/doc/<pkg>/copyright`;
   - every R package with its version and License field;
   - every Python distribution.

   Keep this record together with the image digest.
2. **Ship the notices.** The image already contains the repository notices through `COPY . .`.
   - Debian copyright files ship with the OS packages.
   - R packages are installed from CRAN source and keep their DESCRIPTION files. R itself ships its GPL texts in `R_HOME/share/licenses`.
3. **Keep the corresponding source for each released digest:**
   - Debian source packages (`apt-get source` for the recorded source versions, or snapshot.debian.org references);
   - the exact CRAN source tarballs (R, TAM 4.3-25, mirt 1.48, Deriv 4.2.0, jsonlite, nloptr, remotes, lme4 once installed, and all dependencies);
   - the Python sdists or wheels, together with the upstream sources of GPL components (pingouin, krippendorff) and of the bundled GCC runtime and libquadmath (via the numpy/scipy wheels' source references);
   - this repository at the image's commit.

   Publish these next to the image, or provide a written offer valid for at least three years (GPLv3 §6(b)).
4. **Fill the open gaps before distribution:**
   - The Dockerfile does not install lme4.
   - The Streamlit 1.68 wheel ships a minified frontend without third-party notices; obtain Streamlit's upstream NOTICES for the exact release.
   - The Rust crates in python mirt 1.2.0 are covered by its embedded SBOM: 34 crates, MIT OR Apache-2.0, plus BSD-2-Clause, Apache-2.0 WITH LLVM-exception and Unicode-3.0.

## Container inventory execution (round 3)
- Run: Actions run 49471322091 (workflow_dispatch, commit 053ff47). Both jobs succeeded on the ubuntu-26.04 runner.
- Image manifest list: sha256:aa573ef3b7ef1c999a74fb4f6ec968fdc7d66d370f52946c2be53cb3340bd81b.
- Artifact: `container-license-inventory`, 8537 bytes, digest sha256:a0869968aa33fb5787ad22f1bd512392a91fd050e4883feb682f7ae4b8025dcc.
- The artifact could not be downloaded into the audit sandbox because a network policy blocks it. Its contents have not been reviewed yet, and the owner must review them before any conveyance.
- The build log contains no lme4 installation. The `scripts/gtheory_reml.R` route (lme4) is therefore unavailable in the image as built, and no lme4 source obligation arises from this image.
- Corresponding source still to be provided for a conveyed image:
  - Debian source packages for the base image (`apt-get source` or snapshot.debian.org at the base image digest);
  - CRAN source tarballs for TAM 4.3-25, mirt 1.48, Deriv 4.2.0, nloptr, jsonlite and remotes;
  - Python sdists for the GPL distributions;
  - the Streamlit NOTICES file.
