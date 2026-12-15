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
