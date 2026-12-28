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
   - The Dockerfile does not install lme4. (Resolved: the image inventory of 2026-12-28 contains lme4 2.1-0, and its source is in the archive.)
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

## Container inventory, verified contents (round 4)
- **Run:** 49476411995 (workflow_dispatch). Job log copy: gzip+base64 decoded; sha256 `3e69065f…5d9b8b` matches the sha256 printed in the job, so the log copy is the job's file. Committed as `licenses/container_inventory.json`.
- **Image and base:** image id `sha256:c7dfbf22bd504dabd678fc04b5416da6351e07519fcc805e275292a495b42688`. Base `python@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1` (python:3.11-slim-bookworm). The same digest appears in the build log.
- **OS packages:** 280 Debian binary packages from 163 source packages. The R toolchain comes from Debian bookworm (R 4.2.2, 29 packages in `/usr/lib/R/library`: 14 base and 15 recommended).
- **R packages from CRAN** (`/usr/local/lib/R/site-library`): 70 packages. These include mirt 1.48 (GPL ≥3), TAM 4.3-25 (GPL ≥2), CDM 8.3-14, Deriv 4.2.0 (GPL ≥3), nloptr 2.2.1 (LGPL ≥3), Rcpp and RcppArmadillo (GPL ≥2). 45 R packages in total are under GPL or LGPL. **lme4 is absent**, so `scripts/gtheory_reml.R` is unsupported in the image.
- **Python packages:** 73, the 70 in `licenses/python_inventory.json` plus pip 24.0, setuptools 79.0.1 and wheel 0.46.3. No version differs from the CI inventory.
- **Corresponding-source completeness:** `licenses/container_source_manifest.csv` (452 rows) names every component with its version, licence or copyright reference and source location:
  - Debian: snapshot.debian.org by source package and version;
  - CRAN: `src/contrib` for current versions or `src/contrib/Archive/<pkg>/` for older ones;
  - PyPI: release files.

  **No source has been assembled yet.** Identification is complete; the sources are not. GPLv3 §6 / GPLv2 §3 obligations arise only when the image is conveyed (a registry push or a file given to third parties); hosted use alone does not trigger them. Before any conveyance the owner must do one of:
  - ship the sources alongside the image; or
  - give a written offer (GPLv2 §3(b) / GPLv3 §6(b)); or
  - for GPLv3 only, point to an equivalent copy on a server under §6(d), maintained for as long as needed. This does not discharge GPLv2-only components.
- **Limitations:**
  - The `copyright` column is the conventional dpkg path. Whether each file exists in the slim image was not checked file by file.
  - The R inventory shows licence fields, not the license files.
