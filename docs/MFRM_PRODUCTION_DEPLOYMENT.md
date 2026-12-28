# MFRM production deployment

The existing deployment described in README is **Streamlit Community Cloud**. It does **not** execute Dockerfiles. This repository therefore cannot claim the R-backed MFRM works on that existing deployment merely because CI passes.

For a container-capable host, build the included Dockerfile, which installs R and the exact validated TAM 4.3-25 version and fails the build if the engine is unavailable:

```sh
docker build -t psikoanaliz-mfrm .
docker run --rm -p 8501:8501 psikoanaliz-mfrm
```

After starting, open the MFRM page and run a shipped 3-facet fixture, verifying analysis and DOCX download. A real deployment smoke test remains **NOT VERIFIED** until a host runs the image and tests this end-to-end.

This is a deployment *alternative*, not an automatic migration of the existing Streamlit Community Cloud app. The image build may be resource intensive because TAM dependencies compile from source. Before switching hosting, confirm resource limits, security, startup time and ongoing cost. Do not claim readiness or merge based on this file alone.

## Streamlit Community Cloud feasibility (checked 2026-11-09)

- Community Cloud installs system software only through `packages.txt`, which holds apt package names.
  [Streamlit docs: App dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
  describes no build hook or custom install command. Users report a Debian trixie base, and an apt outage in
  September 2026 that blocked every `packages.txt` app until a fix shipped
  ([forum](https://discuss.streamlit.io/t/apt-get-fails-on-community-cloud-bullseye-security-release-file-expired-all-apps-with-packages-txt/122420)).
- Debian has no `r-cran-tam` package; the only near match found was `r-cran-tm`. apt cannot provide the validated
  TAM 4.3-25. Installing `r-base` without TAM would still fail `core.mfrm.engine_available()`, so no `packages.txt` was added.
- Compiling TAM and CDM from source while the app starts would be unpinned, slow and impossible to verify from CI, so it
  was not done.
- **Result:** on Community Cloud the MFRM page loads and validates data. The run button stays visible but disabled, with a
  Turkish explanation. No estimate is produced and no alternative estimator is used.
- **Working path:** use the `Dockerfile` image, which builds TAM 4.3-25 and fails if `engine_available()` is false, or any
  host with R and TAM 4.3-25 installed. Live hosting status: **NOT VERIFIED.**

## Server-side provisioning on Community Cloud (2026-12-28)

This section supersedes the feasibility result above, which is kept as a record.

- **Control.** `scripts/r_runtime.lock.json` fixes lme4 2.1-0, TAM 4.3-25 and their CRAN dependencies by version and
  SHA-256 checksum, with the same versions as the container image. Only a change merged into the repository alters it.
  R itself and its recommended packages come from the Debian release through `packages.txt`.
- **Start.** On Community Cloud (`/mount/src`) the server starts `r_runtime.py` once, as a separate low-priority
  process, when it finds that the locked packages are missing. Pages show the state only. Visitors cannot start, choose
  or change an installation.
- **Acceptance.** A package group is used only after every checksum and version matches and the unchanged production
  bridge has analysed its fixture. Until then the analyses refuse, without a substitute estimator.
- **Persistence.** The packages stay on the host's disk across in-place updates and process restarts. A rebuilt host
  starts with an empty disk and provisions the same versions again. An interrupted or damaged build is discarded.
  After three failed attempts, at least 15 minutes apart, the server stops trying; a rebuild or a corrected lock file
  starts afresh.
- **Administrator.** On another host run `python r_runtime.py` under the service account. The environment variable
  `PSIKOANALIZ_R_RUNTIME` enables (`1`) or disables (`0`) automatic provisioning. The log is
  `~/.local/share/psikoanaliz-r/install.log`.
- **Verification.** `.github/workflows/mfrm-free-tam-trial.yml` repeats the host's steps on Debian trixie as an
  unprivileged user, kills the first build, and checks the recovered engines against the independent mfrmr reference.
