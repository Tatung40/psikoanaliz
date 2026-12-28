# Distribution notice for conveyed copies (container image, source archives)
Status: this notice is prepared for distribution. The licence choice itself (D7) is not made here.

## Licensing of a combined distribution
- **Project code:** licensed as stated in LICENSE/README at the distributed commit. Earlier MIT grants remain valid for the versions and copies they were given for.
- **GPL code combined with it:**
  - pingouin 0.6.1 (GPL-3.0-only) and krippendorff 0.9.0 (GPL-3.0-or-later), imported in-process;
  - code adapted from R equate 2.0.9 (GPL-3), kequate 1.6.4 (GPL-2 | GPL-3) and mirt 1.48 (GPL ≥3);
  - see licenses/EQUATING_PORT_PROVENANCE.md and licenses/IRT_ITEMFIT_PROVENANCE.md.

  A conveyed combination of the Python application is therefore distributable only under **GPL-3.0-only** terms as a whole, because Pingouin and equate grant version 3 only. Project-original files may still carry GPL-3.0-or-later, but "or later" cannot be exercised for the combination while those components remain.
- **FreeType 2.14.3** (statically bundled in matplotlib ft2font): used under the **FTL** option. The FTL is GPLv3-compatible and requires only the credit below, with no source obligation. The earlier GPL-2.0-or-later election is withdrawn.
- **Streamlit frontend JavaScript** is transmitted to every browser, so it is conveyed even in a hosted deployment:
  - **elkjs 0.12.1** (shipped as `static/js/elk-*.js`) is EPL-2.0, with GPL-3.0-or-later designated as a Secondary License (Exhibit A in licenses/third_party/streamlit-1.69.0/NOTICES). Under EPL-2.0 §3.2, recipients must be told how to obtain the source: https://github.com/kieler/elkjs (tag 0.12.1).
  - jszip (MIT OR GPL-3.0-or-later) is not in the shipped 1.68.0 or 1.69.0 bundle (no match in static/); if it is ever present, MIT is elected.
- **GCC runtime:** libgfortran (GPL-3.0-or-later WITH GCC-exception-3.1) and libquadmath (LGPL-2.1-or-later) are shipped as library binaries in numpy.libs/scipy.libs. The exception covers programs combined with them, not the libraries themselves, so their source must be offered on conveyance (GPLv3 §6, LGPL-2.1 §6). The GCC version cannot be recovered from the stripped binaries (`readelf -p .comment` is empty) and must be taken from the numpy 2.4.6 / scipy 1.17.1 build records.
- **GPL-2-only R packages in the image:** minqa, mvtnorm, permute, rbibutils, sessioninfo, vegan (minqa and rbibutils were added with lme4; codetools: "GPL", any version). They are installed as separate, unmodified packages and run in the R subprocess, not linked to the GPL-3 Python application. For these, a GPLv3 §6(d) server alone is not enough; use GPLv2 §3(a) (source with the image), §3(b) (3-year written offer), or equivalent access to the source from the same place the image is downloaded.
- **Excluded** from the image (.dockerignore, which also excludes `.git`) and from `git archive`: files with unverified rights (licenses/public_distribution_exclusions.txt). They remain publicly visible in the GitHub repository and its history (see licenses/LSAT6_RIGHTS.md).
- **ZIP export:** ships all `core/*.py`, including the three GPL-adapted files, together with licenses/upstream/GPL-3.0.txt and ADAPTED_GPL_CODE.md (GPLv3 §4 and §5(a) notices). The files are in source form, so no further source offer is needed for them.

## Notices that must accompany every conveyed copy
These are all in the repository and copied into the image by `COPY . .`:
- LICENSE (once adopted), COPYRIGHT_NOTICE.md, THIRD_PARTY_LICENSES.md, REFERENCES.md, CITATION.cff;
- licenses/upstream/* (GeneralizIT, RaschPy, python-mirt, Pingouin, krippendorff);
- licenses/third_party/streamlit-1.69.0/ (NOTICES, LICENSE, fonts; the version in requirements-linux-py311.lock);
- the licence files inside the installed wheels, including pyarrow NOTICE.txt (Apache-2.0 §4(d)) and the numpy/scipy GCC runtime and libquadmath texts;
- Debian /usr/share/doc/*/copyright;
- R package licence fields and files in /usr/lib/R and /usr/local/lib/R/site-library.

FTL credit (FreeType 2.14.3, FTL.TXT §3): "Portions of this software are copyright © 2026 The FreeType Project (www.freetype.org). All rights reserved." The year is that of the VER-2-14-3 release commit c740f0fd (2026-03-22). Text: licenses/third_party/freetype-2.14.3/FTL.TXT.

Hosted deployment: the app UI should link to these notices and to the elkjs source (owner decision D13). Until then they are available only in the public repository.

## Corresponding source (GPLv2 §3 / GPLv3 §6; LGPL)
licenses/container_source_manifest.csv identifies all 458 components. Before conveying, choose one of:
- **(a)** ship the sources alongside the image; or
- **(b)** give the written offer below; or
- **(c)** for GPLv3 components only, use a §6(d) network server. This does not cover GPL-2.0-only components such as the R packages licensed GPL-2.

### Written offer (template; owner signs and fills in the bracketed fields)
> For at least three years from the date you received this image, and for as long as we offer spare parts or customer support for it, [Owner name, postal address, e-mail] will give anyone who has this offer, for a charge no more than the cost of physically performing the distribution, a complete machine-readable copy of the corresponding source code for every GPL/LGPL-licensed component in image [image digest], on a durable physical medium customarily used for software interchange, or by download from a network server at no charge.

## Channel requirements and readiness (round 7, adopted arrangement)
The GPLv3 LICENSE is in place. The project's own code is GPL-3.0-or-later; the combined work is GPL-3.0-only; earlier MIT grants are kept (README).

| Channel | Notices shipped | Source obligation | Status |
|---|---|---|---|
| **GitHub repository** (public) | LICENSE, REUSE.toml, SPDX headers, COPYRIGHT_NOTICE, THIRD_PARTY_LICENSES, licenses/** | Repository is the source | Ready. LSAT6 is withdrawn from the tree (D8); the exact blobs remain only in pre-existing history (no rewrite) |
| **Hosted app** (Streamlit) | In-app bilingual page "13. Lisanslar ve Akademik Atıflar": licence summary, FTL credit, elkjs source link, downloads of all notice files | Frontend JS is conveyed: elkjs source link given (EPL-2.0 §3.2); Python/R backend not conveyed | Ready (technical) |
| **Reproducible ZIP** | LICENSE, COPYRIGHT_NOTICE, THIRD_PARTY_LICENSES, REFERENCES, CITATION.cff, licenses/upstream/* (GPL-3.0.txt, ADAPTED_GPL_CODE.md, Pingouin/krippendorff texts) | Ships source (core/*.py), so no separate offer is needed | Ready (tests/test_reproducible_notices.py) |
| **Docker image** | All repository notices (COPY), wheel licence files, Debian copyright, R licences; LSAT6 and .git excluded | Must provide GPL/LGPL sources (GPL-2-only R packages, GCC runtime libraries, Debian) per D10 before any conveyance | **Blocked for conveyance until D10**; private or hosted use is unaffected |
| **PyPI** (future) | sdist/wheel must include LICENSE, notices and licenses/**; metadata `License-Expression: GPL-3.0-only`, `License-File` entries | The sdist is the source | Not packaged; requirements defined here |
| **CRAN** (future) | DESCRIPTION `License: GPL-3`; inst/COPYRIGHTS listing equate/kequate/mirt-derived code and authors (`cph` roles) | CRAN tarball is the source | No R package exists; requirements defined here |

Permanent gates (.github/workflows/license-compliance.yml, run on every PR and every push to main):
- `license_inventory.py --check` and `--release`;
- notice-file presence;
- tests for SPDX headers and the verbatim GPLv3 text (test_license_headers.py), distribution exclusions, ZIP notices and the licences page.

## Docker conveyance procedure (D10, round 8)
1. Run `license-compliance.yml` → job `corresponding-source` (workflow_dispatch). It builds the image, inventories it, and downloads and verifies:
   - every Debian source package at the exact installed version (.dsc sha256 chain);
   - every CRAN tarball;
   - every PyPI sdist (PyPI sha256).

   It fails on any missing required source.
2. Convey the image only **together with** that job's `corresponding-source.tar` for the **same image id** (GPLv3 §6(a) / GPLv2 §3(a) / LGPL-2.1 §6(a)), plus the repository notices already inside the image. If the tar is published as a release asset, keep it available for as long as the image is offered.
3. **GCC runtimes (resolved, round 9).** Each library grafted into the image's numpy and scipy wheels was identified by an **exact match of its .text and .rodata sections** (sections auditwheel/patchelf do not alter) against the library inside candidate RPMs (tools/trace_gcc_runtime.py; evidence in licenses/gcc_runtime_provenance.json). The local and CI section hashes are identical.

| Shipped library | Matching binary RPM | Source RPM (included in the archive) |
|---|---|---|
| numpy.libs and scipy.libs `libgfortran-040039e1-0352e75f.so.5.0.0` (via scipy-openblas) | CentOS 7 `libgfortran5-8.3.1-2.1.1.el7` | `gcc-libraries-8.3.1-2.1.1.el7.src.rpm` (vault.centos.org 7.9.2009 os) |
| numpy.libs and scipy.libs `libquadmath-96973f99-934c22de.so.0.0.0` | CentOS 7 `libquadmath-4.8.5-44.el7` | `gcc-4.8.5-44.el7.src.rpm` (vault.centos.org 7.9.2009 os) |
| scipy.libs `libgfortran-8f1e9814.so.5.0.0` | AlmaLinux 8 `libgfortran-8.5.0-18.el8.alma` | `gcc-8.5.0-18.el8.alma.src.rpm` (repo.almalinux.org vault 8.8 BaseOS) |
| scipy.libs `libquadmath-828275a7.so.0.0.0` | AlmaLinux 8 `libquadmath-8.5.0-18.el8.alma` | same as above |

The numpy/scipy build configuration (`show_config`: scipy-openblas 0.3.31.188.0 / 0.3.30; gfortran 14.2.1 on manylinux_2_28) is consistent with these origins, but the binary match is the proof.

### Verified assembly (run 49504036758, job corresponding-source, commit be9b2bf)
- **Result:** success, no problems. Complete apart from the BLOCKED component.
  - 163 Debian source packages (every .dsc file sha256-verified);
  - 85 CRAN tarballs: 70 site-library packages plus 15 recommended packages recorded as CRAN;
  - 73 PyPI sdists, all PyPI-sha256-verified, with none missing.
  - 672 files, 990 MB in total.
- **Digests:**
  - corresponding-source.tar: sha256 ae26750284f6019cd4b6aa2592740cdf7e78c861e75d19aa2134fc970d4f0740;
  - SOURCES.sha256: sha256 2ae7ba2a…;
  - COMPLETENESS.json: copy in licenses/corresponding_source_COMPLETENESS.json.
- **Artifact:** 1,031,347,241 bytes, digest sha256:5190468b…, expires 2027-03-15. Attach it to any image release, or regenerate it for each built image id; the GitHub artifact alone does not satisfy multi-year availability.
- Image id assembled: sha256:c0b2c0c835877f9659646354ee69e14c1cefddeb5c268ff928c2dbcc92fe1007 (sources correspond to this image only).

### Complete archive (round 9; run 49516977181, job corresponding-source)
- **COMPLETENESS:**
  - `complete: true`;
  - `problems: []`;
  - `blocked_components: {}`;
  - 163 Debian, 85 CRAN and 73 PyPI sources, plus the 3 GCC source RPMs in `gcc-runtime/`, each binary-matched from the image's own wheel libraries.
- **Image:** sha256:567e282e0aeb4dad33abef330ae502892ad563f0a6a71993c3806ef1277758f5 (the sources correspond to this image).
- **Archive:**
  - corresponding-source.tar sha256 947ccfc71fb35909d65c3fe4808ae9556b1440a03a63db4d32e0698549ca7b87;
  - artifact: 1,313,662,407 bytes, digest sha256:d3ada831…, expires 2027-03-15.
- **Docker conveyance: ALLOWED** when the image is conveyed with the archive from the same job run (same image id) and kept available for as long as the image is offered. Rebuilding gives a new image id, so re-run the job.

### Archive for the image with lme4 (round 10; run 52259928912, job corresponding-source, 2026-12-28)
This record replaces round 9 for the current Dockerfile. Round 9 describes the image without lme4 and is kept as history.
- **COMPLETENESS:** `complete: true`, `problems: []`, `blocked_components: {}`; 163 Debian, 91 CRAN and 73 PyPI sources (678 files), plus the 3 GCC source RPMs.
- **Image:** sha256:2f1cb9e54b0766931082b7226d08d7de12d35b9ecbceaadc64ce0ae1487380fb, built from commit 2252b84672dbdd6bfaa4f480f2fe629a7c533a09. The sources correspond to this image.
- **Archive:** corresponding-source.tar sha256 c3019d4424f7e10d3b3ccce77e9e8fc80e666b9e10dcc026023e73d98d450e41. Artifact 18036716673: 1,321,802,175 bytes, zip sha256 ee777b84f25116e82e8ba5a2998f47eaae958f2fcdd8b8c675e05d22cf13cee6.
- `licenses/container_inventory.json` comes from the separate container-inventory job of the same commit (image sha256:0df7c011288fe16c201c3e70218ca5f1f413bb25b2ade225ae3f7cffb2d0f047). Each build has its own image id, so a conveyed image needs the archive of its own job run.
- No image has been conveyed. The GitHub artifact expires; a release needs a durable copy.
