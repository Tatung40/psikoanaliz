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
  - **elkjs 0.12.1** (shipped as `static/js/elk-*.js`) is EPL-2.0, with GPL-3.0-or-later designated as a Secondary License (Exhibit A in licenses/third_party/streamlit-1.68.0/NOTICES). Under EPL-2.0 §3.2, recipients must be told how to obtain the source: https://github.com/kieler/elkjs (tag 0.12.1).
  - jszip (MIT OR GPL-3.0-or-later) is not in the 1.68.0 shipped bundle (no match in static/); if it is ever present, MIT is elected.
- **GCC runtime:** libgfortran (GPL-3.0-or-later WITH GCC-exception-3.1) and libquadmath (LGPL-2.1-or-later) are shipped as library binaries in numpy.libs/scipy.libs. The exception covers programs combined with them, not the libraries themselves, so their source must be offered on conveyance (GPLv3 §6, LGPL-2.1 §6). The GCC version cannot be recovered from the stripped binaries (`readelf -p .comment` is empty) and must be taken from the numpy 2.4.6 / scipy 1.17.1 build records.
- **GPL-2-only R packages in the image:** mvtnorm, permute, sessioninfo, vegan (codetools: "GPL", any version). They are installed as separate, unmodified packages and run in the R subprocess, not linked to the GPL-3 Python application. For these, a GPLv3 §6(d) server alone is not enough; use GPLv2 §3(a) (source with the image), §3(b) (3-year written offer), or equivalent access to the source from the same place the image is downloaded.
- **Excluded** from the image (.dockerignore, which also excludes `.git`) and from `git archive`: files with unverified rights (licenses/public_distribution_exclusions.txt). They remain publicly visible in the GitHub repository and its history (see licenses/LSAT6_RIGHTS.md).
- **ZIP export:** ships all `core/*.py`, including the three GPL-adapted files, together with licenses/upstream/GPL-3.0.txt and ADAPTED_GPL_CODE.md (GPLv3 §4 and §5(a) notices). The files are in source form, so no further source offer is needed for them.

## Notices that must accompany every conveyed copy
These are all in the repository and copied into the image by `COPY . .`:
- LICENSE (once adopted), COPYRIGHT_NOTICE.md, THIRD_PARTY_LICENSES.md, REFERENCES.md, CITATION.cff;
- licenses/upstream/* (GeneralizIT, RaschPy, python-mirt, Pingouin, krippendorff);
- licenses/third_party/streamlit-1.68.0/ (NOTICES, LICENSE, fonts);
- the licence files inside the installed wheels, including pyarrow NOTICE.txt (Apache-2.0 §4(d)) and the numpy/scipy GCC runtime and libquadmath texts;
- Debian /usr/share/doc/*/copyright;
- R package licence fields and files in /usr/lib/R and /usr/local/lib/R/site-library.

FTL credit (FreeType 2.14.3, FTL.TXT §3): "Portions of this software are copyright © 2026 The FreeType Project (www.freetype.org). All rights reserved." The year is that of the VER-2-14-3 release commit c740f0fd (2026-03-22). Text: licenses/third_party/freetype-2.14.3/FTL.TXT.

Hosted deployment: the app UI should link to these notices and to the elkjs source (owner decision D13). Until then they are available only in the public repository.

## Corresponding source (GPLv2 §3 / GPLv3 §6; LGPL)
licenses/container_source_manifest.csv identifies all 452 components. Before conveying, choose one of:
- **(a)** ship the sources alongside the image; or
- **(b)** give the written offer below; or
- **(c)** for GPLv3 components only, use a §6(d) network server. This does not cover GPL-2.0-only components such as the R packages licensed GPL-2.

### Written offer (template; owner signs and fills in the bracketed fields)
> For at least three years from the date you received this image, and for as long as we offer spare parts or customer support for it, [Owner name, postal address, e-mail] will give anyone who has this offer, for a charge no more than the cost of physically performing the distribution, a complete machine-readable copy of the corresponding source code for every GPL/LGPL-licensed component in image [image digest], on a durable physical medium customarily used for software interchange, or by download from a network server at no charge.

## Channel requirements and readiness (round 7, adopted arrangement)
The GPLv3 LICENSE is in place. The project's own code is GPL-3.0-or-later; the combined work is GPL-3.0-only; earlier MIT grants are kept (README).

| Channel | Notices shipped | Source obligation | Status |
|---|---|---|---|
| **GitHub repository** (public) | LICENSE, REUSE.toml, SPDX headers, COPYRIGHT_NOTICE, THIRD_PARTY_LICENSES, licenses/** | Repository is the source | **Restricted:** the LSAT6 derived files (rights unverified) are publicly visible at the tip and in history (D8) |
| **Hosted app** (Streamlit) | In-app bilingual page "13. Lisanslar ve Akademik Atıflar": licence summary, FTL credit, elkjs source link, downloads of all notice files | Frontend JS is conveyed: elkjs source link given (EPL-2.0 §3.2); Python/R backend not conveyed | Ready (technical) |
| **Reproducible ZIP** | LICENSE, COPYRIGHT_NOTICE, THIRD_PARTY_LICENSES, REFERENCES, CITATION.cff, licenses/upstream/* (GPL-3.0.txt, ADAPTED_GPL_CODE.md, Pingouin/krippendorff texts) | Ships source (core/*.py), so no separate offer is needed | Ready (tests/test_reproducible_notices.py) |
| **Docker image** | All repository notices (COPY), wheel licence files, Debian copyright, R licences; LSAT6 and .git excluded | Must provide GPL/LGPL sources (GPL-2-only R packages, GCC runtime libraries, Debian) per D10 before any conveyance | **Blocked for conveyance until D10**; private or hosted use is unaffected |
| **PyPI** (future) | sdist/wheel must include LICENSE, notices and licenses/**; metadata `License-Expression: GPL-3.0-only`, `License-File` entries | The sdist is the source | Not packaged; requirements defined here |
| **CRAN** (future) | DESCRIPTION `License: GPL-3`; inst/COPYRIGHTS listing equate/kequate/mirt-derived code and authors (`cph` roles) | CRAN tarball is the source | No R package exists; requirements defined here |

Permanent gates (.github/workflows/license-compliance.yml, run on every PR and every push to main):
- `license_inventory.py --check` and `--release`;
- notice-file presence;
- tests for SPDX headers and the verbatim GPLv3 text (test_license_headers.py), distribution exclusions, ZIP notices and the licences page.
