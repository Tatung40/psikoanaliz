# Third-party software and license inventory
Baseline: 8d12ff5271dcd248951933308128af29fb05dc7d; audit date 2026-12-15. This is a partial, evidence-based inventory, not a legal certification. Third-party components retain their own terms. Dependency ranges are not installed-version evidence; exact wheel/source notices and transitive dependencies must be captured for each release.

## Python dependencies: resolved inventory and SBOM (verified 2026-12-15, regenerated 2026-12-28)
Update of 2026-12-28: the inventory, SBOM and resolved list now describe `requirements-linux-py311.lock`, the set installed in the Docker image. pingouin 0.6.1 and krippendorff 0.9.0 are pinned in `requirements.txt`. The 7 non-permissive packages below keep the listed versions, with technical approval recorded in `licenses/policy.json` (not legal clearance).

Inputs: `requirements.txt` was resolved in a clean virtual environment (Python 3.11, Linux x86_64; the same target as the Dockerfile and CI) from the installed wheel metadata.
- `licenses/python_inventory.json`: 70 distributions (direct and transitive), with License-Expression / License / classifiers and the license files shipped in each wheel.
- `licenses/sbom-python.cdx.json`: CycloneDX SBOM of the same environment.
- `licenses/requirements-resolved.txt`: the exact resolved versions.

Ranges in requirements.txt float, so a later install can resolve different versions. Each release needs its own inventory, and CI (`tools/license_inventory.py --check`) fails closed on any unknown, unclassified or newly appearing copyleft license.

Non-permissive terms found (the other 63 distributions evaluate as permissive SPDX expressions):

| Package (resolved) | Verified license | Use in this project |
|---|---|---|
| pingouin 0.6.1 (Raphael Vallat) | GPL-3.0. METADATA `License: GPL-3.0`; the wheel ships the full GPLv3 text; "only" or "or later" is not stated in the metadata | In-process `import` in core/rater_reliability.py and core/ctt_dual_engine.py |
| krippendorff 0.9.0 (Santiago Castro) | GPL-3.0-or-later (License-Expression) | In-process `import` in core/rater_reliability.py |
| certifi 2026.11.20 (transitive) | MPL-2.0, file-level weak copyleft (unmodified CA bundle) | Indirect, through requests |
| numpy 2.4.6, scipy 1.17.1 (bundled in the wheels) | libgfortran: GPL-3.0-or-later WITH GCC-exception-3.1; libquadmath: LGPL-2.1-or-later (from the `License:` lines in the wheel licence files) | Shared runtime libraries shipped inside the wheels |
| matplotlib 3.11.2 (bundled) | Fonts and code: OFL-1.1, Bitstream-Charter, BaKoMa fonts licence, FTL OR GPL-2.0-or-later, Qhull and others | Shipped inside the wheel |
| pyarrow 26.0.1 (transitive, bundled) | Includes ZPL-2.1 and one BSD-style text not yet identified | Indirect, through streamlit |

Classification uses strict SPDX evaluation (`tools/license_inventory.py`). These packages are RECORDED as facts; none is APPROVED. Approval is an owner decision (OWNER_LICENSE_DECISIONS.md D2).

Verified correction: the earlier "provisional / GPL-3.0 family" wording for Pingouin and "reported by PyPI" for krippendorff are replaced by the installed-wheel evidence above.

The upstream notice snapshots for mirt 1.2.0, generalizit 0.1.2 and raschpy 1.4.0 in `licenses/upstream` are byte-identical (ignoring line endings and trailing spaces) to the license files in the resolved wheels.

Other notes:
- python mirt 1.2.0 is a compiled Rust extension and ships its own SBOM (`mirt-1.2.0.dist-info/sboms/mirt_rs.cyclonedx.json`). The Rust crate notices travel with that wheel.
- Matplotlib ships the DejaVu and STIX font licenses.
- pytest and PyYAML are test tools but are currently listed in the runtime requirements.

## R, system and research dependencies
| Component | License / scope |
|---|---|
| R mirt 1.48 (Chalmers) | GPL (>= 3), verified cran/mirt 1.48 DESCRIPTION; separate Rscript adapter; installed by Docker |
| TAM 4.3-25 (Robitzsch, Kiefer, Wu) | GPL (>= 2), verified cran/TAM 4.3-25 DESCRIPTION; separate Rscript adapter; installed by Docker |
| lme4 2.1-0 | GPL (>= 2), verified cran/lme4 2.1-0 DESCRIPTION; separate Rscript adapter; pinned in code. Installed by the Dockerfile and present in the image inventory of 2026-12-28; its dependencies minqa and rbibutils are GPL-2 only |
| facet 0.0.11 | GPL-3 per existing source review; not integrated; no copying intended |
| R, Matrix, jsonlite, nloptr, Deriv, remotes, other R packages | Inventory exact installed versions, DESCRIPTION and full license files before distribution |
| Debian/python base image, BLAS/LAPACK, compiler/runtime libraries | Inventory exact image digest and OS package copyrights/source obligations before image distribution |
| jMetrik / psychometrics | External CI comparison; see validation/four_pl_java/PROTOCOL.json; conflicting historical notices need review if distributed |
| Other R/Python CI and audit packages, Rust/JS/native components | Full resolved dependency graph not yet collected |

## Retrieved upstream evidence
- python-mirt-1.2.0: https://github.com/Cameron-Lyons/mirt/blob/v1.2.0/LICENSE; Git blob cf62d7cfb2cd324d5cc35f009f2ab2e5754c7a56. Full upstream text preserved. Exact tagged source.
- generalizit-upstream: https://github.com/tylerjsmith111/GeneralizIT/blob/main/LICENSE; Git blob 96761c62a0a8b73ec2be46441babd64450b6f087. Full upstream text preserved. Current branch copy; match to the actual installed distribution still required.
- raschpy-upstream: https://github.com/MarkElliott999/RaschPy/blob/main/LICENSE; Git blob ac7a7c92d527b11ab2e607030d520af02032cf18. Full upstream text preserved. Current branch copy; match to the actual installed distribution still required.
- cran/lme4 2.1-0: Package: lme4; Version: 2.1-0; License: GPL (>= 2); https://github.com/cran/lme4/blob/2.1-0/DESCRIPTION; blob 7a31b5b0bcd2ca39931570068ab210713ccc6a68.
- cran/TAM 4.3-25: Package: TAM; Version: 4.3-25; License: GPL (>= 2); https://github.com/cran/TAM/blob/4.3-25/DESCRIPTION; blob 7058c6c15e4377ce373ffcdb0c7d36f53bc8ec05.
- cran/mirt 1.48: Package: mirt; Version: 1.48; License: GPL (>= 3); https://github.com/cran/mirt/blob/1.48/DESCRIPTION; blob 2f9c49046b07706a17d6a4c8e5357b1c265c9393.

License copies in licenses/upstream are reference notices, not a license grant for this project. Keep existing third-party headers verbatim. A dependency's permissive license is not proof of complete compliance. A GPL dependency is not by itself evidence of infringement; use, integration and conveyance must be assessed. See LICENSE_COMPLIANCE_REPORT.md.
