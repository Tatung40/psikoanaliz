# Third-party software and license inventory
Baseline: 8d12ff5271dcd248951933308128af29fb05dc7d; audit date 2026-12-15. This is a partial, evidence-based inventory, not a legal certification. Third-party components retain their own terms. Dependency ranges are not installed-version evidence; exact wheel/source notices and transitive dependencies must be captured for each release.

## Direct Python dependencies (requirements.txt)
| Package and declared version | License family / evidence | Treatment |
|---|---|---|
| mirt 1.2.0 (Cameron Lyons) | MIT, exact tag verified | External package; preserve copyright/license when redistributing copies |
| generalizit 0.1.2 | MIT, versioned PyPI metadata; upstream license copy | External package; match wheel notice |
| raschpy 1.4.0 | Apache-2.0, upstream license; verify exact wheel | Preserve license, applicable NOTICE and change notices |
| krippendorff >=0.8,<1.0 | GPL-3.0-or-later reported by PyPI; verify resolved wheel | Direct import; legal review of combined distribution |
| streamlit >=1.32.0 | Apache-2.0 (expected; verify resolved release) | External package |
| pandas >=2.0.0 | BSD-3-Clause (expected; verify resolved release) | External package |
| numpy >=1.24.0 | BSD-3-Clause (expected; verify bundled native notices) | External package |
| scipy >=1.11.0 | BSD-3-Clause (expected; verify bundled native notices) | External package |
| statsmodels >=0.14.0 | BSD-3-Clause (expected; verify resolved release) | External package |
| plotly >=5.18.0 | MIT (expected; verify JS/bundled notices) | External package |
| openpyxl >=3.1.2 | MIT (expected; verify resolved release) | External package |
| python-docx >=1.1.0 | MIT (expected; verify resolved release) | External package |
| pytest >=8.0.0 | MIT (expected; verify resolved release) | Test dependency, currently in runtime requirements |
| xlsxwriter >=3.1.0 | BSD-2-Clause (expected; verify resolved release) | External package |
| matplotlib >=3.8 | Matplotlib license (PSF-based; verify exact text and assets) | External package |
| pingouin >=0.5.5,<0.7 | GPL-3.0 family (provisional; verify exact release) | Review direct imports and combined distribution |
| scikit-learn >=1.3,<2 | BSD-3-Clause (expected; verify resolved release) | External package |
| PyYAML >=6.0 | MIT (expected; verify resolved release and LibYAML) | Test dependency |

Public package evidence: https://pypi.org/project/generalizit/0.1.2/ ; https://pypi.org/project/raschpy/1.4.0/ ; https://pypi.org/project/krippendorff/ ; https://pypi.org/project/pingouin/ . Other package metadata: https://pypi.org/project/{package}/ (resolve exact installed version before release).

## R, system and research dependencies
| Component | License / scope |
|---|---|
| R mirt 1.48 | GPL >=3; separate Rscript adapter; installed by Docker |
| TAM 4.3-25 | GPL >=2; separate Rscript adapter; installed by Docker |
| lme4 2.1-0 | GPL >=2; separate Rscript adapter; version pinned in code |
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
