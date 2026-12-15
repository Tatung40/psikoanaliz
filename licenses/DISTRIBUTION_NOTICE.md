# Distribution notice for conveyed copies (container image, source archives)
Status: this notice is prepared for distribution. The licence choice itself (D7) is not made here.

## Licensing of a combined distribution
- **Project code:** licensed as stated in LICENSE/README at the distributed commit. Earlier MIT grants remain valid for the versions and copies they were given for.
- **GPL code combined with it:**
  - pingouin 0.6.1 (GPL-3.0-only) and krippendorff 0.9.0 (GPL-3.0-or-later), imported in-process;
  - code adapted from R equate 2.0.9 (GPL-3), kequate 1.6.4 (GPL-2 | GPL-3) and mirt 1.48 (GPL ≥3);
  - see licenses/EQUATING_PORT_PROVENANCE.md and licenses/IRT_ITEMFIT_PROVENANCE.md.

  A conveyed combination is therefore distributable only under **GPL-3.0** terms as a whole. All dependency licences listed in THIRD_PARTY_LICENSES.md are compatible with GPL-3.0. Under GPL-3.0, FreeType (bundled in matplotlib) is used under its GPL-2.0-or-later option.
- **Excluded:** files with unverified rights are not distributed (licenses/public_distribution_exclusions.txt).

## Notices that must accompany every conveyed copy
These are all in the repository and copied into the image by `COPY . .`:
- LICENSE (once adopted), COPYRIGHT_NOTICE.md, THIRD_PARTY_LICENSES.md, REFERENCES.md, CITATION.cff;
- licenses/upstream/* (GeneralizIT, RaschPy, python-mirt, Pingouin, krippendorff);
- licenses/third_party/streamlit-1.68.0/ (NOTICES, LICENSE, fonts);
- the licence files inside the installed wheels, including pyarrow NOTICE.txt (Apache-2.0 §4(d)) and the numpy/scipy GCC runtime and libquadmath texts;
- Debian /usr/share/doc/*/copyright;
- R package licence fields and files in /usr/lib/R and /usr/local/lib/R/site-library.

Credit: this product includes FreeType (www.freetype.org), copyright The FreeType Project.

## Corresponding source (GPLv2 §3 / GPLv3 §6; LGPL)
licenses/container_source_manifest.csv identifies all 452 components. Before conveying, choose one of:
- **(a)** ship the sources alongside the image; or
- **(b)** give the written offer below; or
- **(c)** for GPLv3 components only, use a §6(d) network server. This does not cover GPL-2.0-only components such as the R packages licensed GPL-2.

### Written offer (template; owner signs and fills in the bracketed fields)
> For at least three years from the date you received this image, and for as long as we offer spare parts or customer support for it, [Owner name, postal address, e-mail] will give anyone who has this offer, for a charge no more than the cost of physically performing the distribution, a complete machine-readable copy of the corresponding source code for every GPL/LGPL-licensed component in image [image digest], on a durable physical medium customarily used for software interchange, or by download from a network server at no charge.
