# LSAT6 redistribution rights: not verifiable; derived aggregates only

- **What the repository contains:** `validation/r_mirt_phase2/evidence/lsat6_items.csv` (5 item b estimates) and `lsat6_histogram.csv`, plus `lsat6_wright.json` and `lsat6_summary.json` from the same writer, `check_real_rasch.py:47-57`. These are aggregates. The 1000-response raw data is not committed: `scripts/real_lsat6_ctt_pilot.py` downloads it at run time from `https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/psych/lsat6.csv`.
- **Original source:** Bock, R. D. & Lieberman, M. (1970), Psychometrika 35(2), 179–197. The data are Law School Admission Test responses (psych `man/bock.table.Rd`).
- **psych** (cran/psych HEAD, version 2.6.9) is `GPL (>= 2)`. That licence covers the package; the package does not state separate data terms.
- **Rdatasets README** (HEAD) states that the code is licensed under GPL-3. It also says the maintainer was unable to find a definitive answer on the data's licence, that his understanding is they are free to redistribute, and that rights owners may ask for removal.
- **Conclusion:** no licensor has granted redistribution rights for the LSAT6 data that can be verified. Raw data: do not redistribute. Derived aggregates: the risk is lower but not cleared, and this is a legal-review item. The aggregates are excluded from the proposed public distribution manifest (`licenses/public_distribution_exclusions.txt`) and kept in the repository as historical evidence.
- **Correction:** `validation/evidence/p5_browser/poly_ordinal.csv` was mis-tagged as external by name. It is seeded simulated data: `browser_e2e_polytomous_dif.py:185-189` (`ordinal_data`, `default_rng(seed)`) and line 253 (`to_csv`).

## Correction (round 6): public exposure
- **The repository is public.** The four LSAT6 files are on GitHub at the branch tip and in history (first commit 9de589c), so `export-ignore` and `.dockerignore` do not stop public access.
- **Container leak closed:** before this round, `COPY . .` also copied `.git`, which held these blobs. `.git` is now excluded; git is not installed in the image, so the commit SHA in exports was already "UNKNOWN".
- **Options (owner decision D8):**
  - (a) keep the files public (lowest evidence impact; residual rights risk);
  - (b) `git rm` them from the tip and keep a sealed private copy plus the sha256 values in licenses/data_provenance.csv; history still exposes them;
  - (c) rewrite history, which this audit does not do.

  None is executed.

## D8 resolved (round 8, owner directive 2026-12-15 12:03 +03)
- The four files are removed from the public tree (`git rm`). History is not rewritten, so they remain in commits up to main 8d12ff5.
- `validation/r_mirt_phase2/evidence/LSAT6_WITHDRAWN.json` records each file's git blob id and sha256.
- `validation/r_mirt_phase2/withdrawn_evidence.py` reads the exact blobs from the git object store and fetches the pinned main commit if the checkout is shallow. It verifies both digests before use.
- `tests/test_phase2_browser_data.py` and `validation/r_mirt_phase2/check_wright_browser.py` run the same assertions as before on the same bytes; no assertion or tolerance changed.
- Remaining exposure: history only. Removing that requires a history rewrite, which is not authorized.
