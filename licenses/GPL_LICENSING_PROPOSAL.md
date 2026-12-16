# Scoped GPL-3.0-or-later proposal (draft for owner and legal review; not applied)

## Why
These components are GPL and are either used in-process or adapted:
- Pingouin 0.6.1: GPL-3.0.
- krippendorff 0.9.0: GPL-3.0-or-later.
- equate 2.0.9: GPL-3; code adapted into `core/equating_ctt.py`.
- kequate 1.6.4: GPL-2 | GPL-3; declared port in `core/equating_kernel.py`.
- R mirt 1.48: GPL ≥3. TAM and lme4: GPL ≥2.

GPL-3.0-or-later is compatible with all of these and with the permissive dependencies. It removes the conflict between an MIT label and adapted GPL code.

## Proposed text (owner commit only)
1. Add the verbatim GPLv3 text from https://www.gnu.org/licenses/gpl-3.0.txt as `LICENSE`.
2. Add to the README and to new files: "Copyright (C) <years> Mehmet Taha Eser and contributors. This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. …"
3. **Scope:** the project's own files at the commit that adopts the licence, and later ones.
   - Files and copies already published with an MIT grant keep that grant. Recipients may continue to use those versions under MIT; the proposal states this explicitly and does not try to withdraw it.
   - Contributions from other rightsholders need their consent, or must stay under their original terms.
4. **Third-party material keeps its own licence and notices:** `licenses/upstream`, `licenses/third_party`, the upstream patches under `validation/upstream_audit` (R base, GPL-2+), datasets, and the vendored fonts and assets.
5. **Adapted files** (`core/equating_ctt.py`, `core/equating_kernel.py`) get a header naming the upstream package, version, authors and licence. This is a comment-only change, made after the owner's decision.
6. **Distribution:** follow SOURCE_DISTRIBUTION_PLAN.md for conveyed images and packages. Hosted use alone does not trigger GPL source obligations.

## What this proposal does not do
- It does not relicense third-party code.
- It does not revoke the MIT grants.
- It does not approve any recorded dependency exception.
- It does not decide legal questions L1–L6 in OWNER_LICENSE_DECISIONS.md.

## Prepared change set (round 4; NOT applied)
`licenses/proposed_changes.gpl-3.0-or-later.patch` (sha256 prefix 06e20a1646ad9d06; round 6 adds SPDX identifiers and states that the combined work is GPL-3.0-only). It applies cleanly to this branch (`git apply --check`), and the patched files compile. It contains:
1. `LICENSE`: the verbatim GPLv3 text (sha256 3972dc97…b9c36986, identical to Debian's /usr/share/common-licenses/GPL-3);
2. the README licence line: GPL-3.0-or-later for the project's own contributions from the adopting commit, with an explicit statement that earlier MIT grants remain valid;
3. comment-only attribution and licence headers on `core/equating_ctt.py` (equate, GPL-3), `core/equating_kernel.py` (kequate, GPL-3 option) and `core/irt_itemfit.py` (mirt, GPL ≥3). Behaviour is unchanged.

Effective licence of a combined distribution: **GPL-3.0-only** for the work as a whole, because pingouin (GPL-3.0-only) and equate (GPL-3) are combined in it. The project's own contributions can still carry "or later", which becomes usable if the GPL-3.0-only components are removed.

To adopt, the owner runs `git apply licenses/proposed_changes.gpl-3.0-or-later.patch` after legal review. Contributions from other rightsholders (OWNER_LICENSE_DECISIONS.md) still need their consent.
