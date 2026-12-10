# Turkish / English localization — implementation checkpoint

This PR is DRAFT and incomplete. It does not claim full application localization.
The existing 65-module inspection is reused; no scientific computation is changed.

## Implemented
- Explicit bilingual catalog and locale validation, Turkish default.
- Session-persistent selector with lang query parameter for refresh persistence.
- Main navigation family/menu labels localized while canonical route strings and callback keys remain unchanged.
- Language selector excluded from academic estimation-widget provenance.
- Copy-only, explicit-schema table-header helper. No automatic translation of user labels, parameter IDs, table cells or numerical arrays.
- Targeted tests for bilingual catalog/placeholder consistency, user-data/numerical preservation and a selector no-refit smoke test.
- Static coverage report; --check rejects incomplete coverage. This audit does not misrepresent catalog presence as integrated output coverage.

## Required before readiness
Complete and review all module widgets, dynamic text, method warnings/errors, charts, table schemas, Word/CSV/XLSX/ZIP presentation and user manuals in both languages. Wire shared renderers explicitly. Validate locale switching on every actual cached analysis route; the smoke test alone is insufficient.
Reports/exports are not yet globally localized. English fallback source labels remain unresolved, not silently certified complete.

Canonical 699 inventory, validation statuses and scientific source/evidence files are untouched.
New imports in app.py are UI-only; existing core ImportFrom statements are unchanged.
No completed scientific experiment is rerun.

## User guidance / Kullanım
Türkçe varsayılandır. Dil seçimi oturumda ve lang adres parametresinde korunur.
Turkish is the default. Language selection persists in the session and lang URL parameter.
The draft currently translates navigation families; other screens remain pending.
