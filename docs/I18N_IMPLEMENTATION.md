# Turkish / English localization — implementation

Presentation-only TR/EN localization with a single centralized catalog. Turkish remains the canonical
language of the source, of widget values, cache keys, session state, captured provenance and all scientific
artifacts. No runtime translation API, no model refit on language switch, no scientific change.

## Architecture
- Catalog: `ui/locales/messages.json` — `{key: {"tr", "en"}}`; `fmt.*` keys are positional templates
  (`{0}`, `{1}` …) for runtime-composed messages (f-strings, engine errors with values).
- Engine: `ui/i18n.py`. `translate()` resolves exact text, templates (values translated recursively),
  multi-line/markdown blocks, label prefixes/suffixes of concatenated messages and sentence groups.
  Unknown text is returned unchanged (never guessed).
- Wiring: `ui.i18n.install()` wraps the raw Streamlit element methods innermost, before
  `ui.presentation` and `ui.academic_word`; those layers keep observing canonical Turkish labels,
  keys and values, so Word/code provenance signatures and result caches are identical in both languages.
  Installed from `app.py`, `ui/presentation.install`, `ui/academic_word._install` and page 90.
- Widgets: labels/help/placeholders are localized for display; options only through `format_func`
  (returned values stay canonical). Keyless stateful widgets get a deterministic key derived from their
  canonical arguments in both languages, so their identity and state survive a language switch.
- Tables/charts: display copies only (headers, index labels, text cells; plotly titles/axes/legends;
  matplotlib texts are restored after rendering). Numeric arrays are never touched.
- User data: uploaded column names and categorical values (`raw_df`, `scored_df`, `*_source`,
  `item_cols`, `group_col`, `id_col`) are protected and never translated.
- Downloads: text of `.docx`, `.xlsx` and `.csv` exports is localized; numbers are unchanged.
  ZIP/`.py`/JSON reproducibility and provenance packages stay byte-identical (hash-bound).

## Coverage
`python tools/audit_i18n.py --check` scans every Turkish literal and f-string in `app.py`, `pages/`,
`ui/`, `reports/`, `core/` (docstrings, regex/lookup arguments, comparisons and subscripts excluded) and
requires the English rendering to contain no residual Turkish text. Justified exemptions (CSS, identifiers,
already-English text, notation) are listed with reasons in `ui/locales/i18n_exempt.json`.
CI: `.github/workflows/i18n-contract.yml`.

## Invariants
Canonical 699 inventory, statuses, gates, priors, U1–U12 and validation evidence are untouched.
Tests (`tests/test_i18n.py`): catalog/placeholder parity, complete audit, user-data and numeric
preservation, export localization, wrapper signatures, and an AppTest proving no refit and unchanged
canonical widget values across TR→EN→TR.

## User guidance / Kullanım
Türkçe varsayılandır. Dil seçimi (Dil / Language) oturumda ve `lang` adres parametresinde korunur;
dil değiştirmek analizi yeniden çalıştırmaz, yalnızca ekran ve indirilen Word/Excel/CSV metnini çevirir.
Turkish is the default. The language choice (Dil / Language) persists in the session and the `lang` URL
parameter; switching language never re-runs an analysis and only translates screens and downloaded
Word/Excel/CSV text. Your own data labels are shown exactly as uploaded.
