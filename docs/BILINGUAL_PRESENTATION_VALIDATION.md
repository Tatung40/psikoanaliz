# Turkish and English presentation validation

The locale changes application-owned presentation, not analysis inputs, fitted
parameters, canonical keys, model identifiers, methods, or scientific evidence.
The two language names remain autonyms so the picker is understandable during
a language switch.

## Checks

- `python tools/audit_i18n.py --check`: the source audit covers `app.py`,
  `pages/`, `ui/`, `reports/` and `core/`, including formatted strings.
  Detection includes distinctive Turkish words written with ASCII characters;
  it is not a substitute for exercising runtime-generated screens.
- `python validation/browser_localization_routes.py --output <dir>`: both
  locale settings at desktop and phone viewports, with every navigation destination
  checked at entry. The route list comes from the application, not a duplicate list.
- `python validation/browser_examples_locale.py --output <dir>`: real example
  selections, releases and CSV exports, the standalone missing-data route,
  real-file upload, 2PL post-analysis outputs and Word headings in both languages.
  Independent desktop and mobile 2PL runs must agree exactly for matched inputs;
  switching locale must not initiate another fit.
- The browser tests use the application's existing examples, not additional
  scientific simulations or new validation claims.

## Boundaries

Machine-readable filenames/IDs, replay scripts and packages, example file schemas,
formula-bearing workbooks, user text, numeric values, model/parameter symbols and
proper names remain unchanged. Framework-owned browser controls are not part of
the application's translation catalog. A successful route entry is not evidence
that every possible estimator, conditional branch, or report was executed.
