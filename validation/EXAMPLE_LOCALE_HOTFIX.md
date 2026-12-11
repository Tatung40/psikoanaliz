# Live example selection and locale lifecycle

Baseline main: 8f87e65ed856426364700023322be667ca42e143.
The observed failure crosses Streamlit's displayed-string widget serialization:
an unmatched formatted label is returned as a string by SelectboxSerde.deserialize,
then the example callback passes it to registry()[dataset_id]. The regression
uses that actual serde fallback and verifies canonicalization before callbacks.

ui.i18n now resolves both TR and EN labels back to the original option, including
callback session state. Canonical IDs/options, user text, numerical widgets and
keys are never translated. Ambiguous aliases are refused, not guessed.
Example activation and own-file reset preserve LANGUAGE_KEY explicitly; other
input/reset/cache behavior remains unchanged.

Verification: targeted real-serde/callback tests, existing i18n/example AppTests,
and Chromium against actual app.py through a read-only CI observation wrapper.
Browser cases cover every registered example family and IRT model selector,
language switching, actual CSV downloads/upload and real 2PL analysis without
refitting on locale changes. Standalone missing-data navigation has its own
page lifecycle and is checked for English selection/download.
No scientific kernel, gate, status, reference, historical evidence, cache key
or original 699-cell inventory is edited. Automatic CI pending; no PASS claimed.
