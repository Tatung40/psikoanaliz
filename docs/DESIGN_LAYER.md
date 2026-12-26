# Interface design layer

The interface is presentation only. It does not import estimators, change widget defaults or edit report content.

| File | Role |
|---|---|
| `.streamlit/config.toml` | Colours, radii and fonts of native widgets, for the page and the sidebar |
| `ui/design.css` | Layout, navigation, home screen and metric styles. Uses the same colour tokens |
| `ui/design.py` | Brand, location line, home screen and stylesheet loading |
| `ui/locales/design.json` | Turkish and English copy for navigation and the home screen |
| `display_headings.py` | Hides decorative pictographs in displayed headings, expander and download labels |
| `app.py` | `NAV_GROUPS` (routes) and `_render_navigation` (sidebar and phone menu) |

Rules to keep:

- **Replay bundles.** `ui/__init__.py`, `ui/i18n.py`, `ui/presentation.py`, `ui/charts.py` and the two main catalogs are
  copied into downloadable ZIP files. Keep interface work out of them, so that it cannot change an export.
- **Stable identifiers.** Route names, `nav_*` keys, the `sayfa` and `lang` URL parameters and action button labels are
  used by saved links and browser checks.
- **Load order.** `display_headings.install()` runs before the `ui` package. Reports therefore record the original text,
  and only the screen changes. Status marks such as warnings are never hidden.
- **Phones.** Up to 768 px the sections open from the Menu button. Streamlit remembers a manually opened sidebar in the
  browser and cannot close it after navigation. A popover with a new key on each navigation does close.
- **New copy.** Add both languages to `design.json`. `python tools/audit_i18n.py --check` fails on missing text.
