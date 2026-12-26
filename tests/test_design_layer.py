"""Presentation layer: bilingual copy, heading cleaner and isolation from replay bundles."""
import json
import re
from pathlib import Path

import pytest

import display_headings
from ui import design

ROOT = Path(__file__).resolve().parents[1]
BUNDLED = ("ui/__init__.py", "ui/i18n.py", "ui/presentation.py", "ui/charts.py")


def test_copy_is_complete_in_both_languages():
    rows = json.loads((ROOT / "ui/locales/design.json").read_text(encoding="utf-8"))
    assert all(set(r) == {"tr", "en"} and r["tr"].strip() and r["en"].strip() for r in rows.values())
    assert len({r["tr"] for r in rows.values()}) == len(rows)          # Turkish text is the lookup key
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    sections = re.findall(r'^    "([^"]+)": \[', source[source.index("NAV_GROUPS = {"):source.index("def _nav_family")], re.M)
    assert len(sections) == 11 and all(s in design.ENGLISH for s in sections)


@pytest.mark.parametrize("text,shown", [
    ("🔍 Klasik Madde Analizi", "Klasik Madde Analizi"), ("### 📄 Akademik Word raporu", "### Akademik Word raporu"),
    ("⬇️ Tablo — CSV", "Tablo — CSV"), ("⚠️ Yakınsamadı", "⚠️ Yakınsamadı"), ("❌ Hata", "❌ Hata"),
    ("🔴 Kritik", "🔴 Kritik"), ("Δp taraması", "Δp taraması"), ("2PL Modeli", "2PL Modeli")])
def test_cleaner_removes_decoration_and_keeps_status_marks(text, shown):
    assert display_headings.plain(text) == shown


def test_replay_bundle_files_do_not_depend_on_the_design_layer():
    for name in BUNDLED:
        source = (ROOT / name).read_text(encoding="utf-8")
        assert "design" not in re.findall(r"(?:from|import) (?:ui\.|ui import )(\w+)", source) and "display_headings" not in source, name


def test_home_keeps_the_scope_statement_and_opens_sections():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert any("4PL formel" in m.value and "kapalıdır" in m.value for m in at.markdown)
    at.button(key="home_open_irt").click().run()
    assert not at.exception and at.session_state["nav_page"] == "MTK: Python mirt Rasch"


def test_unknown_page_name_in_the_url_is_escaped():
    from unittest.mock import patch
    with patch.object(design.st, "html") as html, patch.object(design.st, "session_state", {}):
        design.breadcrumb(["<img src=x onerror=alert(1)>"])
    assert "<img" not in html.call_args[0][0]
