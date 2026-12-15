"""Bilingual licences / academic credits page renders and offers every existing notice file."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGE = "13. Lisanslar ve Akademik Atıflar"


def test_licenses_page_bilingual_and_complete():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.session_state["nav_page"] = PAGE
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert any("Lisanslar ve Akademik Atıflar" == s.value for s in at.subheader)
    at.radio(key="licenses_lang").set_value("English").run()
    assert not at.exception and any("Licences and Academic Credits" == s.value for s in at.subheader)
    from ui.licenses_view import FILES
    assert all((ROOT / rel).is_file() for rel, _ in FILES)
    assert "FreeType Project" in " ".join(m.value for m in at.markdown)
