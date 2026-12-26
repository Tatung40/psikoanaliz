"""Researcher-oriented navigation: every existing route stays reachable through a menu entry plus the family selector."""
import re
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
SRC = Path(APP).read_text(encoding="utf-8")


def _groups():
    at = AppTest.from_file(APP, default_timeout=120); at.run()
    return at


def test_menus_are_compact_and_free_of_engine_and_certification_terms():
    at = _groups()
    labels = [b.label for b in at.button if b.key and b.key.startswith("nav_")]
    assert labels and len(labels) == len(set(labels))
    for l in labels:
        assert not re.search(r"Python|mirt|RaschPy|Pingouin|Deneysel|CERTIF|Formel|B1\d|—", l), l
        assert not re.match(r"^\W", l), l      # no per-entry icons
    menus = re.findall(r'^    "([^"]+)": \[', SRC[SRC.index("NAV_GROUPS = {"):SRC.index("def _nav_family")], re.M)
    assert menus == ["Ana Sayfa", "Veri Yönetimi", "Klasik Test Kuramı", "Madde Tepki Kuramı",
                     "Değişen Madde Fonksiyonu Analizleri", "Çok Boyutlu Madde Tepki Kuramı", "Test Eşitleme",
                     "Genellenebilirlik Kuramı", "Puanlayıcı Güvenirliği", "Raporlar ve Dışa Aktarma", "Kullanım Kılavuzu"]


def test_phone_menu_offers_exactly_the_sidebar_routes():
    at = _groups()
    keys = [b.key for b in at.button if b.key]
    side = [k[len("nav_"):] for k in keys if k.startswith("nav_")]
    phone = [k[len("mnav_"):] for k in keys if k.startswith("mnav_")]
    assert side == phone and len(side) == len(set(side))


def test_every_routed_page_is_reachable_and_selector_navigates():
    block = SRC[SRC.index("NAV_GROUPS = {"):SRC.index("def _nav_family")]
    pages = set(re.findall(r'"((?:\d+[A-Z]?\. |MTK: |KTK: |Test Eşitleme: )[^"]+|Boyutluluk[^"]*|Yerel Bağımsızlık[^"]*|Çok Boyutlu[^"]*|Genellenebilirlik[^"]*|Puanlayıcı Güvenirliği[^"]*)"', block))
    pages |= {f"MTK: Python mirt {m}" for m in ("Rasch", "1PL", "2PL", "3PL", "4PL", "GRM", "PCM", "GPCM", "NRM")}
    routed = set(re.findall(r'selected_page == "([^"]+)"', SRC))
    missing = routed - pages - {"MTK: Rasch", "Eksik Veri ve Atama"}
    assert not missing, missing
    at = AppTest.from_file(APP, default_timeout=120); at.session_state["nav_page"] = "MTK: GRM Formel DIF"; at.run()
    sel = next(w for w in at.segmented_control if w.key.startswith("nav_family_Çok Kategorili MTK DIF"))
    sel.set_value("PCM/GPCM/RSM/NRM DIF").run()
    assert not at.exception and at.session_state["nav_page"] == "MTK: Çok Kategorili Formel DIF"
