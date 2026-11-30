"""Global clean presentation: no certification banners, validation paths or engine internals on rendered screens.

Presentation only: scientific statuses stay in results, exports and manifests (checked by the module tests), and the
removed text is preserved in docs/UI_TECHNICAL_NOTES.md (regenerated from the sources)."""
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core import example_datasets as E
from ui.presentation import BLOCKING, INTERNAL, STRONG, UNCERTIFIED_LABEL, clean, clean_frame, frame_note, heading, route, short_status

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
FORBIDDEN = re.compile(r"CERTIFIED|WITHHELD|GENERATED / UNVERIFIED|NOT EXECUTED|validation/|github\.com|\bPR #\d|"
                       r"Teknik ve Bilimsel Doğrulama Ayrıntıları|Python mirt 1\.|R mirt 1\.|tol ≤")
PAGES = ["1. Ana Sayfa", "2. Veri Yükleme", "3. Puanlama & Veri Hazırlama", "3B. Betimsel İstatistikler", "4. Test İstatistikleri",
         "5. Madde Analizi", "7. Güvenirlik & Ölçme Hatası", "Boyutluluk ve Faktör Analizi", "Yerel Bağımsızlık ve Madde Uyumu",
         "MTK: Python mirt 2PL", "MTK: Python mirt 4PL", "MTK: Python mirt GRM", "MTK: Python mirt NRM", "MTK: Çok Kategorili B14",
         "MTK: RSM", "MTK: Karşılaştırma", "MTK: DIF Analiz Merkezi", "MTK: Python mirt DIF", "MTK: Gözlenen Puan DIF",
         "MTK: GRM Formel DIF", "MTK: Çok Kategorili Formel DIF", "MTK: 3PL/4PL Bootstrap DIF", "Çok Boyutlu MTK (MIRT)",
         "Test Eşitleme: KTK", "Test Eşitleme: MTK Bağlantılama", "Test Eşitleme: MTK Puan Eşitleme",
         "Genellenebilirlik Kuramı (G ve D Çalışmaları)", "Puanlayıcı Güvenirliği ve Uyum", "MTK: Çok Yüzeyli Rasch (MFRM)",
         "MTK: RaschPy MFRM (Deneysel)", "12. Kullanım Kılavuzu"]


def _rendered(at):
    out = []
    for kind in ("info", "success", "warning", "caption", "markdown", "subheader", "header", "title"):
        out += [str(x.value) for x in getattr(at, kind)]
    out += [str(e.label) for e in at.expander]
    return out


def _state(page):
    ds = (E.available(page) or E.available("MTK: Python mirt 2PL"))[0]
    b = E.materialize(ds.id)
    return dict(raw_df=E.input_frame(b), item_cols=b["items"], id_col=b["id"], group_col=b["group"], answer_key=b["key"],
                scored_df=E.scored(b) if b["key"] else b["data"].copy(), nav_page=page, **b["settings"])


@pytest.mark.parametrize("page", PAGES)
def test_rendered_pages_are_clean(page):
    at = AppTest.from_file(APP, default_timeout=300)
    for k, v in _state(page).items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    texts = _rendered(at)
    if page == "12. Kullanım Kılavuzu":   # the user manual itself may link the source repository
        texts = [t.replace("https://github.com/Tatung40/psikoanaliz", "") for t in texts]
    bad = [t for t in texts if FORBIDDEN.search(t) or INTERNAL.search(t)]
    assert not bad, bad
    assert_box_policy(at)


def assert_box_policy(at):
    """No info/success boxes at all; the only coloured boxes left are actionable blocking warnings (and errors)."""
    assert not at.info and not at.success, [x.value for x in list(at.info) + list(at.success)]
    assert all(BLOCKING.search(str(w.value)) for w in at.warning), [w.value for w in at.warning]


def test_classifier_keeps_data_messages_and_labels_uncertified():
    for text in ("Önce veri yükleyin.", "MML kestirimi yakınsama ölçütünü sağlamadı; sonuçlar geçicidir.",
                 "Veri veya madde seçimi değişti; eski sonuç gösterilmiyor.", "12 sütun Rasch analizine alınmadı (0/1 dışı değer veya sabit yanıt)."):
        assert clean(text, "warning")[0] == text
    out, label = clean("Bu tablo için bağımsız doğrulama yoktur (NOT CERTIFIED); RaschPy çıktısı olarak betimsel yorumlayın.", "caption")
    assert out is None and label
    assert clean("Kestirim yakınsadı; bilimsel sertifika anlamına gelmez.", "success")[0] == "Kestirim yakınsadı."
    assert heading("Akademik MTK: Python mirt 4PL Raporu") == "Akademik Rapor (4PL)"
    assert heading("### Madde uyumu — Python mirt itemfit") == "### Madde Uyumu"
    assert heading("### Birey Yetenek Kestirimleri (θ)") == "### Birey Yetenek Kestirimleri"
    assert short_status("NUMERICALLY CERTIFIED — x") == "" and short_status("EXPERIMENTAL — NRM") == "Deneysel"
    assert short_status("LIMITED EVIDENCE — 1PL") == "Sınırlı kanıt" and short_status("NOT CERTIFIED") == "Doğrulanmamış"
    df = pd.DataFrame({"Madde": ["a", "b"], "b": [0.1, 0.2], "Kanıt durumu": ["NUMERICALLY CERTIFIED", "EXPERIMENTAL"]})
    assert list(clean_frame(df).columns) == ["Madde", "b"] and frame_note(df) and not frame_note(df.iloc[:1])   # no badge column
    odd = pd.DataFrame({"Yöntem": ["EAP — NOT CERTIFIED", "MML (CERTIFIED)"]})
    assert list(clean_frame(odd).Yöntem) == ["EAP", "MML"]
    assert STRONG.search(UNCERTIFIED_LABEL) is None


def test_technical_notes_documentation_is_current():
    r = subprocess.run([sys.executable, str(ROOT / "tools/ui_technical_notes.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    doc = (ROOT / "docs/UI_TECHNICAL_NOTES.md").read_text(encoding="utf-8")
    assert "SCIENTIFIC_CERTIFICATION_POLICY.md" in doc and doc.count("\n- ") > 50


def test_box_policy_two_exceptions():
    script = """
import streamlit as st
import ui
st.dataframe({"b": [0.1]})
st.info("Her istatistiğin sınıfı tabloda belirtilir.")
st.success("Rapor hazır.")
st.success("Kestirim yakınsadı.")
st.warning("Ham puan karşılaştırması yalnızca eksiksiz yanıtlı 120 kişiyi içerir.")
st.warning("MML kestirimi yakınsama ölçütünü sağlamadı; sonuçlar geçicidir.")
st.info("Önce veri yükleyin.")
st.warning("Python mirt 1.2.0 ile bağımsız R eşdeğerliği doğrulandı (CERTIFIED, tol ≤ 1e-6).")
st.error("Analiz başarısız: kestirim yapılamadı.")
"""
    at = AppTest.from_string(script, default_timeout=30).run()
    assert not at.exception
    assert not at.info and not at.success                                    # no blue/green boxes
    assert [w.value for w in at.warning] == ["MML kestirimi yakınsama ölçütünü sağlamadı; sonuçlar geçicidir.", "Önce veri yükleyin."]
    caps = [c.value for c in at.caption]                                     # limitation: plain text below the result
    assert "Ham puan karşılaştırması yalnızca eksiksiz yanıtlı 120 kişiyi içerir." in caps and "Kestirim yakınsadı." in caps
    assert not any("CERTIFIED" in c or "Rapor hazır" in c for c in caps)
    assert [e.value for e in at.error] == ["Analiz başarısız: kestirim yapılamadı."]
    assert route("warning", "Kutu sınırında parametre var.") == "caption" and route("success", "Rapor hazır.") is None
    from core.dif_lord_policy import WARNING
    assert route("warning", WARNING) == "caption" and clean(WARNING, "warning")[0] == WARNING   # policy limitation verbatim


def test_analysis_scripts_dialog_closed_by_default_and_no_refit():
    """Shared 'Analiz Betikleri': no code below results; the dialog shows the same .py bytes; opening it refits nothing."""
    pytest.importorskip("mirt")
    from tests._ui_text import has_scripts, scripts
    page = "MTK: Python mirt 2PL"
    at = AppTest.from_file(APP, default_timeout=300)
    for k, v in _state(page).items():
        at.session_state[k] = v
    at.run()
    next(b for b in at.button if b.key and b.key.startswith("python_mirt_start_2PL")).click().run()
    assert not at.exception and has_scripts(at) and not at.code            # closed by default, nothing below results
    fit = at.session_state["python_mirt_fit_2PL"]["outcome"]
    assert any(b.key == "repro_py" for b in at.get("download_button"))
    code = scripts(at)                                                       # worst case: AppTest reruns the whole script
    assert not at.exception and at.session_state["python_mirt_fit_2PL"]["outcome"] is fit   # no refit, same result object
    assert code and "fit_python_mirt" in code[0] and not any(t.label == "R" for t in at.tabs)
    at.run()                                                                 # closing: dialog not re-rendered, results kept
    assert not at.code and at.session_state["python_mirt_fit_2PL"]["outcome"] is fit
    assert_box_policy(at)


def test_r_tab_only_for_real_engine_r_scripts():
    from ui.reproducible_view import r_scripts
    assert r_scripts({"runtime_sha256": {"core/x.py": "0"}}) == []
    got = r_scripts({"runtime_sha256": {"scripts/gtheory_reml.R": "0", "missing/none.R": "0"}})
    assert [p for p, _ in got] == ["scripts/gtheory_reml.R"] and got[0][1] == (ROOT / "scripts/gtheory_reml.R").read_text(encoding="utf-8")
