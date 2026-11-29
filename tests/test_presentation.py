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
from ui.presentation import INTERNAL, STRONG, UNCERTIFIED_LABEL, clean, clean_frame, heading, short_status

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
    assert list(clean_frame(df).columns) == ["Madde", "b", "Durum"] and list(clean_frame(df).Durum) == ["", "Deneysel"]
    assert "Kanıt durumu" not in clean_frame(df.iloc[:1]).columns and "Durum" not in clean_frame(df.iloc[:1]).columns
    assert STRONG.search(UNCERTIFIED_LABEL) is None


def test_technical_notes_documentation_is_current():
    r = subprocess.run([sys.executable, str(ROOT / "tools/ui_technical_notes.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    doc = (ROOT / "docs/UI_TECHNICAL_NOTES.md").read_text(encoding="utf-8")
    assert "SCIENTIFIC_CERTIFICATION_POLICY.md" in doc and doc.count("\n- ") > 50
