"""Global presentation contract: narratives removed on screens/DOCX; essential validity and blocking notices kept."""
import pytest
from ui.presentation import clean

REMOVED = [
    ("info", "Rasch: a=1; θ~N(0,1). Yerel serbest-σ Rasch ekranından ayrıdır."),
    ("caption", "Çıktılar: madde parametreleri, kişi kestirimleri ve grafikler."),
    ("caption", "Yalnızca bu oturumda aynı madde verisi, kategori kodlaması ve ML yöntemiyle yakınsamış modeller karşılaştırılır. "
                "Düşük AIC/BIC göreli uyumu gösterir."),
    ("warning", "Bağımsız bilimsel doğrulama tamamlandı iddiası yok; bu rapor formel DIF veya parametre GA üretmez."),
    ("warning", "Python Rasch: kütüphanenin 1PL/Rasch ailesi, a=1 ve θ~N(0,1). Yerel serbest-σ Rasch ile aynı ölçek değildir."),
    ("info", "Karşılaştırma için aynı veriyle en az iki ML modeli çalıştırın."),
    ("caption", "R mirt 1.48 sıkı referansı yakınsamadı."),
    ("info", "1PL: ortak a serbest; 2PL üzerinde belgelenmiş eşitlik kısıtı. Rasch sekmesinde a=1 sabittir."),
]
KEPT = [
    ("warning", "MML kestirimi yakınsama ölçütünü sağlamadı; sonuçlar geçicidir."),
    ("success", "Kestirim yakınsadı."),
    ("warning", "Bazı parametreler kestirim sınırında; bu değerler zayıf tanımlanmış sınır kestirimleridir ve SH/GA yorumlanamaz."),
    ("warning", "Posterior aralık Bayesçidir: sabit θ ve uçlarda %95 sıklıkçı kapsama garantisi vermez."),
    ("warning", "Bazı maddelerde kategoriler seyrek (<5). Parametre tahminleri kararsız olabilir."),
    ("warning", "Lütfen önce veri yükleyin ve puanlama işlemini tamamlayın."),
    ("warning", "Adım parametreleri sıralı değil (τ_s+1 < τ_s). Bu bir kestirim hatası değildir; bazı kategorilerin hiçbir θ düzeyinde en olası kategori olmadığını gösterir."),
]


@pytest.mark.parametrize("kind,text", REMOVED)
def test_presentation_narratives_are_not_rendered(kind, text):
    assert clean(text, kind)[0] is None


@pytest.mark.parametrize("kind,text", KEPT)
def test_essential_validity_and_blocking_notices_are_kept_verbatim(kind, text):
    assert clean(text, kind)[0] == text


def test_academic_docx_uses_the_same_policy():
    import inspect
    import reports.academic_docx as A
    assert "from ui.presentation import clean" in inspect.getsource(A)


def test_csv_xlsx_exports_keep_values_and_replace_internal_labels_with_short_status():
    import io
    from openpyxl import Workbook, load_workbook
    from ui.presentation import clean_export
    raw = b"\xef\xbb\xbfMadde,b,Bilimsel durum\nM1,0.123456789,NOT CERTIFIED\nM2,1e-05,CERTIFIED\n"
    out = clean_export(raw, "text/csv")
    assert out == "﻿Madde,b,Bilimsel durum\nM1,0.123456789,Doğrulanmamış\nM2,1e-05,\n".encode("utf-8")   # numbers byte-identical
    wb = Workbook(); ws = wb.active; ws.append(["Madde", "b", "Durum"]); ws.append(["M1", 0.5, "WITHHELD"])
    buf = io.BytesIO(); wb.save(buf)
    ws2 = load_workbook(io.BytesIO(clean_export(buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"))).active
    assert [c.value for c in ws2[2]] == ["M1", 0.5, "Sunulmaz"]                               # withholding stays visible
    assert clean_export(b"PK\x03\x04zip", "application/zip") == b"PK\x03\x04zip"              # packages untouched


@pytest.mark.parametrize("cell,expected", [
    ("EXPLORATORY / Doğrulanmamış — 2PL S-X² yalnız LSAT7 örneğinde R mirt ile eşlendi", "Keşifsel / Doğrulanmamış"),
    ("WITHHELD — sınırda parametre", "Sunulmaz — sınırda parametre"),      # result-specific limitation kept
    ("Python mirt 1.2.0", "Python mirt 1.2.0"),                           # no orphaned version values
    ("EAP (Python mirt fscores)", "EAP"),
    ("My PARTIAL item text", "My PARTIAL item text"),                     # user text never rewritten
])
def test_export_cells_change_only_when_they_are_status_labels(cell, expected):
    from ui.presentation import _export_text
    assert _export_text(cell) == expected


def test_xlsx_cleaning_preserves_sheets_types_formulas_and_formats():
    import io
    from openpyxl import Workbook, load_workbook
    from ui.presentation import clean_export
    wb = Workbook(); ws = wb.active; ws.title = "Madde_Uyumu"
    ws.append(["Madde", "p", "Toplam", "Durum"]); ws.append(["M1", 0.0123, "=B2*2", "NOT CERTIFIED"])
    ws["B2"].number_format = "0.000"; wb.create_sheet("İkinci")["A1"] = 7
    buf = io.BytesIO(); wb.save(buf)
    out = load_workbook(io.BytesIO(clean_export(buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")))
    a = out["Madde_Uyumu"]
    assert out.sheetnames == ["Madde_Uyumu", "İkinci"] and a["B2"].value == 0.0123 and a["B2"].number_format == "0.000"
    assert a["C2"].value == "=B2*2" and a["D2"].value == "Doğrulanmamış" and out["İkinci"]["A1"].value == 7


def test_docx_downloads_replace_internal_status_only():
    import io
    from docx import Document
    from ui.presentation import clean_export
    d = Document(); d.add_paragraph("Bilimsel durum: NUMERICALLY CERTIFIED / SCOPED"); d.add_paragraph("DIF: 🟡 PARTIAL. Değer 0.123.")
    t = d.add_table(1, 3); t.cell(0, 0).text = "0.5"; t.cell(0, 1).text = "PARTIAL"; t.cell(0, 2).text = "ranking of certified facet measures"
    b = io.BytesIO(); d.save(b)
    o = Document(io.BytesIO(clean_export(b.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")))
    assert [p.text for p in o.paragraphs] == ["DIF: Doğrulanmamış. Değer 0.123."]
    assert [c.text for c in o.tables[0].rows[0].cells] == ["0.5", "Doğrulanmamış", ""]
