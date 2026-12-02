"""Global presentation contract: narratives removed on screens/DOCX; essential validity and blocking notices kept."""
import pytest
from ui.presentation import clean

REMOVED = [
    ("success", "Kestirim yakınsadı."),
    ("caption", "Kestirim yakınsadı."),
    ("caption", "Yakınsama sağlandı."),
    ("markdown", "Model başarıyla yakınsamıştır."),
    ("markdown", "**Kestirim yakınsadı.**"),
    ("caption", "a: ayırt edicilik; b: güçlük; c: tahmin; d: üst asimptot."),
    ("info", "EAP: posterior ortalamasıdır."),
    ("caption", "Posterior SD standart sapmadır; belirsizlik ölçüsüdür."),
    ("markdown", "SEM(θ)=1/√I_test(θ), posterior SS değildir."),
    ("caption", "AIC/BIC karşılaştırması için aynı veri kullanılmalıdır."),
    ("markdown", "Çözücü: BFGS; quadrature GH61."),
    ("caption", "GRM: sıralı kategorilerin birikimli olasılık modeli."),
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
    wb = Workbook(); ws = wb.active; ws.append(["Madde", "b", "Bilimsel durum"]); ws.append(["M1", 0.5, "WITHHELD"])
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
    ws.append(["Madde", "p", "Toplam", "Bilimsel durum"]); ws.append(["M1", 0.0123, "=B2*2", "NOT CERTIFIED"])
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
    t = d.add_table(2, 3)
    for cell, text in zip(t.rows[0].cells, ["Değer", "Bilimsel durum", "Kullanıcı metni"]): cell.text = text
    t.cell(1, 0).text = "0.5"; t.cell(1, 1).text = "PARTIAL"; t.cell(1, 2).text = "ranking of certified facet measures"
    b = io.BytesIO(); d.save(b)
    o = Document(io.BytesIO(clean_export(b.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")))
    assert [p.text for p in o.paragraphs] == ["DIF: Doğrulanmamış. Değer 0.123."]
    assert [c.text for c in o.tables[0].rows[1].cells] == ["0.5", "Doğrulanmamış", "ranking of certified facet measures"]

def test_install_preserves_download_interception_and_rerun_composition(monkeypatch):
    import streamlit as st
    from ui.presentation import install
    original=st.download_button
    calls=[]
    def capture(*args,**kwargs):
        calls.append((args,kwargs))
        return "captured"
    monkeypatch.setattr(st,"download_button",capture)
    install();install()
    assert st.download_button is capture
    assert st.download_button("Sonuç",b"raw",key="payload")=="captured"
    assert calls==[(("Sonuç",b"raw"),{"key":"payload"})]

def test_csv_logical_records_preserve_multiline_user_values_bom_and_precision():
    import csv,io
    from ui.presentation import clean_export
    raw=('\ufeffMadde,Açıklama,b,Bilimsel durum\r\n'
         '"PARTIAL","ilk satır\nCERTIFIED kullanıcı metni, ""alıntı""",1.2345678901234567e-09,NOT CERTIFIED\r\n'
         '"CERTIFIED","başka metin",0001.2300,PARTIAL').encode("utf-8")
    out=clean_export(raw,"text/csv")
    assert out.startswith(b"\xef\xbb\xbf")
    before=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"),newline="")))
    after=list(csv.reader(io.StringIO(out.decode("utf-8-sig"),newline="")))
    assert before[0]==after[0]
    for old,new in zip(before[1:],after[1:]):assert old[:3]==new[:3]
    assert after[1][-1]=="Doğrulanmamış" and after[2][-1]=="Doğrulanmamış"
    assert out.endswith(b"Do\xc4\x9frulanmam\xc4\xb1\xc5\x9f")
    untouched='\ufeffKategori,Durum,Metin\r\nPARTIAL,CERTIFIED,"NOT CERTIFIED\nkullanıcı"'
    assert clean_export(untouched,"text/csv")==untouched
    assert clean_export(untouched.encode(),"text/csv")==untouched.encode()

def test_export_user_status_words_and_unchanged_payloads_are_not_rebuilt():
    import io
    from docx import Document
    from openpyxl import Workbook
    from ui.presentation import clean_export,clean_frame
    frame=__import__("pandas").DataFrame({"Kategori":["PARTIAL"],"Metin":["My CERTIFIED result"]})
    __import__("pandas").testing.assert_frame_equal(clean_frame(frame),frame)
    wb=Workbook();wb.active.append(["Kategori","Durum","Formül"])
    wb.active.append(["PARTIAL","CERTIFIED",'=IF(A2="PARTIAL",1,0)'])
    data=io.BytesIO();wb.save(data);raw=data.getvalue()
    assert clean_export(raw,"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet") is raw
    doc=Document();doc.add_paragraph("My PARTIAL item text")
    data=io.BytesIO();doc.save(data);raw=data.getvalue()
    assert clean_export(raw,"application/vnd.openxmlformats-officedocument.wordprocessingml.document") is raw
    raw=b'{"status":"NOT CERTIFIED","method":"raw"}'
    assert clean_export(raw,"application/json") is raw

def test_raw_processed_data_and_reproducibility_downloads_are_opaque():
    from ui.presentation import _wrap_download
    values=[]
    def receive(self,label,data,*args,**kwargs):values.append(data)
    wrapped=_wrap_download(receive)
    raw=b"Bilimsel durum\nPARTIAL\n"
    wrapped(None,"Veri",raw,file_name="psikoanaliz_kayip_veri_islenmis.csv",mime="text/csv")
    wrapped(None,"Ham",raw,file_name="input.csv",mime="text/csv",key="repro_data")
    assert len(values)==2 and all(value is raw for value in values)
