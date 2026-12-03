"""Indispensable scientific warnings survive presentation without altering raw evidence."""
import io
import pytest
from core.dif_policy import OBSERVED_SCORE_NOTICE
from ui.presentation import clean,route,clean_export

@pytest.mark.parametrize("kind",["warning","info","caption","markdown"])
def test_screening_warning_remains_visible(kind):
    shown,label=clean(OBSERVED_SCORE_NOTICE,kind)
    assert shown==OBSERVED_SCORE_NOTICE and not label
    assert route(kind,shown)==("markdown" if kind=="markdown" else "caption")
    for required in ("impact","ayırt edici","I. tip hata","saflaştırma","TARAMA","çıkarımsal geçerlik"):
        assert required in shown

def test_screening_warning_survives_word_and_raw_export_metadata():
    import csv
    from docx import Document
    from openpyxl import Workbook,load_workbook
    doc=Document();doc.add_heading("DIF Sonuçları",1);doc.add_paragraph(OBSERVED_SCORE_NOTICE)
    buf=io.BytesIO();doc.save(buf)
    cleaned=Document(io.BytesIO(clean_export(buf.getvalue(),"application/vnd.openxmlformats-officedocument.wordprocessingml.document")))
    assert OBSERVED_SCORE_NOTICE in [p.text for p in cleaned.paragraphs]
    text=io.StringIO(newline="");writer=csv.writer(text);writer.writerow(["Alan","Değer"])
    writer.writerow(["Bilimsel uyarı",OBSERVED_SCORE_NOTICE]);raw=("\ufeff"+text.getvalue()).encode("utf-8")
    assert clean_export(raw,"text/csv")==raw
    wb=Workbook();wb.active.append(["Alan","Değer"]);wb.active.append(["Bilimsel uyarı",OBSERVED_SCORE_NOTICE])
    buf=io.BytesIO();wb.save(buf);raw=buf.getvalue()
    assert clean_export(raw,"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet") is raw
    assert load_workbook(io.BytesIO(raw)).active["B2"].value==OBSERVED_SCORE_NOTICE
