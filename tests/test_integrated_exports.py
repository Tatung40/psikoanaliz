import csv
import io
import zipfile
from types import SimpleNamespace

import openpyxl
import pandas as pd
import pytest
from docx import Document

from reports.irt_masked_report import exports


@pytest.mark.parametrize("model", ["GRM", "2PL"])
@pytest.mark.parametrize("locale", ["tr", "en"])
def test_masked_spreadsheets(model, locale):
    from ui.poly_exports import localized
    from ui.presentation import clean_export
    ids = ["=1+1", " +1", "-1", "\t@sum", "\ufeff=2"] + list(range(76))
    x = pd.DataFrame({"=A": [1] * 81, "Infit": [0] * 81, "p": [None] * 81})
    people = pd.DataFrame({"ID": ids})
    report = SimpleNamespace(model=model, metadata={"@key": "=cmd"},
                             parameters=pd.DataFrame({"item": ["=cmd"], "b": [-1.23]}))
    files = exports(report, dict(metadata={}, tables={}), x, people, ids)
    # The actual download hook filters the already localized ZIP a second time.
    delivered = clean_export(localized(files["zip"], locale), "application/zip")
    with zipfile.ZipFile(io.BytesIO(delivered)) as archive:
        wb = openpyxl.load_workbook(io.BytesIO(archive.read("sonuclar.xlsx")))
        assert all(c.data_type != "f" for sheet in wb for row in sheet for c in row)
        assert wb.worksheets[0]["B2"].value == -1.23
        assert wb.worksheets[1].max_row == 82
        for name in archive.namelist():
            if name.endswith(".csv"):
                raw = archive.read(name)
                assert raw.startswith(b"\xef\xbb\xbf")
                if name == "Yanıtlar.csv":
                    rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
                    assert len(rows) == 82 and len(rows[0]) == 4
                    assert rows[0][1].startswith("'")
                    assert all(row[0].startswith("'") for row in rows[1:6])
        doc = Document(io.BytesIO(archive.read("rapor.docx")))
        assert any("80" in p.text and ("satır" if locale == "tr" else "row") in p.text for p in doc.paragraphs)
    assert people.iloc[0,0] == ids[0] == "=1+1" and x.columns[0] == "=A"


@pytest.mark.parametrize("filename", ["Ortak_Kovaryans.csv", "2PL_Ortak_Kovaryans.csv"])
def test_wide_covariance_header_in_zip_and_standalone_csv(filename):
    from ui.i18n import export_bytes
    labels = [f"I{i}:a" for i in range(32)]
    frame = pd.DataFrame({"Parametre": labels, **{
        label: [1.0 if i == j else -0.001234567890123456 for i in range(32)]
        for j, label in enumerate(labels)
    }})
    raw = frame.to_csv(index=False).encode("utf-8-sig")
    assert len(raw) > 4096
    assert export_bytes(raw, filename, locale="tr") == raw
    english = export_bytes(raw, filename, locale="en")
    assert english == raw.replace(b"Parametre,", b"Parameter,", 1)
