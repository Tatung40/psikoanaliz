"""Check the actual two-locale browser downloads, without recalibration."""
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from docx import Document
import numpy as np
from openpyxl import load_workbook
import pandas as pd

from validation.irt_recovery.reconcile import unpack


def check(root):
    records = unpack()
    for model,name in (("GRM","grm_masked_120x5x3_blank"),("3PL","3pl_1000x10_4")):
        point = records[name]["python"]
        for locale in ("en","tr"):
            stem = root/f"verified-{model}-{locale}"
            with ZipFile(stem.with_suffix(".zip")) as z:
                assert json.loads(z.read("manifest.json"))["solver"]==point["profile"]["solver"]
                assert all(z.read(n).startswith(b"\xef\xbb\xbf") for n in z.namelist() if n.endswith(".csv"))
                item = z.read("Madde_Parametreleri.csv")
                assert item==stem.with_suffix(".csv").read_bytes()
                label = "Item" if locale=="en" else "Madde"
                assert pd.read_csv(BytesIO(item)).columns[0]==label
                table = "Madde_Kestirimleri" if model=="3PL" else "Madde_Egrilik_SS"
                assert ("Ortak_Kovaryans.csv" in z.namelist())==(model=="GRM")
                data = pd.read_csv(BytesIO(z.read(table+".csv")))
                assert data.shape[1]==(2 if model=="3PL" else 3)
                np.testing.assert_allclose(data.iloc[:,1],point["parameters"],rtol=1e-10,atol=1e-10)
                for src in (BytesIO(z.read("sonuclar.xlsx")),stem.with_suffix(".xlsx")):
                    book = load_workbook(src)
                    assert not any(c.data_type=="f" for sheet in book for row in sheet for c in row)
                    assert book.worksheets[0]["A1"].value==label
                    assert book.worksheets[-1]["A2"].value=="'=1+1"
                    np.testing.assert_allclose([row[1] for row in list(book.worksheets[1].values)[1:]],
                                               point["parameters"],rtol=1e-10,atol=1e-10)
                for src in (BytesIO(z.read("rapor.docx")),stem.with_suffix(".docx")):
                    doc = Document(src)
                    assert doc.tables[0].cell(0,0).text==label
                    np.testing.assert_allclose([float(row.cells[1].text) for row in doc.tables[1].rows[1:]],
                                               point["parameters"],rtol=1e-10,atol=1e-10)
                print(model,locale,len(data),"point coordinates checked")


if __name__=="__main__":
    check(Path(sys.argv[1]))
