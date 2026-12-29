"""Compare Chrome downloads to the same public producers, including offline replay."""

import io, json, zipfile, sys, subprocess, os
from pathlib import Path
import numpy as np
import pandas as pd
from docx import Document
from PIL import Image
from ui import equating_screen as panel, equating_view as view
from core import equating_inputs as data
from reports import equating_report as output


def check(folder):
    assert (folder / "tr.zip").read_bytes() == (folder / "repeat.zip").read_bytes()
    assert json.loads((folder / "upload.manifest").read_bytes())["summary"]["Dosya"] == "4PL.csv"
    for lang, model, name in [("tr", "3PL", "irt_dich.csv"), ("en", "4PL", "4PL.csv")]:
        r = view.direct_compute(
            (data._csv(panel._example(name, model)),), model, lang == "en", "stocking-lord", False, "both"
        )
        displayed = output.tables(r, lang)
        report = Document(folder / (lang + ".docx"))
        assert len(report.tables) == len(displayed)
        with zipfile.ZipFile(folder / (lang + ".zip")) as z:
            for typ, member in [
                ("csv", "sonuclar.csv"),
                ("manifest", "manifest.json"),
                ("docx", "akademik_rapor.docx"),
                ("png", "grafik.png"),
            ]:
                assert (folder / (lang + "." + typ)).read_bytes() == z.read(member)
            manifest = json.loads(z.read("manifest.json"))
            for k in ("A", "B"):
                assert r["meta"][k] == manifest["diagnostics"][k]
            png = z.read("grafik.png")
            assert any(report.part.related_parts[k].blob == png for k in report.part.related_parts)
            assert min(Image.open(io.BytesIO(png)).info["dpi"]) > 299
            book = pd.read_excel(folder / (lang + ".xlsx"), sheet_name=None)
            combined = pd.read_excel(io.BytesIO(z.read("sonuclar.xlsx")), sheet_name=None)
            assert list(book) == list(combined)
            for title, frame in book.items():
                pd.testing.assert_frame_equal(frame, combined[title], check_exact=True)
            for (title, frame), table in zip(displayed.items(), report.tables, strict=True):
                csv = pd.read_csv(io.BytesIO(z.read("csv/" + title + ".csv")))
                for df in [book[title[:31]], csv]:
                    pd.testing.assert_frame_equal(frame, df, check_dtype=False, rtol=0, atol=1e-12)
                assert [c.text for c in table.rows[0].cells] == list(frame)
                for row, expected in zip(
                    table.rows[1:], frame.head(80).itertuples(index=False, name=None), strict=True
                ):
                    for c, v in zip(row.cells, expected, strict=True):
                        if pd.isna(v):
                            assert c.text == "—"
                        elif isinstance(v, (float, np.floating)):
                            assert c.text == f"{v:.6f}"
                        else:
                            assert c.text == str(v)
            print(lang, len(displayed), sum(map(len, displayed.values())), r["meta"]["A"], r["meta"]["B"])
    root = folder / "runtime-check"
    with zipfile.ZipFile(folder / "tr-offline.zip") as z:
        assert z.read("analysis.py") == (folder / "tr.py").read_bytes()
        z.extractall(root)
    tail = '\nimport json\njson.dump({k:v.to_json(orient="split",double_precision=15) for k,v in results[0]["tables"].items()},open("out.json","w"))\n'
    (root / "check.py").write_bytes((root / "analysis.py").read_bytes() + tail.encode())
    subprocess.run(
        [sys.executable, "-X", "utf8", "check.py"],
        cwd=root,
        check=True,
        env=dict(os.environ, PYTHONPATH=""),
        stdout=subprocess.DEVNULL,
    )
    r = view.direct_compute(
        (data._csv(panel._example("irt_dich.csv", "3PL")),), "3PL", False, "stocking-lord", False, "both"
    )
    tables = json.loads((root / "out.json").read_bytes())
    assert set(tables) == set(r["tables"])
    for k, f in r["tables"].items():
        pd.testing.assert_frame_equal(
            f, pd.read_json(io.StringIO(tables[k]), orient="split"), check_dtype=False, rtol=0, atol=1e-12
        )
    print("offline", len(tables))


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
