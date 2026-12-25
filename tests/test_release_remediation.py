"""Small deterministic regression cases for the e1e4fbf release audit."""
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from docx import Document
from openpyxl import load_workbook

from core.data_processing import load_dataset
from core.equating_ctt import circle_arc
from core.group_analysis import compare_test_scores_by_group, compute_group_item_fairness
from core.item_analysis import compute_item_statistics
from core.reliability import compute_reliability_indices
from core.test_statistics import compute_frequency_distribution, compute_standard_scores, compute_test_summary
from reports.excel_export import create_excel_report
from reports.word_export import create_word_report


def scores():
    return pd.DataFrame([[i]*5+[6-i] for i in [1,2,3,4,5]*4], columns=list("abcdef"))


@pytest.mark.parametrize("start", [0, 1])
def test_scale_and_real_exports(start):
    x = scores() + start - 1
    rel = compute_reliability_indices(x, list(x))
    assert rel["kr20"] is rel["kr21"] is None
    assert rel["cronbach_alpha"] == .75
    items, _ = compute_item_statistics(x, list(x), theoretical_min_item=start,
        theoretical_max_item=start+4, overall_alpha=rel["cronbach_alpha"])
    assert (items["Güçlük (p)"] == .5).all()
    assert items["D (%27)"].abs().max() <= 1
    assert "Alfa Artıyor" in items.iloc[-1]["Tanısal Bayrak"]
    summary = compute_test_summary(x.sum(axis=1), 6, 6*start, 6*(start+4))
    assert summary["mean_difficulty"] == .5
    assert summary["floor_pct"] == summary["ceiling_pct"] == 0
    book = load_workbook(create_excel_report(summary, items, rel))
    doc = Document(create_word_report(summary, items, rel))
    for rows in ([[str(v) for v in row] for sheet in book for row in sheet.values],
                 [[c.text for c in row.cells] for t in doc.tables for row in t.rows]):
        kr = [r[i+1] for r in rows for i, v in enumerate(r[:-1]) if "KR-20" in v]
        assert kr and all("Çok Kategorili" in value for value in kr)


def test_mixed_binary_and_invalid_scores():
    x = scores()
    x["a"] = x.a % 2
    lo = dict.fromkeys(x, 1)
    hi = dict.fromkeys(x, 5)
    lo["a"], hi["a"] = 0, 1
    tab, _ = compute_item_statistics(x, list(x), theoretical_min_item=lo, theoretical_max_item=hi)
    assert tab["Güçlük (p)"].between(0,1).all()
    assert compute_reliability_indices(x, list(x))["kr20"] is None
    assert compute_item_statistics(x, list(x))[0]["Güçlük (p)"].isna().all()
    y = scores().iloc[:,:5] % 2
    assert compute_reliability_indices(y,list(y))["kr20"] == 1
    x["a"] = "3,5"
    with pytest.raises(ValueError):
        compute_item_statistics(x,list(x))


def test_undefined_sem_and_d():
    x = scores()[list("abf")]
    rel = compute_reliability_indices(x, list(x))
    assert rel["cronbach_alpha"] < 0 and np.isnan(rel["sem"]) and np.isnan(rel["ci_95_margin"])
    for groups in ([1,1,2,2],[1,2,2,2]):
        y = pd.Series(groups)
        g = compare_test_scores_by_group(y.to_frame("g"), "g", y)
        assert np.isnan(g["cohens_d"]) and g["effect_size_interpretation"] is None


def test_valid_denominators_and_midrank():
    df = pd.DataFrame(dict(g=["A"]*6+["B"]*6, x=[1,1,1,0,None,None,0,0,0,1,0,0]))
    table,_ = compute_group_item_fairness(df,"g",["x"])
    assert table.iloc[0]["z Değeri"] == round((.75-1/6)/np.sqrt(.4*.6*(1/4+1/6)),4)
    s = pd.Series([1,1,2,3])
    assert compute_standard_scores(s)["percentile_rank"].tolist() == [25,25,62.5,87.5]
    assert compute_frequency_distribution(s)["Yüzdelik Sıra (PR)"].tolist() == [25,62.5,87.5]
    np.testing.assert_equal(circle_arc([0,2.5,5], [0,2.5,5], [0,5,10]), [0,5,10])


@pytest.mark.parametrize("encoding,n", [("cp1254",8300),("utf8",8191),("utf8",8192)])
def test_decode(encoding,n):
    head = "g;x\n" + "a;1\n"*((n-4)//4)
    head += " "*(n-len(head))
    df,_ = load_dataset((head+"Ş;3,5\nİ;4,5\n").encode(encoding), decimal=",",delimiter=";")
    assert df.g.iloc[-2:].str.strip().tolist() == ["Ş","İ"]
    assert df.x.iloc[-2:].tolist() == [3.5,4.5]


def test_sparse_workbook_refusal():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream,"w") as z:
        z.writestr("xl/worksheets/sheet1.xml", '<worksheet><dimension ref="A1:Z100000"/></worksheet>')
    with pytest.raises(ValueError,match="XLSX"):
        load_dataset(stream.getvalue(),file_type="xlsx")


def test_real_report_ignores_stale_summary():
    from streamlit.testing.v1 import AppTest
    x = scores()
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120)
    for k,v in dict(raw_df=x, item_cols=list(x), nav_page="7. Güvenirlik & Ölçme Hatası").items():
        app.session_state[k] = v
    app.run()
    assert not app.exception
    assert app.session_state["reliability_data"]["cronbach_alpha"] == .75
    app.session_state["item_cols"] = list("abf")
    app.session_state["nav_page"] = "10. Raporlama"
    app.run()
    assert not app.exception
    assert app.session_state["reliability_data"]["cronbach_alpha"] == -3
    assert len(app.session_state["item_summary"]) == 3


def test_exported_person_method_and_label_lifetime():
    from ui.presentation import _clean_csv, clean_frame
    from ui.i18n import _en
    header = "Birey,Yetenek (θ),Yöntem"
    assert _clean_csv(header+"\n1,0.1,EAP\n").splitlines()[0] == header
    assert "Yöntem" not in clean_frame(pd.DataFrame([[1, .1, "EAP"]], columns=header.split(",")))
    assert not hasattr(_en, "cache_info")


def test_exclusive_frequency_source_change(tmp_path):
    import hashlib
    from validation.source_reversal import original_bytes
    root = Path(__file__).resolve().parents[1]
    filename = "core/equating_ctt.py"
    original = original_bytes(root, filename)
    def blob(data):
        return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    assert blob(original) == "cb7df16a81e4fd8e621d076eb1c3600fb4dc5e17"
    altered = tmp_path / filename
    altered.parent.mkdir()
    altered.write_bytes((root / filename).read_bytes() + b"# mutation\n")
    assert blob(original_bytes(tmp_path, filename)) != blob(original)


def test_online_transport_reversal_is_exact():
    import hashlib
    from validation.targeted_fable.replay_amendment import restore
    raw = (Path(__file__).resolve().parents[1] / "core/reproducible.py").read_bytes()
    expected = "39e5cd66bd0f07dbf066afa366a23823bb54d782ce469551460f54cb08848e8e"
    assert hashlib.sha256(restore(raw)).hexdigest() == expected
    changed = raw.replace(b"timeout=90", b"timeout=91")
    assert hashlib.sha256(restore(changed)).hexdigest() != expected


def test_no_server_install_and_preserve_map_metadata():
    from ui.presentation import _wrap_button, _clean_csv
    def button(*args, **kwargs):
        return True
    assert not _wrap_button(button)(None, "TAM", key="mfrm_install_tam")
    assert _wrap_button(button)(None, "Run", key="mfrm_run")
    summary = "Model,Kestirim,Klasik ML model seçimi\n2PL,MAP,KAPALI (MAP)\n"
    assert _clean_csv(summary) == summary


def test_pcm_constraint_is_visible():
    from streamlit.testing.v1 import AppTest
    a = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120)
    df = scores() - 1
    a.session_state["nav_page"] = "MTK: Python mirt PCM"
    a.session_state["raw_df"] = df
    a.session_state["item_cols"] = list(df)
    a.run()
    assert not a.exception
    assert any("N(0, 1)" in e.value and "a = 1" in e.value for e in a.text)


def test_missing_tam_blocks_installer_without_stopping_navigation(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("PATH", "")
    script = Path(__file__).resolve().parents[1] / "app.py"
    a = AppTest.from_string(script.read_text(encoding="utf8") + '\nst.session_state["finished"] = True', default_timeout=120)
    a.session_state["nav_page"] = "MTK: Çok Yüzeyli Rasch (MFRM)"
    a.run()
    assert not a.exception and a.session_state["finished"]
    assert any("Rscript" in error.value for error in a.error)
    assert not any(button.key in {"mfrm_install_tam", "mfrm_run"} for button in a.button)


@pytest.mark.parametrize("broken", [False, True])
def test_standalone_recipe_restores_import_path(tmp_path, monkeypatch, broken):
    import sys
    from tests.test_reproducible import captured, sample
    from core.reproducible import bundle, python_code
    rec, _ = captured(sample())
    manifest = rec.manifest()
    if broken:
        manifest["calls"][0]["module"] = "_missing_replay_import"
    script = python_code(manifest)
    with zipfile.ZipFile(io.BytesIO(bundle(manifest, script))) as archive:
        archive.extractall(tmp_path)
    path = tmp_path / "analysis.py"
    monkeypatch.setattr(sys, "argv", [str(path)])
    prior = sys.path[:]
    def replay():
        exec(compile(script, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
    if broken:
        with pytest.raises(ModuleNotFoundError):
            replay()
    else:
        replay()
    assert sys.path == prior


def test_english_guide_translates_before_presentation_filtering():
    from streamlit.testing.v1 import AppTest
    a = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120)
    a.session_state["nav_page"] = "12. Kullanım Kılavuzu"
    a.session_state["_presentation_locale"] = "en"
    a.run()
    assert not a.exception
    guide = "\n".join(e.value for e in a.markdown)
    assert "Technical infrastructure" in guide and "polytomous models" in guide
    assert "Teknik Altyapı" not in guide and "Uygulamadaki temel görevi" not in guide
