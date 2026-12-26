"""The opt-in person options in the running application: default refusal, both languages and every export."""
import io
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from docx import Document
from tests.test_polytomous_person_methods import archive

ROOT = Path(__file__).resolve().parents[1]
ADDED = {"MLE": ("MLE sınıfı", "MLE θ (sınırsız)", "MLE SH (sınırsız)"),
         "WLE": ("WLE mod denetimi", "WLE θ (doğrulanmış)", "WLE SH (doğrulanmış)", "WLE konum hatası sınırı")}


def page(model, data, locale="tr", **state):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=170)
    name = "MTK: Python mirt " + model if model != "RSM" else state.pop("nav")
    for k, v in dict(raw_df=data, scored_df=data.copy(), item_cols=list(data.columns), id_col=None, group_col=None,
                     is_dichotomous=False, nav_page=name, _presentation_locale=locale).items():
        app.session_state[k] = v
    return app.run()


def intact(app):
    """Derived-score options never withdraw the Word report or the replay code of the calibration."""
    page = app.session_state["nav_page"]
    return not app.session_state["_repro_pages"][page].errors and page in app.session_state["_academic_history"]


def masked(data):
    x = data.astype(float).copy()
    for j, c in enumerate(x):
        x.loc[(np.arange(len(x)) + 2 * j) % 9 == 0, c] = np.nan
    return x


@pytest.mark.parametrize("locale", ["tr", "en"])
def test_masked_total_needs_the_declaration_and_reaches_every_export(locale):
    data, *_ = archive("PCM", python=True); app = page("PCM", masked(data), locale)
    app.radio(key="python_mirt_person_method_PCM").set_value("EAPsum").run()
    box = app.checkbox(key="mask_declared_PCM")
    assert not box.value and ("declare" in box.label) == (locale == "en")
    app.button(key="python_mirt_start_PCM").click().run()
    assert not app.exception and any(("eksiksiz yanıt" if locale == "tr" else "complete") in w.value for w in app.warning)
    assert not any("KKT artık" in d.value or "KKT residual" in d.value for d in app.dataframe)
    app.checkbox(key="mask_declared_PCM").check().run()
    assert not app.exception and not app.error and any(len(d.value) == len(data) and d.value.iloc[:, 3].notna().all() for d in app.dataframe)
    assert intact(app)
    files = app.session_state["python_mirt_fit_PCM"]["masked_exports"]
    with zipfile.ZipFile(io.BytesIO(files["zip"])) as z:
        people = pd.read_csv(z.open("Kisi_Yetenekleri.csv")); meta = json.loads(z.read("manifest.json"))
    assert people["Yetenek (θ)"].notna().all() and (people["Yöntem"] == "EAPsum").all() and "beyan" in meta["Eksiklik beyanı"]
    assert people["Belirsizlik türü"].str.contains("posterior SS; örnekleme SH değil").all()
    sheet = pd.read_excel(io.BytesIO(files["xlsx"]), sheet_name="Kisi_Yetenekleri")
    np.testing.assert_allclose(sheet["Yetenek (θ)"], people["Yetenek (θ)"], rtol=0, atol=1e-12)
    text = [c.text for t in Document(io.BytesIO(files["docx"])).tables for row in t.rows for c in row.cells]
    assert "Eksiklik beyanı" in text and "EAPsum" in text


@pytest.mark.parametrize("model", ["GRM", "NRM"])
def test_mode_check_adds_columns_without_changing_scores(model, monkeypatch):
    import mirt
    from ui import irt_python_library_view as view
    data, out, *_ = archive(model, python=True); calls = []
    if model == "NRM":
        data = data.replace({0: "A", 1: "B", 2: "C", 3: "D"})
    monkeypatch.setattr(mirt, "fit_mirt", lambda *a, **k: calls.append(k) or out.fit)
    for name in ("_charts", "_polytomous_inference"):
        monkeypatch.setattr(view, name, lambda *a, **k: None)
    app = page(model, data); app.button(key="python_mirt_start_" + model).click().run()
    people = lambda: next(d.value for d in app.dataframe if "KKT artık" in d.value)
    for method in ("MLE", "WLE"):
        app.radio(key="python_mirt_person_method_" + model).set_value(method).run()
        boxes = [c for c in app.checkbox if c.key == "person_modes_" + model]
        if (model, method) == ("GRM", "WLE"):
            assert not boxes; continue                 # no proof exists for the GRM weighted likelihood
        before = people(); assert intact(app)
        assert not boxes[0].value and not set(ADDED[method]) & set(before)
        app.checkbox(key="person_modes_" + model).check().run(); after = people()
        assert not app.exception and intact(app) and set(ADDED[method]) <= set(after)
        pd.testing.assert_frame_equal(after[before.columns], before)
        doc = Document(io.BytesIO(app.session_state["_academic_history"]["MTK: Python mirt " + model]["docx"]))
        assert any(ADDED[method][0] in c.text for t in doc.tables for row in t.rows for c in row.cells)
        app.checkbox(key="person_modes_" + model).uncheck().run()
    assert len(calls) == 1


def test_rsm_page_offers_both_options():
    rng = np.random.default_rng(5); d = np.linspace(-1.2, 1.2, 6)[:, None] + [-1., .1, .9]
    t = 1.4 * rng.standard_normal(260); e = np.cumsum(np.concatenate([np.zeros((260, 6, 1)), t[:, None, None] - d], axis=2), axis=2)
    p = np.exp(e - e.max(2, keepdims=True)); p /= p.sum(2, keepdims=True)
    x = pd.DataFrame((rng.random((260, 6, 1)) > np.cumsum(p, 2)).sum(2).clip(0, 3), columns=[f"R{j}" for j in range(6)])
    app = page("RSM", masked(x), nav="MTK: RSM"); app.button(key="rsm_run").click().run()
    assert not app.exception and app.session_state["rsm_request"]["result"]["fit"]["converged"]
    table = lambda key: next(v["table"] for k, v in app.session_state["rsm_request"]["conditional_person_cache"].items() if k[0] == key)
    app.radio(key="rsm_person_method").set_value("EAPsum").run()
    assert not app.exception and any("doğrulanmadı" in e.value for e in app.error)
    app.checkbox(key="mask_declared_RSM").check().run()
    assert not app.exception and not app.error and intact(app) and table("EAPsum")["Yetenek (θ)"].notna().all()
    app.radio(key="rsm_person_method").set_value("EAP + WLE").run(); app.checkbox(key="person_modes_RSM").check().run()
    assert intact(app); q = table("EAP + WLE"); done = q["WLE θ (doğrulanmış)"].notna()
    assert not app.exception and done.mean() > .95 and abs(q["WLE θ"] - q["WLE θ (doğrulanmış)"])[done].max() < 1e-9
    app.radio(key="rsm_person_method").set_value("MLE").run()
    assert not app.exception and table("MLE")["MLE sınıfı"].isin(["Sonlu ve tek", "Sonlu MLE yok (−∞)", "Sonlu MLE yok (+∞)"]).all()


def test_replay_package_reproduces_the_declared_and_checked_tables(monkeypatch, tmp_path):
    import sys
    import mirt
    from core import reproducible as base
    from ui import irt_python_library_view as view
    from ui.reproducible_capture import begin, bundle, python_code, replay_manifest
    data, out, *_ = archive("PCM", python=True); x = masked(data).to_numpy()
    monkeypatch.setattr(mirt, "fit_mirt", lambda *a, **k: out.fit); monkeypatch.setattr(view.st, "session_state", {})
    recorder = begin("person-options-replay")
    try:
        fit = base.public_call("core.irt_python_mirt_adapter", "fit_python_mirt", data.to_numpy(), model="PCM", n_categories=4)
        saved = dict(key=("replay",), outcome=fit)
        total = view._person_table(saved | dict(person_options=dict(mask_declared=True)), x, "PCM", method="EAPsum")
        people = view._person_table(saved | dict(person_options=dict(modes=True)), x, "PCM", method="MLE")
    finally:
        base.finish()
    manifest = replay_manifest(recorder); assert not manifest["unsupported"], manifest["unsupported"]
    code = python_code(manifest); assert "irt_person_modes" in code and "noninformative_mask_declared" in code
    with zipfile.ZipFile(io.BytesIO(bundle(manifest, code))) as z:
        z.extractall(tmp_path)
    script = tmp_path / "analysis.py"; script.write_text(code); monkeypatch.setattr(sys, "argv", [str(script)])
    space = {"__name__": "__main__", "__file__": str(script)}; exec(compile(code, str(script), "exec"), space)
    found = [v for v in space["results"] if isinstance(v, pd.DataFrame)]
    for expected in (total, people):
        assert any(list(v) == list(expected) and v.equals(expected) for v in found)
