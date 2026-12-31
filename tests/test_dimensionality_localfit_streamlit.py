"""AppTest: iki yeni ekran çalışır, analiz eder ve indirme düğmeleri üretir."""
import io
import re
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from streamlit.testing import v1 as st_testing

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _app(df, page):
    at = st_testing.AppTest.from_file(APP, default_timeout=180)
    at.session_state["raw_df"] = df
    at.session_state["scored_df"] = df.copy()
    at.session_state["item_cols"] = list(df.columns)
    at.session_state["id_col"] = None
    at.session_state["group_col"] = None
    at.session_state["is_dichotomous"] = True
    at.session_state["nav_page"] = page
    return at


def _data(n=500, k=8, seed=2):
    rng = np.random.default_rng(seed)
    th = rng.normal(size=n)
    p = 1 / (1 + np.exp(-1.5 * (th[:, None] - np.linspace(-1, 1, k))))
    return pd.DataFrame((rng.random(p.shape) < p).astype(float), columns=[f"M{i+1}" for i in range(k)])


def _run(page, run_key):
    at = _app(_data(), page)
    at.run(); assert not at.exception
    assert any(b.key == "nav_Boyutluluk ve Faktör Analizi" for b in at.button)   # menu entry: Boyutluluk ve Model Varsayımları
    next(b for b in at.button if b.key == run_key).click()
    if run_key == "dim_run":
        at.number_input(key="dim_reps").set_value(10)
    at.run(); assert not at.exception
    assert not at.error
    assert len(at.get('download_button')) >= 5
    prefix='dim' if run_key=='dim_run' else 'lf'
    result=at.session_state[prefix+'_result'];key=at.session_state[prefix+'_key']
    original=at.session_state['scored_df'].copy()
    changed=original.copy();changed.iloc[0,0]=1-changed.iloc[0,0]
    at.session_state['scored_df']=changed;at.run()
    assert not at.exception and not at.get('download_button') and prefix+'_result' not in at.session_state
    at.session_state['scored_df']=original
    at.session_state[prefix+'_result']=result;at.session_state[prefix+'_key']=key
    at.run();assert len(at.get('download_button')) >= 5
    if prefix=='dim':at.selectbox(key='dim_rot').set_value('varimax').run()
    else:at.selectbox(key='lf_model').set_value('3PL').run()
    assert not at.exception and not at.get('download_button') and prefix+'_result' not in at.session_state
    # Restore a valid cached result for the caller's existing output assertions.
    if prefix=='dim':at.selectbox(key='dim_rot').set_value('promax')
    else:at.selectbox(key='lf_model').set_value('2PL')
    at.session_state[prefix+'_result']=result;at.session_state[prefix+'_key']=key
    at.run()
    return at


def test_dimensionality_page():
    at = _run("Boyutluluk ve Faktör Analizi", "dim_run")
    assert any("Paralel analiz" in m.label for m in at.metric)


def test_local_fit_page():
    at = _run("Yerel Bağımsızlık ve Madde Uyumu", "lf_run")
    assert any("Ortalama Q3" in m.label for m in at.metric)


PAGE_LOCAL = "Yerel Bağımsızlık ve Madde Uyumu"


def _shown(at):
    return [e.value for e in at.markdown] + [e.value for e in at.caption]


def _titles(at):
    return [e.label for e in at.expander]


def _graded(missing=0.):
    from validation.polytomous_local_fit.fixtures import responses
    x = responses("GRM", (500, (2, 3, 5, 4, 3, 4), (.9, 1.8), 0., missing, 0.), 7)
    return pd.DataFrame(x, columns=[f"M{j + 1}" for j in range(6)])


def test_local_fit_supports_polytomous_data_without_dichotomizing():
    from core import local_fit_polytomous as L
    df = _graded()
    at = _app(df, PAGE_LOCAL).run()
    assert not at.exception and not at.error and "lf_result" not in at.session_state      # nothing runs by itself
    assert at.selectbox(key="lf_model_ordered").options[0].endswith("(GRM)") and len(at.selectbox(key="lf_model_ordered").options) == 5
    for model in ("GPCM", "GRM"):
        at.selectbox(key="lf_model_ordered").set_value(model).run()
        assert "lf_result" not in at.session_state
        at.button(key="lf_run").click().run()
        assert not at.exception and not at.error
    headings = [h.value for h in at.subheader]
    assert headings.index("Yerel Bağımsızlık") < headings.index("Madde Uyumu")
    expected = L.run(df, "GRM", "WLE")
    frames = [d.value for d in at.dataframe]
    q3 = next(f for f in frames if "Düzeltilmiş Q3" in f and "LD-X²" not in f)
    np.testing.assert_allclose(q3["Q3"], expected["q3"]["pairs"]["Q3"], atol=1e-10)
    sx2 = next(f for f in frames if "S-X²" in f)
    np.testing.assert_allclose(sx2["S-X²"], expected["sx2"]["items"]["S-X²"], atol=1e-8)
    for frame in frames:                                           # no status, model or verdict columns
        assert not {"Model", "Durum", "Karar", "Sertifika", "Kanıt durumu"} & set(frame.columns)
    assert {"Düzeltilmiş Q3 ısı haritası", "Cramér V ısı haritası", "S-X² madde uyumu"} <= set(_titles(at))
    assert len(at.get("download_button")) >= 5
    assert at.session_state["_repro_history"].manifest()["status"] == "GENERATED / UNVERIFIED"


def test_rating_scale_item_fit_shows_the_conditional_p_without_df_and_rmsea():
    from core import local_fit_polytomous as L
    from validation.polytomous_local_fit.fixtures import responses
    df = pd.DataFrame(responses("RSM", (400, (4,) * 6, (1., 1.), 0., 0., 0.), 17), columns=[f"M{j + 1}" for j in range(6)])
    at = _app(df, PAGE_LOCAL).run()
    at.selectbox(key="lf_model_ordered").set_value("RSM").run()
    at.checkbox(key="lf_single").check().run()
    at.button(key="lf_run").click().run()
    assert not at.exception and not at.error
    text = " ".join(_shown(at))
    seed = int(re.search(r"rastgele sayı tohumu: (\d+)", text)[1])                       # shown, and enough to repeat the analysis
    fit = L.run(df, "RSM", "WLE", sx2_seed=seed, sx2_single=True)["sx2"]
    table, expected = next(d.value for d in at.dataframe if "S-X²" in d.value), fit["items"]
    assert list(table) == list(expected) == ["Madde", "S-X²", "Beklenen S-X²", "p (model)", "p (madde çıkarılınca model)", "p (madde)"]
    np.testing.assert_allclose(table[["S-X²", "Beklenen S-X²"]], expected[["S-X²", "Beklenen S-X²"]], atol=1e-8)
    tests = next(d.value for d in at.dataframe if "Sınanan varsayım" in d.value)
    for shown, p in [*zip(table["p (model)"], expected["p (model)"]), *zip(table["p (madde)"], expected["p (madde)"]), *zip(tests["p"], fit["tests"]["p"])]:
        assert p < .001 if "<" in shown else float(shown) == pytest.approx(p, abs=.00005001)             # the page writes p as text
    assert "uyumsuz olanın o madde olduğunu göstermez" in text and "Besag" in text and "LD p değerleri yaklaşık" in text
    assert "madde parametresi sayısı" not in text and "FDR" not in " ".join(table)
    call = next(c for c in at.session_state["_repro_history"].manifest()["calls"] if c["function"] == "run")
    arguments = {key: value for key, value in call["arguments"]["values"]}
    assert arguments["sx2_seed"] == seed and arguments["sx2_single"] is True                # the script repeats this analysis


def test_missing_responses_stop_only_sx2_on_the_page():
    at = _app(_graded(.06), PAGE_LOCAL).run()
    at.button(key="lf_run").click().run()
    assert not at.exception and any(m.label == "Ortalama Q3" for m in at.metric)
    assert any("S-X² eksiksiz yanıt gerektirir" in t for t in _shown(at)) and "S-X² madde uyumu" not in _titles(at)
    at.checkbox(key="lf_complete").check().run()
    at.button(key="lf_run").click().run()
    assert not at.exception and "S-X² madde uyumu" in _titles(at)
    assert any("tümüyle rastgele" in t for t in _shown(at))


def test_nominal_responses_offer_only_the_nominal_model():
    rng = np.random.default_rng(3)
    df = pd.DataFrame(np.array(list("ABCD"))[(rng.normal(size=(400, 1)) * np.linspace(.5, 1.5, 6) + rng.normal(size=(400, 6)) > 0) * 2
                                             + rng.integers(0, 2, (400, 6))], columns=[f"M{j + 1}" for j in range(6)])
    at = _app(df, PAGE_LOCAL).run()
    assert len(at.selectbox(key="lf_model_nominal").options) == 1 and not [w for w in at.selectbox if w.key == "lf_person"]
    at.button(key="lf_run").click().run()
    assert not at.exception and not at.error
    assert {"Q3 artık korelasyonları", "S-X² madde uyumu"}.isdisjoint(_titles(at)) and "LD-X² ve LD-G²" in _titles(at)
    assert sum("kategori puanlarına dayanır" in t or "toplam puana dayanır" in t for t in _shown(at)) == 2


def test_original_responses_are_used_only_when_asked_for():
    rng = np.random.default_rng(4)
    letters = pd.DataFrame(np.array(list("ABC"))[rng.integers(0, 3, (300, 5))], columns=[f"M{j + 1}" for j in range(5)])
    at = _app(letters, PAGE_LOCAL)
    at.session_state["scored_df"] = (letters == "A").astype(int)
    at.run()
    assert at.radio(key="lf_source").value == "Puanlanmış yanıtlar" and at.selectbox(key="lf_model").value == "2PL"
    at.radio(key="lf_source").set_value("Özgün yanıtlar").run()
    assert not at.exception and at.selectbox(key="lf_model_nominal").value == "NRM"


def test_binary_page_shows_the_numbers_of_the_binary_engine():
    from core import local_fit
    df = _data()
    at = _app(df, PAGE_LOCAL).run()
    at.button(key="lf_run").click().run()
    expected = local_fit.run(df, "2PL")
    frames = [d.value for d in at.dataframe]
    q3 = next(f for f in frames if "Düzeltilmiş Q3" in f and "LD-X²" not in f)
    assert (q3["Q3"].to_numpy() == expected["local"]["pairs"]["Q3"].to_numpy()).all()
    sx2 = next(f for f in frames if "S-X²" in f)
    assert (sx2["S-X²"].to_numpy() == expected["itemfit"]["S-X²"].to_numpy()).all()
    at.selectbox(key="lf_model").set_value("3PL").run()
    at.button(key="lf_run").click().run()
    assert not at.exception and not any(str(c).startswith("p") for d in at.dataframe for c in d.value.columns)


@pytest.mark.parametrize("dataset,button_first", [("local_152", "lf_complete"), ("irt_024", None)], ids=["GRM", "NRM"])
def test_word_report_and_downloaded_code_reproduce_the_page(dataset, button_first, tmp_path):
    import json, os, subprocess, sys, zipfile
    from core.reproducible import bundle, python_code
    from tests.test_reproducible_page_reruns import _state
    from tests.test_universal_academic_word import _assert_word
    at = st_testing.AppTest.from_file(APP, default_timeout=300)
    for key, value in _state(dataset, PAGE_LOCAL).items():
        at.session_state[key] = value
    if dataset == "irt_024":                                    # letters without a key: the nominal model
        at.session_state["scored_df"] = at.session_state["raw_df"].copy()
    at.run()
    if button_first:
        at.checkbox(key=button_first).check().run()
    at.button(key="lf_run").click().run()
    _assert_word(at, PAGE_LOCAL)
    manifest, stored = at.session_state["_repro_history"].manifest(), at.session_state["lf_result"][0]
    assert manifest["status"] == "GENERATED / UNVERIFIED"
    position = [c["function"] for c in manifest["calls"]].index("run")
    code = python_code(manifest)
    with zipfile.ZipFile(io.BytesIO(bundle(manifest, code))) as archive:
        archive.extractall(tmp_path)
    (tmp_path / "analysis.py").write_text(code + (
        f"\nr = results[{position}]\n" "import json\njson.dump(dict(loglik=r['fit']['loglik'], ld=r['ld']['pairs']['LD-X²'].tolist(),"
        " sx2=None if r['sx2'] is None else r['sx2']['items']['S-X²'].tolist()), open('out.json', 'w'))\n"))
    run = subprocess.run([sys.executable, "analysis.py"], cwd=tmp_path, env=dict(os.environ, PYTHONPATH=""), capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-2000:]
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["loglik"] == stored["fit"]["loglik"] and out["ld"] == stored["ld"]["pairs"]["LD-X²"].tolist()
    assert (out["sx2"] is None) == (dataset == "irt_024") and (out["sx2"] is None or out["sx2"] == stored["sx2"]["items"]["S-X²"].tolist())


def test_english_page_leaves_no_turkish_text():
    from ui.i18n import translate
    source = (Path(APP).parent / "ui/local_fit_view.py").read_text()
    import ast
    names = {"NAMES", "Q3_NOTE", "LD_NOTE", "SX2_NOTE", "CLOSED", "METHODS", "OBSERVED", "SCORED", "ORIGINAL"}
    for node in ast.parse(source).body:
        target = node.targets[0] if isinstance(node, ast.Assign) else None
        members = target.elts if isinstance(target, ast.Tuple) else [target]
        if any(getattr(m, "id", None) in names for m in members):
            value = ast.literal_eval(node.value)
            for text in (value.values() if isinstance(value, dict) else value if isinstance(value, tuple) else [value]):
                if text not in ("binary", "ordered", "nominal"):
                    assert translate(text, "en") != text, text


def test_exports_escape_item_labels_and_keep_inference_closed():
    import io,zipfile
    from openpyxl import load_workbook
    from ui.dimensionality_localfit_view import _safe,_xlsx,_zip,LOCAL_METHOD
    frame=pd.DataFrame({'=COLUMN':['=VALUE',None],'p':[float('nan'),float('nan')]},index=['=ITEM','normal'])
    safe=_safe(frame)
    assert safe.columns[0].startswith("'") and safe.index[0].startswith("'")
    book=_xlsx({'S-X2':frame});ws=load_workbook(io.BytesIO(book)).active
    assert all(c.data_type!='f' for row in ws for c in row)
    assert pd.read_excel(io.BytesIO(book)).p.isna().all()
    package=_zip({'report.xlsx':book,'report.csv':safe.to_csv().encode(),'METHOD.txt':LOCAL_METHOD.encode()})
    with zipfile.ZipFile(io.BytesIO(package)) as z:assert 'NOT CERTIFIED' in z.read('METHOD.txt').decode()
