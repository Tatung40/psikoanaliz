"""Equating & linking: archived independent R evidence, invariances, refusals, UI/export workflows and caching."""
import io, json, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd, pytest

ROOT = Path(__file__).resolve().parents[1]
EQ = ROOT / "validation/equating"
sys.path.insert(0, str(EQ))
from core import equating_ctt as C, equating_irt as I
import compare_ctt, compare_irt

RUN = EQ / "r_reference_run_46173780153.txt"
KNOWN_NOT_CERTIFIED = {"ctt_eg_equipercentile_loglinear3"}  # R-default glm stopping; see high-precision reference


def test_ctt_matches_archived_r_equate():
    R = compare_ctt.refs(RUN)
    for k, v in compare_ctt.python_results().items():
        if k not in R:  # newer methods are referenced by the gap-closure run
            continue
        d = float(np.max(np.abs(np.asarray(v) - np.asarray(R[k]["yx"], float))))
        if k in KNOWN_NOT_CERTIFIED:
            assert d > compare_ctt.TOL  # negative evidence stays negative; scope labels reflect it
        else:
            assert d <= compare_ctt.TOL, (k, d)


def test_irt_matches_archived_r_plink():
    import subprocess
    out = json.loads(subprocess.run([sys.executable, str(EQ / "compare_irt.py"), str(RUN)], capture_output=True, text=True, check=True).stdout)
    for key, res in out.items():
        for part, v in res.items():
            if not isinstance(v, dict) or "status" not in v:
                continue
            if key in ("plink_dich_1PL_equate", "plink_poly_PCM_equate"):  # plink free-A rescale keeps a=1: inconsistent; withheld
                assert v["status"] == "FAIL"
            else:
                assert v["status"] == "PASS", (key, part, v)
    assert json.loads((EQ / "evidence_irt.json").read_text()) == out  # archived evidence regenerates exactly


def test_identity_and_known_transformation():
    f = C.freq(np.r_[np.arange(21), np.arange(5, 15)], 20)
    for t in C.TYPES:  # equate rounds percentile ranks to 1e-10, so identity holds to ~1e-9 for equipercentile
        assert np.allclose(C.equate_groups(f, f, t)["yx"], np.arange(21), atol=1e-12 if t != "equipercentile" else 1e-8), t
    d = pd.read_csv(EQ / "fixtures/irt_dich.csv"); y = d[d.form == "Y"]
    Y = [I.Item("drm", [a, b, c], i) for a, b, c, i in zip(y.a, y.b, y.c, y.item)]
    A, B = 1.3, -.4
    X = [I.Item("drm", [i.p[0] * A, (i.p[1] - B) / A, i.p[2]], i.id) for i in Y]  # exact X-scale version of Y
    th = np.linspace(-4, 4, 41); w = np.exp(-th ** 2 / 2)
    for m, v in I.link(X, Y, th, w).items():
        assert abs(v["A"] - A) < 1e-6 and abs(v["B"] - B) < 1e-6, m
    t = I.true_score([i.to_base(A, B) for i in X], Y)
    inner = slice(int(np.ceil(sum(i.p[2] for i in Y))) + 1, len(Y))
    assert np.allclose(t["y_equivalent"][inner], t["score"][inner], atol=1e-8)


def test_refusals():
    with pytest.raises(ValueError): C.freq([1, 2, 21], 20)
    with pytest.raises(ValueError): C.freq([1, 2.5], 20)
    with pytest.raises(ValueError): C.freq([1, np.nan], 20)
    with pytest.raises(ValueError): C.equate_groups(np.r_[0, 10, 0], np.r_[1, 1, 1], "linear")  # zero variance
    tx = np.zeros((3, 3)); tx[0, 0] = tx[1, 1] = tx[2, 0] = 5; ty = np.zeros((3, 3)); ty[0, 2] = ty[1, 1] = ty[2, 0] = 5
    with pytest.raises(ValueError): C.neat(tx, ty, "equipercentile", "frequency estimation")  # unobserved anchor score
    with pytest.raises(ValueError): C.neat(tx, ty, "equipercentile", "tucker")
    with pytest.raises(ValueError): I.Item("grm", [1, .5, .2])  # non-increasing thresholds
    a = [I.Item("gpcm", [1, 0, .5], "C1"), I.Item("drm", [1, 0], "C2")]
    b = [I.Item("gpcm", [1, 0, .5, 1], "C1"), I.Item("drm", [1, 0], "C2")]
    with pytest.raises(ValueError): I.anchors(a, b)  # category count differs
    with pytest.raises(ValueError): I.anchors(a[:1], b[:1])  # < 2 anchors
    n = [I.Item("nrm", [0, 1, 0, .2], "N1")]
    with pytest.raises(ValueError): I.true_score(n, n)
    with pytest.raises(ValueError): I.observed_score(n, n, (np.zeros(1), np.ones(1)), (np.zeros(1), np.ones(1)))


def test_ui_refusals_and_scope():
    from ui import equating_view as V
    eg = pd.read_csv(EQ / "fixtures/ctt_eg.csv")
    with pytest.raises(ValueError, match="farklı puan"): V.ctt_compute(eg, "EG", "mean", None, None, None, 20, 25, None)
    ne = pd.read_csv(EQ / "fixtures/ctt_neat.csv")
    with pytest.raises(ValueError, match="dış çapa"): V.ctt_compute(ne, "NEAT", "linear", "levine", .5, None, 20, 20, 8, internal=False)
    r = V.ctt_compute(ne, "NEAT", "equipercentile", "frequency estimation", .5, None, 20, 20, 8)
    assert r["meta"]["Bilimsel durum"].startswith("LIMITED EVIDENCE")
    assert "NRM" in V.WITHHELD and "Standart hatalar, güven aralıkları, bootstrap" in V.WITHHELD


def _app(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.session_state["nav_page"] = page
    at.run()
    return at


def test_actual_ui_exports_cache_and_session_isolation(monkeypatch):
    from docx import Document
    import ui.equating_view as V
    calls = {"fig": 0, "compute": 0}
    fig, comp = V._figure, V.ctt_compute
    monkeypatch.setattr(V, "_figure", lambda *a: (calls.__setitem__("fig", calls["fig"] + 1), fig(*a))[1])
    monkeypatch.setattr(V, "ctt_compute", lambda *a, **k: (calls.__setitem__("compute", calls["compute"] + 1), comp(*a, **k))[1])
    at = _app("Test Eşitleme: KTK")
    at.selectbox(key="eq_ctt_design").set_value("Ortak test ile denk olmayan gruplar (NEAT)").run()
    at.button(key="eq_ctt_run").click().run(); assert not at.exception
    assert calls == {"fig": 1, "compute": 1}
    entry = at.session_state[V.KEY]["Test Eşitleme: KTK"]; b = entry["bundle"]
    for _ in range(2):
        at.run()
    assert calls == {"fig": 1, "compute": 1} and at.session_state[V.KEY]["Test Eşitleme: KTK"]["bundle"] is b
    text = "\n".join(p.text for p in Document(io.BytesIO(b["docx"])).paragraphs)
    status = entry["result"]["meta"]["Bilimsel durum"]
    assert status in text and "WITHHELD" in text
    sheets = pd.read_excel(io.BytesIO(b["xlsx"]), sheet_name=None)
    assert "Kapsam" in sheets and status in sheets["Kapsam"].to_string()
    assert status.encode() in b["manifest"] and b"Puan d" in b["csv"]
    with zipfile.ZipFile(io.BytesIO(b["zip"])) as z:
        assert {"sonuclar.csv", "sonuclar.xlsx", "akademik_rapor.docx", "grafik.png", "manifest.json"} <= set(z.namelist())
    at.slider(key="eq_ctt_w1").set_value(.3).run()  # result-affecting input invalidates
    assert calls == {"fig": 2, "compute": 2}
    other = _app("Test Eşitleme: KTK")
    assert V.KEY not in other.session_state  # independent session sees nothing


def test_failed_analysis_is_not_cached():
    import ui.equating_view as V
    at = _app("Test Eşitleme: KTK")
    at.selectbox(key="eq_ctt_type").set_value("mean").run()
    at.button(key="eq_ctt_run").click().run()
    assert not at.exception and any("reddedildi" in e.value for e in at.error)
    assert "Test Eşitleme: KTK" not in (at.session_state[V.KEY] if V.KEY in at.session_state else {})


@pytest.mark.parametrize("family", ["GRM", "GPCM", "PCM (A=1)", "Karma format (3PL + GPCM)"])
def test_actual_irt_equating_ui(family):
    at = _app("Test Eşitleme: MTK Puan Eşitleme")
    at.selectbox(key="eq_irt_family_True").set_value(family).run()
    at.button(key="eq_irt_run_True").click().run()
    assert not at.exception and not at.error
    assert any("NUMERICALLY CERTIFIED" in s.value for s in at.success)
    assert len(at.get("download_button")) >= 6
