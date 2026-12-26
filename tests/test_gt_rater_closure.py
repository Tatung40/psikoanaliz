"""Deterministic extension checks, separate from the archived decisions."""
import io
import numpy as np
import pandas as pd
import pytest
from core import rater_reliability as rr


def wide(x):
    f = pd.DataFrame(x, columns=[f"r{i}" for i in range(np.shape(x)[1])])
    f.insert(0, "id", [f"u{i}" for i in range(len(f))])
    return rr.from_wide(f, "id", list(f.columns[1:]))


def pairs(t):
    return wide(np.repeat(np.indices(np.shape(t)).reshape(2, -1).T, np.ravel(t), axis=0))


def test_mcnemar():
    assert rr.compute("mcnemar", pairs([[20, 3], [3, 15]])) == dict(chi2=0., df=1, p=1.)
    with pytest.raises(rr.RaterDataError):
        rr.compute("mcnemar", pairs([[12, 0], [0, 9]]))


def test_icc():
    d = pairs([[12, 0], [0, 9]])
    for key in (m for m in rr.METHODS if m.startswith("icc_")):
        r = rr.run(key, d)["shown"]
        assert r["estimate"] == 1 and not {"F", "p", "ci95"}.intersection(r)
        for x in (np.ones((6, 2)), [[1, 2], [3, 4]]):
            assert not rr.applicable(key, wide(x))[0]
    x = wide([[i, i+1] for i in range(6)])
    assert rr.compute("icc_2_1", x)["estimate"] == pytest.approx(7/8)
    assert "F" in rr.compute("icc_1_1", x)


def test_isolation():
    from ui.rater_reliability_view import _run_selected
    d = wide([[1, 1], [2, 2], [2, 2]])
    done, failed = _run_selected(["mcnemar", "percent_agreement"], d)
    assert failed["mcnemar"] and done["percent_agreement"]["shown"]["estimate"] == 1
    assert not rr.applicable("kripp_nominal", wide([[1, 1], [1, 1], [2, None]]))[0]


def test_csv():
    from ui.rater_reliability_view import _csv
    frame = pd.DataFrame({"=title": ["=1+1", " +1", "-1", "\t@cmd"], "n": [-3]*4})
    raw = _csv(frame)
    result = pd.read_csv(io.BytesIO(raw))
    assert raw.startswith(b"\xef\xbb\xbf") and result.columns[0].startswith("'")
    assert result.iloc[:, 0].str.startswith("'").all() and result.n.eq(-3).all()
    assert frame.iloc[0, 0] == "=1+1"


def test_single_facet():
    from core.generalizability_advanced import d_study
    a = dict(settings={"design": "p x r"}, counts={"p": 25, "r": 3},
             status="LIBRARY TESTED", variance=pd.DataFrame(
                 {"coefficient_variance": [1, .25, .5]}, index=["p", "r", "p:r"]))
    frame = d_study(a, {"p": [25], "r": [1, 3]})
    np.testing.assert_allclose(frame["rho^2"], [1/1.5, 1/(1+.5/3)])
    np.testing.assert_allclose(frame["phi^2"], [1/1.75, 1/1.25])
    for bad in (0, False, 1.5, 101):
        with pytest.raises(ValueError):
            d_study(a, {"p": [25], "r": [bad]})


def test_cut_adjusts_distance_only():
    from core.generalizability_advanced import phi_cut
    assert phi_cut(1, .25, 3, 3) == .8
    assert phi_cut(1, .25, 3, 3, .25) == .75
    for x in (1, 2, -1, float("nan")):
        with pytest.raises(ValueError):
            phi_cut(1, .25, 3, 3, x)


def test_unreleased_linearizations():
    from core import rater_uncertainty as u
    for method in u.METHODS:
        data = wide([[1,2],[3,2],[3,3],[4,4],[4,4],[4,2]])
        result = rr.run(method, data)
        assert result["result"]["se"] > 0 and len(result["result"]["ci95"]) == 2
        assert not {"se","ci95"}.intersection(result["shown"])
    assert u.for_data("kripp_interval", wide([[1,2],[None,2],[None,1]])) is None
    assert u.for_data("percent_agreement", wide([[2,2],[1,1]])) is None


def test_permutation_source():
    from ui.rater_reliability_view import _result_row
    out = rr.run("kendall_w", wide([[1,1],[2,2],[3,2],[4,3],[5,5]]))
    assert "9999" in out["shown"]["p_method"]
    assert "permütasyon" in _result_row(out)["Test"]


def test_physical_face_and_rejections():
    from core.generalizability_face import verify
    x = np.array([[-1., 1.], [2., 2.], [3., 5.], [7., 5.], [9., 7.]])
    frame = pd.DataFrame({"p": np.repeat(np.arange(5), 2), "i": np.tile([0, 1], 5), "score": x.ravel()})
    sigma = x.var()
    e = ((x-x.mean(axis=1, keepdims=True))**2).sum()/5
    v = {"p": (x.mean(axis=1).var(ddof=1)-e/2)/sigma, "i": 0., "p:i": e/sigma}
    candidate = dict(regular=True, zero=["i"], logLik=-1., variance=v)
    def check(c, rank=1.):
        return verify(frame, list(v), -1., c, rank)
    assert check(candidate)["passed"]
    assert not check(candidate, 0.)["passed"]
    assert not check(dict(candidate, logLik=-2.))["passed"]
    assert not check(dict(candidate, variance={**v, "p": 0.}))["passed"]
    assert not check(dict(candidate, variance={**v, "p": .5*v["p"]}))["passed"]
    assert not check(dict(candidate, regular=False))["passed"]


def test_reduced_support_and_permutation():
    t = np.array([[20,8,0,0],[3,15,0,0],[0,0,18,9],[0,0,2,9]])
    w = 25/11 + 49/11
    for key,expected in (("stuart_maxwell",w),("bhapkar",w/(1-w/t.sum()))):
        for order in ([0,1,2,3],[1,3,0,2]):
            s = rr.run(key,pairs(t[np.ix_(order,order)]))["shown"]
            assert s["df"] == s["reduced_support"] == 2
            assert s["chi2"] == pytest.approx(expected, abs=1e-12)


def test_localized_page_and_exports():
    from zipfile import ZipFile
    from docx import Document
    from openpyxl import load_workbook
    from streamlit.testing.v1 import AppTest
    a = AppTest.from_string("from ui.rater_reliability_view import render\nrender()", default_timeout=120)
    a.session_state["raw_df"] = pd.DataFrame({"id":["=1+1","b","c","d"], "A":[1,1,2,2], "B":[1,1,2,2]})
    a.session_state["rr_source"] = dict(kind="platform")
    a.session_state["rr_methods"] = ["percent_agreement", "icc_2_1", "mcnemar"]
    a.run()
    a.button(key="rr_run").click().run()
    for language, note in (("tr","ICC hata"), ("en","ICC error")):
        a.session_state["_presentation_locale"] = language
        a.run()
        assert not a.exception
        saved = a.session_state["rr_results"]
        assert "mcnemar" in saved["failed"] and "F" not in saved["out"]["icc_2_1"]["shown"]
        assert "se" not in saved["out"]["percent_agreement"]["shown"]
        files = saved["exports"]
        with ZipFile(io.BytesIO(files["puanlayici_guvenirligi.zip"])) as archive:
            for key in ("bulgular.csv", "bulgular.xlsx", "rapor.docx"):
                assert archive.read(key) == files[key]
        book = load_workbook(io.BytesIO(files["bulgular.xlsx"]))
        assert all(c.data_type != "f" for s in book for row in s.rows for c in row)
        word = Document(io.BytesIO(files["rapor.docx"]))
        assert any(note in p.text for p in word.paragraphs), [p.text[:45] for p in word.paragraphs]


def test_runtime_carries_both_extension_sources_once():
    from hashlib import sha256
    from zipfile import ZipFile
    from core import reproducible
    calls = [dict(module="core.generalizability_advanced", function="analyze"),
             dict(module="core.rater_reliability", function="run")]
    hashes = reproducible.runtime_hashes(calls)
    with ZipFile(io.BytesIO(reproducible.bundle(dict(packages={}, calls=calls, runtime_sha256=hashes), ""))) as z:
        for name in ("core/generalizability_face.py", "core/rater_uncertainty.py",
                     "scripts/gtheory_reml.R", "validation/rater_reliability/evidence.json"):
            key = "runtime/" + name
            assert z.namelist().count(key) == 1
            assert sha256(z.read(key)).hexdigest() == hashes[name]
