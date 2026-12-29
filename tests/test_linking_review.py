"""Fixed-data regression suite. No new item fits, inference or coverage trials."""

import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

from core import equating_inputs as data
from reports import equating_report as report
from ui import equating_screen as screen, equating_view as view
from validation.linking_review.verify import verify

ROOT = Path(__file__).resolve().parents[1]


def test_independent_fixed_parameter_reference():
    cases = verify()
    assert len(cases) == 22
    assert set(cases.model) == {"4PL", "RSM"}


@pytest.mark.parametrize("internal", [True, False])
def test_levine(internal):
    ref = json.loads((ROOT / "validation/linking_review/levine.json").read_bytes())
    df = data._csv(screen._example("internal.csv" if internal else "ctt_neat.csv"))
    if internal:
        assert (df.total - df.anchor).between(0, 12).all()
    for how in ("mean", "linear", "true"):
        m = "levine true" if how == "true" else "levine"
        r = view.ctt_compute(df, "NEAT", "linear" if how == "true" else how, m, 0.5, None, 20, 20, 8, internal)
        np.testing.assert_allclose(
            r["tables"]["Puan dönüşüm tablosu"]["y_eşdeğeri"],
            ref[str(internal).upper() + " " + how],
            atol=1e-9,
            rtol=0,
        )


def forms(model):
    name = (
        model + ".csv"
        if model in ("4PL", "RSM")
        else "act_nrm_xy.csv"
        if model == "NRM"
        else "irt_dich.csv"
        if model in data.BINARY
        else "irt_poly.csv"
    )
    return data._csv(screen._example(name, model))


@pytest.mark.parametrize("model", data.BINARY + data.ORDINAL + ("MIXED", "NRM"))
def test_examples_and_eligible_methods(model):
    frames = (forms("3PL"), forms("GPCM")) if model == "MIXED" else (forms(model),)
    for method in data._methods(model):
        nominal = model == "NRM"
        r = view.direct_compute(frames, model, not nominal, method, False, "both")
        assert r["meta"]["A"] > 0 and np.isfinite(r["meta"]["B"])
        if model in data.FIXED:
            assert r["meta"]["A"] == 1
        tables = report.tables(r, "en")
        assert all(not f.empty for f in tables.values())
        assert ("Model" in tables["X · Original item parameters"]) == (model == "MIXED")
        assert ("Category probabilities" in tables) == nominal
        assert ("Test characteristic curves" in tables) != nominal
        assert not any(str(k).startswith("p0") for f in tables.values() for k in f)
        assert not any("NRM" in w for w in r["warnings"]) or nominal
        if not nominal:
            for key in ("True-score equating", "Observed-score equating"):
                assert np.isfinite(tables[key]["Y equivalent"]).all()
            assert tables["Y score distribution"]["g(y)"].sum() == pytest.approx(1)
        else:
            with pytest.raises(ValueError):
                view.direct_compute(frames, model, True, method, False, "both")


@pytest.mark.parametrize("model", ["1PL", "2PL", "3PL", "GRM", "GPCM", "PCM"])
def test_archived_full_covariance_examples(model):
    from core.equating_link_uncertainty import link

    packets = [
        view._numeric_packet(json.loads((screen.EXAMPLES / f"{model}_{f}.json").read_bytes())) for f in "XY"
    ]
    methods = (["mean (A=1)"] if model in ("PCM", "1PL") else []) + (
        [] if model == "1PL" else ["haebara", "stocking-lord"]
    )
    with pytest.raises(ValueError):
        link(*packets, methods[0])
    for m in methods:
        result = link(*packets, m, independent_forms_declared=True)
        tables = report.tables(result, "en")
        assert tables["Linking uncertainty"]["SE_B"].iloc[0] > 0
        C = tables["A/B covariance"][["A", "B"]].to_numpy()
        np.testing.assert_allclose(np.diag(C), tables["Linking uncertainty"][["SE_A", "SE_B"]].iloc[0] ** 2)
        assert np.linalg.eigvalsh(C).min() >= 0
        assert ("Conditional A/B region" in tables) == (model not in ("1PL", "PCM"))


@pytest.mark.parametrize("bad", [b"form,item,item\nX,01,3", b"a,b\n1", b"a,b\n1,2,3", b"a,b\n1,\x002"])
def test_strict_csv(bad):
    with pytest.raises(ValueError):
        data._csv(bad)


def test_no_guessing_or_automatic_model_conversion():
    assert data._csv(b"form,item\nX,01\nY,NA").item.tolist() == ["01", "NA"]
    x = forms("3PL")
    for m, f in [
        ("3PL", x.drop(columns="c")),
        ("2PL", x),
        ("1PL", x.assign(c=0)),
        ("3PL", x.assign(a=True)),
        ("3PL", x.assign(form="X")),
        ("3PL", x.assign(item="A")),
        ("3PL", x.assign(model="2PL")),
        ("3PL", x.assign(b=np.inf)),
        ("4PL", x.assign(d=x.c)),
        ("4PL", x),
        ("GRM", forms("GRM").assign(b2=-999)),
        ("RSM", forms("RSM").assign(tau1=0.01)),
        ("PCM", forms("PCM").drop(columns="b1")),
    ]:
        with pytest.raises(ValueError):
            data._forms(f, m)
    f = forms("RSM")
    f.loc[0, "tau2"] += 0.01
    with pytest.raises(ValueError):
        data._forms(f, "RSM")
    for frame in [
        pd.DataFrame({"x": [1], "y": [np.nan]}),
        pd.DataFrame({"x": [1], "y": [0.3]}),
        pd.DataFrame({"x": [-1], "y": [2]}),
        pd.DataFrame({"x": [True], "y": [2]}),
    ]:
        with pytest.raises(ValueError):
            data._scores(frame, "SG")


def test_degenerate_criterion_is_not_a_scale():
    f = forms("3PL")
    f.loc[f.form == "Y", "b"] = 2
    with pytest.raises(ValueError):
        view.direct_compute((f,), "3PL", False, "mean/sigma", False, "both")
    assert view.direct_compute((f,), "3PL", False, "mean/mean", False, "both")["meta"]["A"] > 0
    for m in ("haebara", "stocking-lord"):
        with pytest.raises(ValueError):
            view.direct_compute((forms("4PL").assign(b=1000.0),), "4PL", False, m, False, "both")
    with pytest.raises(ValueError):
        view.direct_compute(
            (forms("NRM").assign(**{"a" + str(j): 1 for j in range(1, 6)}),),
            "NRM",
            False,
            "haebara",
            False,
            "both",
        )


def test_export_formula_protection_preserves_signed_numbers():
    r = view.direct_compute((forms("4PL").replace("C1", "=1+1"),), "4PL", True, "mean/mean", False, "both")
    tabs = report.tables(r, "en")
    tabs["Anchor items"].iloc[0, 0] = "\t=1+1"
    b = report.bundle(
        dict(key="test", result=r),
        "Test Equating",
        {"File": "+example"},
        [],
        tabs,
        report.figure("equating", r, "en"),
        "en",
    )
    assert b"'\t=1+1" in b["csv"]
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(b["xlsx"]))
    assert wb["Scope"]["B2"].value == "'+example"
    assert not any(c.data_type == "f" for sh in wb for row in sh for c in row)
    assert wb["Anchor items"]["A2"].value == "'\t=1+1"
    with zipfile.ZipFile(io.BytesIO(b["zip"])) as z:
        assert z.read("sonuclar.xlsx") == b["xlsx"]
    assert any(
        c.data_type == "n" and c.value is not None and c.value < 0
        for row in wb["X · Original item parameters"]
        for c in row
    )


def test_fresh_and_changed_input_have_no_result():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.session_state["nav_page"] = screen.SCORE
    at.run()
    assert not at.exception and view.KEY not in at.session_state
    assert "eq_irt_run_True" not in [b.key for b in at.button]
    at.radio(key="eq_source_irt_True").set_value("example").run()
    assert view.KEY not in at.session_state
    at.button(key="eq_irt_run_True").click().run()
    assert view.KEY in at.session_state and not at.exception
    assert not any("NRM" in str(c.value) for c in at.warning)
    titles = [x.label for x in at.expander]
    assert "Test karakteristik eğrileri" in titles
    assert not any("Birey Parametreleri" in name for name in titles)
    at.selectbox(key="eq_irt_method_True_3PL").set_value("haebara").run()
    assert not at.exception and view.KEY not in at.session_state
    assert not any((b.key or "").startswith("eq_dl_") for b in at.get("download_button"))
    at.button(key="eq_model_True_RSM").click().run()
    assert not at.exception and view.KEY not in at.session_state
    assert at.selectbox(key="eq_irt_method_True_RSM").value == "mean (A=1)"


def test_independent_shift_comparisons():
    from validation.linking_review.verify import shifts

    rows = shifts()
    assert len(rows) == 18
    for k, b, y in rows:
        assert b <= (1e-6 if k.startswith("network") else 1e-5), (k, b)
        assert y <= (1e-6 if k.startswith("network") else 1e-4), (k, y)


def test_online_manifest_includes_actual_view_dependencies(tmp_path):
    """Online replay gets only the files named in runtime_sha256."""
    import hashlib
    import os
    import subprocess
    import sys
    from core.reproducible import begin, finish, runtime_hashes
    from ui.reproducible_capture import replay_manifest

    frame = data._csv(screen._example("irt_dich.csv", "3PL"))
    rec = begin("equating")
    try:
        view.direct_compute((frame,), "3PL", False, "stocking-lord", False, "both")
    finally:
        finish()
    files = replay_manifest(rec)["runtime_sha256"]
    assert "core/reproducible.py" in files
    assert "core/reproducible.py" not in runtime_hashes([])
    for name, digest in files.items():
        raw = (ROOT / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    subprocess.run(
        [sys.executable, "-c", "from ui.equating_view import direct_compute, ctt_compute"],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=""),
        check=True,
    )
