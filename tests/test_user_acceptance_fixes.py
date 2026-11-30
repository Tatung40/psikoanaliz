"""User-acceptance regressions (synthetic data only; no participant data is committed)."""
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
KEY = "EBDAC"


def mc_frame(n=60, seed=3):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.choice(list("ABCDE"), size=(n, len(KEY))), columns=[f"m{i+1}" for i in range(len(KEY))]).astype(object)
    x.iloc[0, 0] = np.nan; x.iloc[1, 1] = "H"; x.iloc[2, 2] = "H"
    return x


def page2(df, **state):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["raw_df"] = df; at.session_state["nav_page"] = "2. Veri Yükleme"
    for k, v in state.items(): at.session_state[k] = v
    return at.run()


def has_key_input(at, prefix="ak2"):
    return any(t.key == f"{prefix}_batch" for t in at.text_input)


def test_answer_key_input_appears_immediately_and_user_choice_overrides_detection():
    from ui.answer_key_view import BIN, MC, POLY
    df = mc_frame()
    at = page2(df)                                                    # fresh session: MC detected, key input visible
    assert not at.exception and at.session_state["data_format"] == MC and has_key_input(at)
    at.radio(key="data_format").set_value(BIN).run()
    assert not has_key_input(at) and at.session_state["data_format"] == BIN      # explicit choice persists on rerun
    at.run(); assert at.session_state["data_format"] == BIN
    at.radio(key="data_format").set_value(MC).run()
    assert has_key_input(at)                                          # same run, no second click/navigation
    binary = pd.DataFrame(np.random.default_rng(1).integers(0, 2, (40, 5)), columns=list("abcde"))
    at2 = page2(binary)
    assert at2.session_state["data_format"] == BIN and not has_key_input(at2)
    at2.radio(key="data_format").set_value(MC).run()                  # user override of detection
    assert has_key_input(at2) and at2.session_state["data_format"] == MC
    likert = pd.DataFrame(np.random.default_rng(2).integers(1, 6, (40, 4)), columns=list("abcd"))
    assert page2(likert).session_state["data_format"] == POLY


def test_answer_key_validation_invalid_codes_scoring_and_stale_key():
    df = mc_frame()
    at = page2(df)
    at.text_input(key="ak2_batch").set_value("EBDA").run(); at.button(key="ak2_apply").click().run()
    assert any("uzunluğu" in e.value for e in at.error) and not any(at.session_state["answer_key"].values())
    at.text_input(key="ak2_batch").set_value("EBDAX").run(); at.button(key="ak2_apply").click().run()
    assert any("A/B/C/D/E" in e.value for e in at.error)
    at.text_input(key="ak2_batch").set_value("E,B,D,A,C").run(); at.button(key="ak2_apply").click().run()
    assert "".join(at.session_state["answer_key"][c] for c in df.columns) == KEY
    at.button(key="ak2_score").click().run()                          # H codes: never silently reinterpreted
    assert any("A–E dışında" in e.value for e in at.error) and at.session_state["scored_df"] is None
    for policy, expect_na in (("missing", True), ("wrong", False)):
        at.radio(key="ak2_invalid").set_value(policy).run()
        at.checkbox(key="ak2_missing_zero").set_value(False).run()
        at.button(key="ak2_score").click().run()
        sc = at.session_state["scored_df"]
        assert pd.isna(sc.iloc[0, 0])                                 # blank response preserved as missing
        assert pd.isna(sc.iloc[1, 1]) == expect_na and (expect_na or sc.iloc[1, 1] == 0)
        raw = df.astype("string").apply(lambda c: c.str.upper())
        ok = raw.notna() & ~raw.eq("H")
        exp = pd.DataFrame({c: (raw[c] == k).astype(float) for c, k in zip(df.columns, KEY)})
        assert (sc.where(ok).fillna(-1) == exp.where(ok).fillna(-1)).all().all()   # independent re-scoring of valid cells
    other = mc_frame(seed=9)
    at.session_state["raw_df"] = other; at.run()                      # dataset replacement: stale key not applied
    assert not any(at.session_state["answer_key"].values())
    at.text_input(key="ak2_batch").set_value(KEY).run(); at.button(key="ak2_apply").click().run()
    at.session_state["item_cols"] = list(other.columns)[:4]; at.run()  # item change: incompatible key dropped
    assert not any(at.session_state["answer_key"].values()) and has_key_input(at)


def test_scoring_page_uses_the_same_component():
    df = mc_frame()
    at = AppTest.from_file(APP, default_timeout=120)
    for k, v in dict(raw_df=df, item_cols=list(df.columns), nav_page="3. Puanlama & Veri Hazırlama").items(): at.session_state[k] = v
    at.run()
    assert not at.exception and has_key_input(at, "ak3")


def test_rater_selector_lists_only_eligible_methods_and_drops_stale_selection():
    from ui.rater_reliability_view import eligible
    status = {"a": (True, ""), "b": (False, "x"), "c": (True, "")}
    assert eligible(["a", "b", "c"], status) == ["a", "c"]
    src = Path("ui/rater_reliability_view.py").read_text(encoding="utf-8")
    assert "⛔" not in src and "if m in ok_ids]" in src


def test_person_gate_checks_reported_grid_without_relaxing_tolerance():
    from core import irt_binary_persons as B
    assert B.QUADRATURE_TOL == 1e-6 and B.SCORING_VERSION.endswith("v4")
    src = Path(B.__file__).read_text(encoding="utf-8")
    assert "score(481)" in src and "delta > QUADRATURE_TOL" in src


def test_academic_docx_has_no_certification_or_technical_sections():
    from docx import Document
    from reports.academic_docx import standardize_document
    doc = Document()
    doc.add_heading("Bulgular", 1); doc.add_paragraph("Ortalama güçlük 0.42 bulunmuştur.")
    t = doc.add_table(rows=2, cols=3)
    for c, v in zip(t.rows[0].cells, ["Madde", "b", "Bilimsel durum"]): c.text = v
    for c, v in zip(t.rows[1].cells, ["m1", "0.10", "NOT CERTIFIED — x"]): c.text = v
    standardize_document(doc, method=str({"Model": "2PL", "Motor": "python_mirt", "max_iter": 500, "Kestirim": "ML"}),
                         warnings=["Python mirt 1.2.0 sertifikasız; bağımsız doğrulama yok.", "12 kişi tam puan aldı; θ sınırda kestirilir."])
    text = "\n".join(p.text for p in doc.paragraphs) + "\n".join(c.text for tb in doc.tables for r in tb.rows for c in r.cells)
    assert "Ortalama güçlük 0.42" in text and "12 kişi tam puan aldı" in text and "Model: 2PL; Kestirim: ML" in text
    assert not re.search(r"CERTIFIED|sertifika|Python mirt|python_mirt|max_iter|Tekrarlanabilirlik|Rapor standardı|Bilimsel durum", text)


@pytest.mark.parametrize("model", ["1PL", "2PL"])
def test_1pl_2pl_person_eap_uses_verified_fscores_and_matches_independent_quadrature(model):
    """1PL/2PL persons use the same mirt.fscores GH241 path as 3PL/4PL (not the [-4,4] plotting grid);
    same-parameter EAP agrees with an independent fine rectangular N(0,1) quadrature on [-6,6] within 1e-3."""
    pytest.importorskip("mirt")
    from core.irt_python_mirt_adapter import fit_python_mirt
    from core.irt_python_mirt_report import build_report
    from core.irt_binary_persons import binary_person_abilities
    rng = np.random.default_rng(7); n, k = 400, 10
    th = rng.normal(size=n); a = rng.uniform(.7, 2, k) if model == "2PL" else np.full(k, 1.2); b = np.linspace(-1.5, 1.5, k)
    x = (rng.random((n, k)) < 1 / (1 + np.exp(-a * (th[:, None] - b)))).astype(int)
    x[0] = 0; x[1] = 1                                                     # extreme response patterns
    o = fit_python_mirt(x, model=model, n_quadpts=61, common_discrimination=(model == "1PL"))
    p = build_report(o, model=model, items=[f"m{j}" for j in range(k)], theta=np.linspace(-4, 4, 161)).parameters
    people = binary_person_abilities(o, x)
    assert len(people) == n and list(people["Birey"]) == list(range(1, n + 1)) and "mirt.fscores" in people["Yöntem"][0]
    grid = np.linspace(-6, 6, 2401)
    P = 1 / (1 + np.exp(-p.a.to_numpy() * (grid[:, None] - p.b.to_numpy())))
    L = np.exp(x @ np.log(P).T + (1 - x) @ np.log(1 - P).T - grid ** 2 / 2); w = L / L.sum(1, keepdims=True)
    t = w @ grid; s = np.sqrt(w @ grid ** 2 - t ** 2)
    assert np.max(abs(people["Yetenek (θ)"].to_numpy(float) - t)) <= 1e-3
    assert np.max(abs(people["SH (θ)"].to_numpy(float) - s)) <= 1e-3


@pytest.mark.parametrize("model", ["GRM", "PCM", "GPCM", "NRM"])
def test_polytomous_person_eap_uses_verified_fscores_and_matches_independent_quadrature(model):
    pytest.importorskip("mirt")
    from core.irt_python_mirt_adapter import fit_python_mirt
    from core.irt_binary_persons import binary_person_abilities
    rng = np.random.default_rng(5); n, k = 300, 6
    th = rng.normal(size=n)[:, None]
    x = np.clip(np.round(1.5 + 1.1 * th + rng.normal(scale=.9, size=(n, k))), 0, 3).astype(int)
    x[0] = 0; x[1] = 3                                                     # extreme category patterns
    o = fit_python_mirt(x, model=model, n_categories=4, n_quadpts=21)
    people = binary_person_abilities(o, x)
    assert len(people) == n and list(people["Birey"]) == list(range(1, n + 1)) and "mirt.fscores" in people["Yöntem"][0]
    grid = np.linspace(-6, 6, 2401); probs = np.asarray(o.fit.model.probability(grid.reshape(-1, 1)))
    lp = -grid ** 2 / 2 + sum(np.log(np.clip(probs[:, j, x[:, j]], 1e-300, 1)).T for j in range(k))
    w = np.exp(lp - lp.max(1, keepdims=True)); w /= w.sum(1, keepdims=True); t = w @ grid; s = np.sqrt(w @ grid ** 2 - t ** 2)
    assert np.max(abs(people["Yetenek (θ)"].to_numpy(float) - t)) <= 1e-3 and np.max(abs(people["SH (θ)"].to_numpy(float) - s)) <= 1e-3
    with pytest.raises(ValueError):                                         # missing responses: explicit refusal, never imputed here
        binary_person_abilities(o, np.where(np.eye(n, k, dtype=bool), np.nan, x))
