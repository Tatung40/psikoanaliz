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


# Iterative-solver-dependent archived-evidence leaves (verified by solver perturbation, see
# validation/equating/build_iterative_manifest.py) use the existing 1e-8 cross-CPU reproducibility bound; every other
# float leaf is closed-form and keeps 1e-12. Scientific acceptance tolerances are applied elsewhere.
ITERATIVE_MANIFEST = json.loads((EQ / "iterative_evidence_paths.json").read_text())
ITERATIVE_PATHS = frozenset(p for paths in ITERATIVE_MANIFEST["paths"].values() for p in paths)
iterative_link = lambda path: 1e-8 if path in ITERATIVE_PATHS else 1e-12


def same_evidence(a, b, path="evidence", atol=1e-12, _errors=None):
    """Archived evidence must regenerate with identical structure, keys and statuses; floats may differ only by
    cross-CPU rounding (<= atol absolute or 1e-9 relative). All mismatches are collected before failing."""
    errors = [] if _errors is None else _errors
    if isinstance(a, dict):
        if not (isinstance(b, dict) and a.keys() == b.keys()):
            errors.append((path, "keys"))
        else:
            for k in a:
                same_evidence(a[k], b[k], f"{path}.{k}", atol, errors)
    elif isinstance(a, list):
        if not (isinstance(b, list) and len(a) == len(b)):
            errors.append((path, "length"))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                same_evidence(x, y, f"{path}[{i}]", atol, errors)
    elif isinstance(a, float) or isinstance(b, float):
        tol = atol(path) if callable(atol) else atol
        if not abs(a - b) <= tol + 1e-9 * max(abs(a), abs(b)):
            errors.append((path, a, b))
    elif a != b:
        errors.append((path, a, b))
    if _errors is None:
        assert not errors, errors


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
    same_evidence(json.loads((EQ / "evidence_irt.json").read_text()), out, atol=iterative_link)  # archived evidence regenerates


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


def test_gap_closure_matches_archived_r_reference():
    import subprocess
    run = EQ / "r_reference_gap_run_46183580176.txt"
    out = json.loads(subprocess.run([sys.executable, str(EQ / "compare_gap.py"), str(run)], capture_output=True, text=True, check=True).stdout)
    same_evidence(json.loads((EQ / "evidence_gap.json").read_text()), out, atol=iterative_link)  # archived evidence regenerates
    def walk(d):
        for k, v in d.items():
            if isinstance(v, dict) and "status" in v:
                yield k, v["status"]
            elif isinstance(v, dict):
                yield from walk(v)
    statuses = dict(walk(out))
    assert statuses and all(v in ("PASS", "RECORDED", "R OUTPUT RECORDED") for v in statuses.values()), statuses
    # The R-default loglinear failure stays negative in the original run; the gap run certifies only the high-precision reference.
    assert "ctt_eg_loglinear3_hp_eps1e-12" in out["ctt"]


def test_ui_refusals_and_scope():
    from ui import equating_view as V
    eg = pd.read_csv(EQ / "fixtures/ctt_eg.csv")
    r = V.ctt_compute(eg, "EG", "mean", None, None, None, 20, 25, None)
    assert any("aralık" in w for w in r["warnings"])
    ne = pd.read_csv(EQ / "fixtures/ctt_neat.csv")
    assert V.ctt_compute(ne, "NEAT", "linear", "levine", .5, None, 20, 20, 8, internal=False)["meta"]["Bilimsel durum"].startswith("NUMERICALLY CERTIFIED")
    assert V.ctt_compute(ne, "NEAT", "equipercentile", "frequency estimation", .5, None, 20, 20, 8)["meta"]["Bilimsel durum"].startswith("NUMERICALLY CERTIFIED")
    sm = V.ctt_compute(eg, "EG", "equipercentile", None, None, 3, 20, 25, None)["meta"]["Bilimsel durum"]
    assert "yüksek hassasiyetli" in sm and "iddia edilmez" in sm
    cb = pd.read_csv(EQ / "fixtures/ctt_cb.csv")
    with pytest.raises(ValueError): C.counterbalanced(np.ones((3, 3)), np.ones((3, 3)), "equipercentile")
    assert V.ctt_compute(cb, "CB", "linear", None, None, None, 20, 20, None)["meta"]["Bilimsel durum"].startswith("NUMERICALLY CERTIFIED")
    for key in ("Ağırlıklı bisektör ve kapsam dışı standart hata/GA", "CB eşit yüzdelikli", "Çekirdek eşitleme NEC (ortak değişkenli) deseni",
                "Eşzamanlı olabilirlik tabanlı bağlama (lik, indlik)", "Çok kategorili bisektör"):
        assert key in V.WITHHELD
    assert "tüm GA WITHHELD" in V.WITHHELD["Ağırlıklı bisektör ve kapsam dışı standart hata/GA"]
    neat = V.ctt_compute(ne, "NEAT", "equipercentile", "frequency estimation", .5, None, 20, 20, 8)
    assert not any(str(column).startswith("SEE (") for column in neat["tables"]["Puan dönüşüm tablosu"].columns)
    assert any("SEE" in warning and "WITHHELD" in warning for warning in neat["warnings"])
    net = pd.read_csv(EQ / "fixtures/irt_multi.csv")
    r = V.network_compute(net, "İki kategorili 3PL", "stocking-lord", "A", "C", "B")
    tab = r["tables"]["Bağlama ağı"]
    assert {"doğrudan", "zincir", "ters zincir"} <= set(tab["Tür"]) and tab["Tür"].str.startswith("ağırlıksız bisektör").any()
    t = r["tables"]["Ters dönüşüm ve yön bağımlılığı"]
    fwd = tab[tab["Tür"] == "zincir"].iloc[0]
    comp = I.compose(dict(A=fwd.A, B=fwd.B), dict(A=t.A[0], B=t.B[0]))
    assert abs(comp["A"] - 1) < 1e-12 and abs(comp["B"]) < 1e-12   # mathematical inverse is exact
    assert abs(t.A[1] - 1) > 1e-6                                   # non-symmetric links are direction dependent (reported, not hidden)
    with pytest.raises(ValueError, match="kopuk"):
        I.paths({("A", "B"): dict(A=1, B=0), ("C", "D"): dict(A=1, B=0)}, "A", "D")


def _app(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.session_state["nav_page"] = page
    at.run()
    key = "ctt" if page.endswith("KTK") else "irt_"+str(page.endswith("Puan Eşitleme"))
    at.radio(key="eq_source_"+key).set_value("example").run()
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
    assert "güven aralığı" in text and "WITHHELD" not in text
    sheets = pd.read_excel(io.BytesIO(b["xlsx"]), sheet_name=None)
    assert "Kapsam" in sheets and "NEAT" in sheets["Kapsam"].to_string()
    assert status.encode() in b["manifest"] and b"Puan d" in b["csv"]
    with zipfile.ZipFile(io.BytesIO(b["zip"])) as z:
        assert {"sonuclar.csv", "sonuclar.xlsx", "akademik_rapor.docx", "grafik.png", "manifest.json"} <= set(z.namelist())
    at.slider(key="eq_ctt_w1").set_value(.3).run()  # result-affecting input invalidates
    assert calls == {"fig": 1, "compute": 1} and V.KEY not in at.session_state
    at.button(key="eq_ctt_run").click().run()
    assert calls == {"fig": 2, "compute": 2}
    other = _app("Test Eşitleme: KTK")
    assert V.KEY not in other.session_state  # independent session sees nothing


def test_failed_analysis_is_not_cached():
    import ui.equating_view as V
    at = _app("Test Eşitleme: KTK")
    at.number_input(key="eq_ctt_kx_EG").set_value(10).run()  # declared range below observed scores: refused, no clipping
    at.button(key="eq_ctt_run").click().run()
    assert not at.exception and any("reddedildi" in e.value for e in at.error)
    assert "Test Eşitleme: KTK" not in (at.session_state[V.KEY] if V.KEY in at.session_state else {})


def _statuses(at):
    """Full scientific status stays in the cached result (exports/manifest); the screen shows no certification banner."""
    from ui.equating_view import KEY
    shown = " ".join(str(x.value) for kind in ("success", "info", "warning", "caption", "markdown") for x in getattr(at, kind))
    assert "CERTIFIED" not in shown and "equateIRT" not in shown and "validation/" not in shown, shown
    return " ".join(v["result"]["meta"]["Bilimsel durum"] for v in at.session_state[KEY].values())


@pytest.mark.parametrize("family", ["GRM", "GPCM", "PCM (A=1)", "Karma format (3PL + GPCM)"])
def test_actual_irt_equating_ui(family):
    at = _app("Test Eşitleme: MTK Puan Eşitleme")
    from ui.equating_view import FAMILIES
    at.button(key="eq_model_True_"+FAMILIES[family][1]).click().run()
    at.button(key="eq_irt_run_True").click().run()
    assert not at.exception and not at.error
    assert _statuses(at).startswith("NUMERICALLY CERTIFIED")
    assert len(at.get("download_button")) >= 6


@pytest.mark.parametrize("design", ["Dengelenmiş tek grup (CB)"])
def test_actual_cb_ui(design):
    at = _app("Test Eşitleme: KTK")
    at.selectbox(key="eq_ctt_design").set_value(design).run()
    at.button(key="eq_ctt_run").click().run()
    assert not at.exception and not at.error and _statuses(at).startswith("NUMERICALLY CERTIFIED")


def test_actual_network_and_nrm_ui():
    at = _app("Test Eşitleme: MTK Bağlantılama")
    at.checkbox(key="eq_irt_network").check().run()
    at.button(key="eq_net_run").click().run()
    assert not at.exception and not at.error and "equateIRT" in _statuses(at)
    at = _app("Test Eşitleme: MTK Bağlantılama")
    at.button(key="eq_model_False_NRM").click().run()
    at.button(key="eq_irt_run_False").click().run()
    assert not at.exception and not at.error and "EXPERIMENTAL" in _statuses(at)
    assert any("betimsel olarak yorumlanmalıdır" in c.value for c in at.caption)   # uncertified result keeps a short label
    at = _app("Test Eşitleme: MTK Puan Eşitleme")
    assert "eq_model_True_NRM" not in {b.key for b in at.button}


def test_final_cycle_matches_archived_r_reference():
    import subprocess
    run = EQ / "r_reference_final_run_46220574239.txt"
    out = json.loads(subprocess.run([sys.executable, "-W", "ignore", str(EQ / "compare_final.py"), str(run)], capture_output=True, text=True, check=True).stdout)
    ref = json.loads((EQ / "evidence_final.json").read_text())
    # Iterative-optimizer outputs (IRF/TRF: least_squares; kernel bandwidths: Brent) differ across CPUs/BLAS at the 1e-10
    # level, so their reproducibility bound is 1e-8 absolute; closed-form results keep the 1e-12 bound. Scientific
    # acceptance is the separate predeclared tolerance carried in each status.
    iterative = lambda k: k.startswith("ke_") or k.startswith("plink_chain_") or "_irf_" in k or "_trf_" in k
    for sec in ("simultaneous", "kernel", "polytomous_chain"):
        assert ref[sec].keys() == out[sec].keys()
        for k in ref[sec]:
            same_evidence(ref[sec][k], out[sec][k], f"{sec}.{k}", 1e-8 if iterative(k) else 1e-12)
    same_evidence({k: ref[k] for k in ("versions", "tolerances")}, {k: out[k] for k in ("versions", "tolerances")})
    st = {k: v["status"] for s in ("simultaneous", "kernel", "polytomous_chain") for k, v in out[s].items() if "status" in v}
    limited = {k for k, v in st.items() if v.startswith("LIMITED")}
    assert limited == {f"multi_1PL_{m}_base{b}" for m in ("irf", "trf") for b in (1, 2)}   # R nlminb non-convergence; not certified
    assert all(v == "PASS" for k, v in st.items() if k not in limited and "lik" not in k), st
    assert all(out["simultaneous"][k]["max_abs"] < 1e-8 for k in out["simultaneous"] if k.endswith("invariance"))
    assert len([k for k in st if k.startswith("ke_")]) == 15


def test_final_cycle_refusals_and_identity():
    from core import equating_kernel as K
    d = pd.read_csv(EQ / "fixtures/irt_multi.csv")
    forms = [[I.Item("drm", [r.a, r.b, r.c], r.item) for r in d[d.form == f].itertuples()] for f in "ABC"]
    with pytest.raises(ValueError, match="en az üç"): I.simultaneous(forms[:2], 0)
    with pytest.raises(ValueError, match="yöntem"): I.simultaneous(forms, 0, "lik")
    with pytest.raises(ValueError, match="Referans"): I.simultaneous(forms, 3)
    iso = [[I.Item("drm", [1, 0, 0], f"{f}{k}") for k in range(4)] for f in "ABC"]
    with pytest.raises(ValueError, match="bağlantılı"): I.simultaneous(iso, 0)
    with pytest.raises(ValueError, match="iki kategorili"): I.simultaneous([[I.Item("grm", [1, -1, 1], "g")]] * 3, 0)
    # identical forms: identity constants; known transformation recovered exactly by moment methods
    same = [forms[0]] * 3
    for m in I.SIMULTANEOUS:
        r = I.simultaneous(same, 1, m); assert np.allclose(r["A"], 1, atol=1e-7) and np.allclose(r["B"], 0, atol=1e-7)
    shifted = [forms[0], [i.to_base(1 / 1.2, -.3 / 1.2) for i in forms[0]], forms[0]]
    r = I.simultaneous(shifted, 0, "mean-gmean"); assert abs(r["A"][1] - 1.2) < 1e-12 and abs(r["B"][1] - .3) < 1e-12
    p = np.ones(11) / 11
    for kern in K.KERNELS:
        e = K.kernel_equate("EG", kernel=kern, r=p, s=p, N=100, M=100)["eqYx"]
        assert np.allclose(e, np.arange(11), atol=1e-5)   # same distribution: identity
    with pytest.raises(ValueError): K.kernel_equate("EG", r=p, s=p * 2, N=100, M=100)
    with pytest.raises(ValueError): K.kernel_equate("NEC", r=p, s=p, N=100, M=100)
    with pytest.raises(ValueError, match="iki grupta"):
        P = np.zeros((3, 3)); P[:, :2] = 1 / 6; K.kernel_equate("NEAT_CE", P=P, Q=np.ones((3, 3)) / 9, N=50, M=50)


def test_final_cycle_ui_flows():
    from ui import equating_view as V
    net = pd.read_csv(EQ / "fixtures/irt_multi.csv")
    assert V.simultaneous_compute(net, "İki kategorili 3PL", "irf", "A")["meta"]["Bilimsel durum"].startswith("NUMERICALLY CERTIFIED")
    assert V.simultaneous_compute(net.assign(a=1.,c=0.), "İki kategorili 1PL/Rasch (A=1)", "trf", "B")["meta"]["Bilimsel durum"].startswith("LIMITED")
    ne = pd.read_csv(EQ / "fixtures/ctt_neat.csv")
    r = V.ctt_compute(ne, "NEAT", "kernel", "NEAT_CE", .5, None, 20, 20, 8, kernel="logistic")
    assert r["meta"]["Bilimsel durum"].startswith("NUMERICALLY CERTIFIED") and len(r["tables"]["Bant genişlikleri"]) == 4
    g = pd.read_csv(EQ / "fixtures/irt_gpcm3.csv")
    c = V.poly_chain_compute(g, "GPCM")
    assert c["tables"]["Form yapısı"].En_yüksek_puan.nunique() > 1 and "z_eşdeğeri" in c["tables"]["Gerçek puan eşitleme"]
    with pytest.raises(ValueError, match="üç form"): V.poly_chain_compute(g[g.form != "Z"], "GPCM")
    at = _app("Test Eşitleme: MTK Bağlantılama")
    at.checkbox(key="eq_irt_network").check().run()
    at.radio(key="eq_net_kind").set_value("all").run()
    at.button(key="eq_sim_run").click().run()
    assert not at.exception and not at.error and "equateMultiple" in _statuses(at)
    assert len(at.get("download_button")) >= 6
    at = _app("Test Eşitleme: KTK")
    at.selectbox(key="eq_ctt_type_EG").set_value("kernel").run()
    at.button(key="eq_ctt_run").click().run()
    assert not at.exception and not at.error and "kequate" in _statuses(at)
    at = _app("Test Eşitleme: MTK Puan Eşitleme")
    at.button(key="eq_model_True_GRM").click().run()
    at.checkbox(key="eq_irt_chain").check().run()
    at.button(key="eq_chain_run").click().run()
    assert not at.exception and not at.error and "zincir" in _statuses(at)


def test_iterative_reproducibility_includes_plink_chains():
    """Exercise the actual archived-evidence classifier without running any estimator."""
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(test_final_cycle_matches_archived_r_reference))
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "iterative" for target in node.targets))
    classify = eval(compile(ast.Expression(assignment.value), "<evidence-classifier>", "eval"))
    for key in ("plink_chain_GRM:constants", "plink_chain_PCM:TSE", "plink_chain_GPCM:OSE",
                "ke_EG_gaussian", "multi_3PL_irf_base1", "multi_2PL_trf_base2"):
        assert classify(key), key
    for key in ("multi_3PL_mean-mean_base1", "multi_3PL_mean-gmean_base2", "versions", "tolerances"):
        assert not classify(key), key
    tolerance = next(node for node in ast.walk(tree) if isinstance(node, ast.IfExp))
    assert isinstance(tolerance.test, ast.Call) and tolerance.test.func.id == "iterative"
    assert ast.literal_eval(tolerance.body) == 1e-8
    assert ast.literal_eval(tolerance.orelse) == 1e-12


def test_iterative_manifest_is_solver_verified_and_closed_forms_stay_strict():
    """Regression for the observed cross-CPU mismatches: plink_dich_3PL.haebara (1.1e-9), eirt_3PL_direct_Haebara
    (1.3e-10) and downstream plink_dich_2PL_equate.TSE (4.7e-9) are solver-dependent leaves (1e-8); mean/sigma, CTT and
    the theta_inverts_C checks stay closed-form (1e-12)."""
    import inspect
    m = ITERATIVE_MANIFEST
    assert m["bounds"] == {"iterative": 1e-8, "closed_form": 1e-12}
    for path in ("evidence.plink_dich_3PL.haebara.max_abs", "evidence.irt.eirt_3PL_direct_Haebara.max_abs",
                 "evidence.plink_dich_2PL_equate.TSE.max_abs", "evidence.plink_dich_2PL_equate.OSE.max_abs"):
        assert iterative_link(path) == 1e-8, path
    for path in ("evidence.plink_dich_3PL.mean/sigma.max_abs", "evidence.irt.eirt_3PL_direct_mean-sigma.max_abs",
                 "evidence.irt.eirt_3PL_chain_bisector_Haebara.tse.theta_inverts_C", "evidence.ctt.ctt_egu_linear.max_abs"):
        assert iterative_link(path) == 1e-12, path
    for name, archived in (("irt", "evidence_irt.json"), ("gap", "evidence_gap.json")):   # every path is a real archived leaf
        flat = {}
        def walk(o, p="evidence"):
            if isinstance(o, dict): [walk(v, f"{p}.{k}") for k, v in o.items()]
            elif isinstance(o, list): [walk(v, f"{p}[{i}]") for i, v in enumerate(o)]
            else: flat[p] = o
        walk(json.loads((EQ / archived).read_text()))
        assert set(m["paths"][name]) <= {p for p, v in flat.items() if isinstance(v, float)}
    same_evidence({"plink_dich_3PL": {"haebara": {"max_abs": 4.663793784498438e-07}}},
                  {"plink_dich_3PL": {"haebara": {"max_abs": 4.652661524939816e-07}}}, atol=iterative_link)
    with pytest.raises(AssertionError):     # the same difference on a closed-form leaf still fails
        same_evidence({"plink_dich_3PL": {"mean/sigma": {"max_abs": 4.663793784498438e-07}}},
                      {"plink_dich_3PL": {"mean/sigma": {"max_abs": 4.652661524939816e-07}}}, atol=iterative_link)
    for name in ("test_irt_matches_archived_r_plink", "test_gap_closure_matches_archived_r_reference"):
        assert "atol=iterative_link" in inspect.getsource(globals()[name])


def test_evidence_comparator_reports_all_mismatches_and_status_changes():
    with pytest.raises(AssertionError) as exc:
        same_evidence({"a": 1.0, "b": {"status": "PASS", "x": [2.0]}, "c": 3.0},
                      {"a": 1.1, "b": {"status": "FAIL", "x": [2.5]}, "c": 3.0})
    msg = str(exc.value)
    assert "evidence.a" in msg and "evidence.b.status" in msg and "evidence.b.x[0]" in msg and "evidence.c" not in msg
