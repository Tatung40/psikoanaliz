"""No-fit regressions: reconcile archived diagnostics and exercise public withholding."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core import python_mirt_dif as dif

E = Path("validation/evidence/python_mirt_dif_joint_305/v3")


def test_raw_v3_bytes_unchanged_and_rsm_recovery_preserved():
    record = json.loads((E / "NRM_KKT_RECONCILIATION.json").read_text())
    for name, sha in record["raw_v3_sha256"].items():
        assert hashlib.sha256((E / name).read_bytes()).hexdigest() == sha, name
    rsm = json.loads((E / "RSM/v3_RSM_summary.json").read_text())
    assert rsm["numerically_recovered"] and rsm["rows_pass"] == rsm["rows"] == 12
    for model, passed in [("3PL", 31), ("4PL", 28)]:
        summary = json.loads((E / model / ("v3_"+model+"_summary.json")).read_text())
        assert not summary["numerically_recovered"] and summary["rows_pass"] == passed


def test_nrm_fixed_common_kkt_rejects_archived_native_pass():
    rows = pd.read_csv(E / "NRM/v3_NRM_rows.csv")
    summary = json.loads((E / "NRM/v3_NRM_summary.json").read_text())
    record = json.loads((E / "NRM_KKT_RECONCILIATION.json").read_text())
    assert summary["numerically_recovered"] and rows.row_pass.all()  # historical record, not corrected in place
    assert (rows.kkt_native_r <= 1e-5).all()
    assert rows.loc[rows.kkt_common_r > 1e-5, "row"].tolist() == [185, 192]
    assert rows.kkt_common_r.max() == record["max_common_r_kkt"]
    assert summary["boundary_contrasts"] == record["boundary_active_contrasts"] == 2
    assert summary["max_d_loglik"] < .001 and summary["max_d_LR"] < .001
    assert record["NRM_numerical_status"] == "FAIL / WITHHELD"
    assert dif.JOINT_R_EQUIVALENCE["NRM"].startswith("FAIL:")
    assert dif.JOINT_R_EQUIVALENCE["RSM"] == "PASS"
    assert dif.JOINT_R_EQUIVALENCE["3PL"] == "PASS"
    assert dif.JOINT_R_EQUIVALENCE["4PL"] == "PASS"


def prepared():
    items = ["A", "B", "C"]
    data = pd.DataFrame({"A": [0, 1, 0], "B": [1, 0, 1], "C": [0, 1, 0], "g": ["R", "F0", "F1"]})
    return items, data


@pytest.mark.parametrize("model", ["NRM", "3PL", "4PL"])
def test_nrm_public_output_hides_p_and_holm_without_fitting(monkeypatch, model):
    import mirt
    import mirt.multigroup.invariance as inv
    items, data = prepared()
    monkeypatch.setattr(dif, "_joint_prepare", lambda *a: (data[items], np.array(["reference", "F0", "F1"]), ["reference", "F0", "F1"], [0, 1], pd.DataFrame(), 0))
    def fake_fit(*args, **kwargs):
        return SimpleNamespace(converged=True, n_parameters=10, log_likelihood=-100., n_iterations=0,
                               latent_distributions=[], group_labels=[])
    monkeypatch.setattr(mirt, "fit_multigroup", fake_fit)
    monkeypatch.setattr(dif, "check_fit", lambda *a: None)
    monkeypatch.setattr(dif, "_check_equal", lambda *a: None)
    monkeypatch.setattr(dif, "_active_bounds", lambda *a: [])
    monkeypatch.setattr(dif, "gate", lambda *a: (2., 2, "mocked diagnostics"))
    monkeypatch.setattr(inv, "invariance_lrt", lambda *a: {"chi2": 2., "df": 2})
    result = dif.analyze_joint(data, items=items, group="g", levels=["R", "F0", "F1"],
                               model=model, families=["Omnibus"], anchors=["A", "B"], studied=["C"])
    table = result["tables"]["DIF"]
    assert len(table) == 4 and table.LR.notna().all()
    assert table.p_uncertified.isna().all() and table.Holm_uncertified.isna().all()
    assert table.Decision.eq("WITHHELD").all() and not result["metadata"]["Inference"]


def test_rsm_decisions_withheld_without_fitting(monkeypatch):
    from core import python_mirt_dif_rsm as rsm
    items, data = prepared()
    monkeypatch.setattr(dif, "_joint_prepare", lambda *a: (data[items], np.array(["reference", "F0", "F1"]), ["reference", "F0", "F1"], [0, 1], pd.DataFrame(), 0))
    def fake_fit(y, groups, scope, free_items, *args, **kwargs):
        return SimpleNamespace(log_likelihood=-100.+len(free_items), n_parameters=10+(len(scope)-1)*len(free_items),
                               converged=True, active=0, kkt_per_person=0., n_iterations=0)
    monkeypatch.setattr(rsm, "fit", fake_fit)
    result = dif.analyze_joint(data, items=items, group="g", levels=["R", "F0", "F1"],
                               model="RSM", anchors=["A", "B"], studied=["C"])
    table = result["tables"]["DIF"]
    assert len(table) == 4 and table.R_equivalence.eq("PASS").all()
    assert table.Decision.eq("WITHHELD").all() and not result["metadata"]["Inference"]
    assert set(table.loc[table.Contrast == "Omnibus", "df"]) == {2}
    assert set(table.loc[table.Contrast == "Pairwise", "df"]) == {1}


def test_exact_additive_source_reversal_still_protects_two_group_route(tmp_path):
    from validation.source_reversal import original_bytes
    from validation.source_pins import matches
    root = Path(__file__).resolve().parents[1]
    raw = (root / "core/python_mirt_dif.py").read_bytes()
    baseline = original_bytes(root, "core/python_mirt_dif.py")
    blob = lambda v: hashlib.sha1(b"blob "+str(len(v)).encode()+b"\0"+v).hexdigest()
    assert blob(baseline) == "e5a6634fe6353e0221b19b429463ba75b256b012"
    assert matches("core/python_mirt_dif.py", blob(baseline), blob(raw))
    target = tmp_path / "core/python_mirt_dif.py"
    target.parent.mkdir()
    target.write_bytes(raw+b"\n# unregistered\n")
    assert original_bytes(tmp_path, "core/python_mirt_dif.py") != baseline
