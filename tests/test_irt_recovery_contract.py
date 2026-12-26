"""Integrated checks use retained arithmetic only. No coverage replay."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest

from validation.irt_recovery import reconcile as audit


@pytest.fixture(scope="module")
def records():
    return audit.unpack()


def test_frozen_campaign_integrity_and_four_identical_points(records):
    audit.check_coverage(records)
    assert audit.sha(Path("validation/global_output_closure/MASTER_INVENTORY.csv").read_bytes()) == (
        "9d5763532dfd4d8d8d39ce9b48cbe6cc6a71ef0932dc428323198491204bec82")


def test_all_cold_reference_points(records):
    assert len(records)==43
    assert sorted(r["meta"]["index"] for r in records.values())==list(range(43))
    for name,r in records.items():
        assert r["meta"]["natural"] == (17<=r["meta"]["index"]<39)
        assert audit.compare(r)==r["delta"] and r["delta"]["passed"], name
        fit = r["reference"]
        assert fit["KKT"]<=1e-9 and fit["curvature"]>0 and fit["condition"]<=1e8
        assert fit["stability"]<=.001
        for source in ("python","reference"):
            x = r[source]
            n = len(x["parameters"])
            assert len(x["score"])==n
            if x["boundary"]:
                assert r["meta"]["model"]=="3PL"
                for j in x["boundary"]:
                    assert x["parameters"][j]==0 and x["score"][j]<0
            else:
                matrix = np.array(x["cov"])
                assert matrix.shape==(n,n)
                np.testing.assert_allclose(matrix,matrix.T,rtol=0,atol=1e-8)
                np.testing.assert_allclose(np.sqrt(matrix.diagonal()),x["SE"],rtol=1e-10)


def test_no_erasure_of_discordant_wle_roots(records):
    rows = [c["people"] for c in records.values()]
    assert sum(c["WLE_mirt"].get("over_001",0) for c in rows)==54
    for k in ("EAP","SD","MAP","MLE","WLE_grid"):
        assert max(c[k].get("max",0) for c in rows)<.001
    for row in rows:
        if row["WLE_mirt"].get("over_001",0):
            assert row["WLE_grid"]["paired"]==row["WLE_mirt"]["Python"]


def test_refusal_accounting():
    data = [json.loads(l) for l in (audit.OUT/"diagnostics.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(set(d["case"] for d in data))==len(data)==187
    counts = Counter((d["case"].split("_")[0],d["result"]) for d in data)
    assert counts=={("archive","interior"):132,("archive","refused"):16,("general","interior"):4,
                    ("bounded","interior"):2,("bounded","boundary"):11,("bounded","refused"):11,
                    ("optional","refused"):8,("optional","boundary"):3}
    assert all(d.get("reason") for d in data if d["result"]=="refused")


def test_wle_screen_rejects_inferior_mirt_root(records):
    from core.irt_wle_guard import _screen
    from validation.irt_recovery import natural
    name = "3pl_1000x10_4"
    case = records[name]
    w = case["people"]["WLE_mirt"]
    params = dict(zip(("discrimination","difficulty","guessing"),
                      np.array(case["python"]["parameters"]).reshape(3,-1)))
    x = natural.CASES[name][2]()[[w["row"]]]
    passed = _screen("3PL",params,np.repeat(x,2,axis=0),np.array([w["x"],w["y"]]),"WLE")
    assert passed.tolist()==[True,False]


def test_nominal_codes_are_not_scores_and_invalid_quadrature_is_refused(monkeypatch):
    import mirt
    from validation.irt_recovery.cases import CASES
    from core.irt_masked_univariate import observed_EAP,fit_partial
    x = CASES["nrm_masked_1200x6x4"][-1]()
    out = fit_partial(x,model="NRM",items=list("abcdef"),n_categories=4,n_quadpts=61)
    assert "Ham puan" not in observed_EAP(out,x)
    original = mirt.fscores

    def nonfinite(*a,**k):
        result = original(*a,**k)
        if k["n_quadpts"]!=241:
            result.theta.flat[0] = np.nan
        return result

    monkeypatch.setattr(mirt,"fscores",nonfinite)
    with pytest.raises(ValueError,match="quadrature"):
        observed_EAP(out,x)
