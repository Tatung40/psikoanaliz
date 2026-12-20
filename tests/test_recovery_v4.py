import json
from pathlib import Path
from validation.python_mirt_dif_joint.v4 import to_r

V4 = json.loads(Path("validation/python_mirt_dif_joint/RECOVERY_PROTOCOL_V4.json").read_text())
V3 = json.loads(Path("validation/python_mirt_dif_joint/RECOVERY_PROTOCOL_V3.json").read_text())


def test_v4_limits_unchanged_from_v3():
    l3 = V3.get("limits") or V3["unchanged_limits"]
    for k in ("loglik_abs", "lr_abs", "latent_abs", "kkt_per_person", "condition_max", "curvature_stability_max"):
        assert V4["limits"][k] == l3[k]


def test_start_grid_is_fixed_and_data_free():
    ids = [s["id"] for s in V4["phaseB"]["r_start_grid"]]
    assert ids == ["S0", "S1", "S2", "S3", "S4", "S5"]
    for s in V4["phaseB"]["r_start_grid"][1:]:
        assert set(s) == {"id", "a1", "g", "u"} and .1 <= s["a1"] <= 5 and 0 < s["g"] <= .5 and .5 <= s["u"] <= 1


def test_python_to_r_mapping():
    c = {"F0": dict(mean=.2, var=1.3, items=[dict(discrimination=[1.5], difficulty=[-.4], guessing=[.1], upper=[.95])])}
    r = to_r(c, "4PL")["F0"]["items"][0]
    assert r == dict(a1=1.5, d=.6000000000000001, g=.1, u=.95) or abs(r["d"] - .6) < 1e-15
