import json
from pathlib import Path
import numpy as np
import pytest
from validation.joint_dif_bootstrap import bootstrap as B
from validation.joint_dif_bootstrap.aggregate import cp


def test_protocol_limits_and_p_formula():
    P = json.loads(Path("validation/joint_dif_bootstrap/PROTOCOL.json").read_text())
    assert P["B"] == 39 and P["alpha"] == 0.05 and (1 + 0) / (P["B"] + 1) == 0.025
    assert P["solver"] == {"max_iter": 20000, "tol": 1e-9, "n_quadpts": 61}


def test_truth_is_dif_free_and_keeps_boundary_c():
    t = B.truth()
    for s in B.STUDIED: B.verify_h0(t, s)
    assert (t["reference"]["c"] == 0).sum() >= 1


def test_generator_reproducible_and_correct_marginal():
    t = B.truth(); x1, g1 = B.generate(t, np.random.default_rng(1)); x2, _ = B.generate(t, np.random.default_rng(1))
    assert (x1 == x2).all() and list(np.unique(g1, return_counts=True)[1]) == [400, 400, 1200]
    rng = np.random.default_rng(7); th = rng.normal(0, 1, 400000); r = t["reference"]; j = 0
    p = r["c"][j] + (1 - r["c"][j]) / (1 + np.exp(-r["a"][j] * (th - r["b"][j])))
    big = dict(t); B.SIZES, old = {"reference": 400000, "F0": 1, "F1": 1}, B.SIZES
    try:
        x, g = B.generate(t, np.random.default_rng(7))
    finally:
        B.SIZES = old
    assert abs(x[g == "reference"][:, j].mean() - p.mean()) < 0.005


def test_h0_violation_stops():
    t = B.truth(); t["F1"]["a"] = t["F1"]["a"].copy(); t["F1"]["a"][0] += 1e-9
    with pytest.raises(RuntimeError, match="STOP"):
        B.verify_h0(t, "M3")


def test_clopper_pearson():
    lo, hi = cp(5, 100); assert abs(lo - 0.01643) < 1e-4 and abs(hi - 0.11283) < 1e-4


def test_full_code_path_on_archived_data_without_schedule_draws():
    """Deterministic smoke test on the archived fixture (not a scheduled draw): observed fits, H0 generator, one bootstrap draw (test seed 1)."""
    import pandas as pd
    b = pd.read_csv("validation/evidence/python_mirt_dif_joint_305/baseline/data_binary.csv")
    x = b[B.ITEMS].to_numpy(int); g = b.G3.map({"R": "reference", "F0": "F0", "F1": "F1"}).to_numpy()
    h1 = B.fit(x, g, B.STUDIED); h0 = B.fit(x, g, ["M7"]); L, df, _ = B.lr(h1, h0)
    p0 = B.params(h0); B.verify_h0(p0, "M3"); xb, gb = B.generate(p0, np.random.default_rng(1))
    assert df == 4 and L > 0 and B.valid(xb, gb) and B.actives(h0) >= 0
    f1 = B.fit(xb, gb, B.STUDIED); f0 = B.fit(xb, gb, ["M7"]); Lb, dfb, _ = B.lr(f1, f0)
    assert dfb == 4 and np.isfinite(Lb)
