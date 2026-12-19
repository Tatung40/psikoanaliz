import numpy as np
import pandas as pd
import pytest
from core.python_mirt_dif import analyze_joint, holm, joint_families, joint_specs


def test_holm_matches_r_p_adjust_definition():
    p = [0.01, 0.04, 0.03, np.nan, 0.005]
    # Verified directly in R 4.6.1: default n is evaluated after NA removal.
    assert np.allclose(holm(p)[[0, 1, 2, 4]], [0.03, 0.06, 0.06, 0.02], rtol=0, atol=1e-15) and np.isnan(holm(p)[3])


def test_family_applicability_and_withholding():
    assert joint_families("RSM") == ()
    assert joint_families("PCM") == joint_families("1PL") == ("Uniform",)
    assert joint_families("NRM") == ("Omnibus",)
    assert joint_families("3PL") == ("Omnibus", "Uniform", "Nonuniform")
    freed = ["a", "b"]
    assert joint_specs("Uniform", freed, "a") == (([], freed), ([], ["b"]))
    assert joint_specs("Nonuniform", freed, "a") == ((freed, freed), (["b"], freed))
    with pytest.raises(ValueError, match="RSM"):
        analyze_joint(pd.DataFrame(), items=[], group="g", levels=[], model="RSM", anchors=[], studied=[])


def test_joint_three_group_2pl_contrasts():
    f = pd.read_csv("tests/fixtures/irt_b10/data_dif2pl_mixed.csv")
    i = np.arange(len(f)); f["G3"] = np.where(f.Grup == "R", "R", np.where(i % 2 == 0, "F0", "F1"))
    items = [f"M{k}" for k in range(1, 7)]
    r = analyze_joint(f, items=items, group="G3", levels=["R", "F0", "F1"], model="2PL", anchors=items[:2] + items[3:],
                      studied=["M3"], max_iter=5000, tol=1e-7)
    t = r["tables"]["DIF"].set_index(["Contrast", "Groups", "Family"])
    assert set(t.loc["Omnibus"].df) == {4, 2} and t.loc[("Omnibus", "reference | F0 | F1", "Omnibus")].df.item() == 4
    assert len(t.loc["Pairwise"]) == 9 and (t.loc["Pairwise"].xs("Uniform", level="Family").df == 1).all()
    assert (t.LR >= 0).all() and (t.Decision == "WITHHELD").all() and t.Converged.all()
    assert (r["tables"]["DIF"].LR > 0).all()


def test_unverified_models_withhold_p_and_holm():
    from core.python_mirt_dif import JOINT_R_EQUIVALENCE
    assert {m for m, v in JOINT_R_EQUIVALENCE.items() if v == "PASS"} == {"1PL", "Rasch", "2PL", "GRM", "GPCM", "PCM", "NRM"}
    f = pd.read_csv("tests/fixtures/irt_b10/data_dif2pl_mixed.csv")
    i = np.arange(len(f)); f["G3"] = np.where(f.Grup == "R", "R", np.where(i % 2 == 0, "F0", "F1"))
    items = [f"M{k}" for k in range(1, 7)]
    t = analyze_joint(f, items=items, group="G3", levels=["R", "F0", "F1"], model="3PL", anchors=items[:2] + items[3:],
                      studied=["M3"], families=["Uniform"], max_iter=5000, tol=1e-7)["tables"]["DIF"]
    assert t.p_uncertified.isna().all() and t.Holm_uncertified.isna().all() and t.LR.notna().all()
