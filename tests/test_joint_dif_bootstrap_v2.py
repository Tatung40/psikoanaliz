"""V2 regression tests for both V1 crashes; no scientific draw (no V2 namespace data generated)."""
import json
from pathlib import Path
import numpy as np
import pytest
from validation.joint_dif_bootstrap import bootstrap as B
from validation.joint_dif_bootstrap import v2

P2 = json.loads(Path("validation/joint_dif_bootstrap/PROTOCOL_V2.json").read_text())


def test_crash1_text_seed_rejected_and_v2_namespace_numeric():
    with pytest.raises(ValueError, match="unrecognized seed string"):
        np.random.SeedSequence(["numpy SeedSequence([20261221, rep]) text", 0])   # V1 run 1 defect
    ns = P2["seed_namespace"]; assert all(isinstance(ns[k], int) for k in ("base", "protocol", "model_id", "cell_id", "family_id")) and ns["protocol"] == 2
    s = v2.seed_for(7); assert list(s.entropy) == [20261221, 2, ns["model_id"], ns["cell_id"], ns["family_id"], 7]


def test_seed_manifest_frozen_and_disjoint_from_v1():
    man = json.loads(Path(P2["seed_manifest"]).read_text())
    assert man == json.loads(json.dumps(v2.seed_manifest())) and len(man) == P2["replications"]
    v1 = {tuple(np.random.SeedSequence([20261221, r]).generate_state(4)) for r in range(120)}
    assert not v1 & {tuple(m["state"]) for m in man}


class _GM:
    def get_item_parameters(self, j): return {"discrimination": 1.2, "difficulty": -0.3, "guessing": 0.0}   # scalar values


class _Lat:
    mean = np.array([0.0]); cov = np.array([[1.0]])


class _Fit:
    group_labels = ["reference"]; latent_distributions = [_Lat()]
    class model:
        @staticmethod
        def get_group_model(i): return _GM()


def test_crash2_scalar_parameters():
    with pytest.raises(TypeError, match="not subscriptable"):
        _GM().get_item_parameters(0)["discrimination"][0]                            # V1 run 2 defect
    p = B.params(_Fit()); assert p["reference"]["a"][0] == 1.2 and p["reference"]["c"][0] == 0.0


def test_deterministic_fixture_fit_path_without_draws():
    import pandas as pd
    b = pd.read_csv("validation/evidence/python_mirt_dif_joint_305/baseline/data_binary.csv")
    x = b[B.ITEMS].to_numpy(int); g = b.G3.map({"R": "reference", "F0": "F0", "F1": "F1"}).to_numpy()
    h1 = B.fit(x, g, B.STUDIED); h0 = B.fit(x, g, ["M7"]); L, df, _ = B.lr(h1, h0)
    B.verify_h0(B.params(h0), "M3"); assert df == 4 and L > 0
