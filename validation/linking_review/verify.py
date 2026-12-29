"""Run after independent.R. Only fixed input parameters and archived deterministic data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from core import equating_irt as irt
from core.equating_inputs import _forms, _methods

ROOT = Path(__file__).resolve().parents[2]
T = np.linspace(-4, 4, 41)
W = np.exp(-T * T / 2)
W /= W.sum()


def verify():
    checks = json.loads(Path(__file__).with_name("baseR.json").read_text())
    errors = []
    for model in ("RSM", "4PL"):
        fixed = model == "RSM"
        raw = pd.read_csv(ROOT / "examples/equating" / (model + ".csv"))
        forms = _forms(raw, model)
        x = forms["X"]
        for exact in (False, True):
            y = [i.to_base(1 if fixed else 1.2, 0.21) for i in x] if exact else forms["Y"]
            for method in _methods(model):
                for symmetric in [False, True] if not method.startswith("mean") else [False]:
                    ref = checks[f"{model}:{str(exact).upper()}"][method + ":" + str(symmetric).upper()]
                    fit = irt.selected_link(x, y, method, T, W, rasch=fixed, symmetric=symmetric)
                    a, b = fit["A"], fit["B"]
                    ab = float(max(abs(a - ref["A"]), abs(b - ref["B"])))
                    assert ab <= 1e-5
                    if not method.startswith("mean"):
                        assert ref["curvature"] > 0 and fit["converged"]
                    moved = [i.to_base(a, b) for i in x]
                    truth = irt.true_score(moved, y)
                    ose = irt.observed_score(moved, y, (T, W), (T, W))
                    # Separate optimizer error from formula parity at exactly the R constants.
                    p = [i.to_base(ref["A"], ref["B"]) for i in x]
                    dist = irt.observed_score(p, y, (T, W), (T, W))
                    delta = lambda u, v: float(np.max(np.abs(np.asarray(u) - np.asarray(v))))
                    prob = max(
                        delta(np.column_stack([i.probs(T) for i in p]), ref["X"]),
                        delta(np.column_stack([i.probs(T) for i in y]), ref["Y"]),
                        delta(dist["fx"], ref["f"]),
                        delta(dist["gy"], ref["g"]),
                    )
                    assert prob <= 1e-9
                    r = np.array(ref["tse"], float)
                    keep = np.isfinite(r)
                    assert np.array_equal(keep, np.isfinite(truth["y_equivalent"]))
                    tse = delta(r[keep], truth["y_equivalent"][keep])
                    obs = delta(ose["y_equivalent"], ref["ose"])
                    assert max(tse, obs) <= 1e-4, (model, method, tse, obs)
                    errors.append(
                        dict(
                            model=model,
                            method=method,
                            exact=exact,
                            symmetric=symmetric,
                            constants=ab,
                            probabilities=prob,
                            TSE=tse,
                            OSE=obs,
                        )
                    )
    return pd.DataFrame(errors)


if __name__ == "__main__":
    print(verify().groupby("model")[["constants", "probabilities", "TSE", "OSE"]].max())


def shifts():
    ref = json.loads(Path(__file__).with_name("shifts.json").read_bytes())
    fix = ROOT / "validation/equating/fixtures"
    rows = []
    for key, r in ref.items():
        if key.startswith("network "):
            _, da, method, b = key.split()
            d = pd.read_csv(fix / "irt_multi.csv").assign(a=float(da) / 1.7, c=0.0)
            forms = [
                [irt.Item("drm", [i.a, i.b, 0], i.item) for i in g.itertuples()] for _, g in d.groupby("form")
            ]
            z = irt.simultaneous(forms, int(b) - 1, method, rasch=True)
            assert np.all(z["A"] == 1)
            rows.append((key, np.max(abs(np.delete(z["B"], int(b) - 1) - r["B"])), abs(z["objective"] - r["Q"])))
        else:
            model, method, sym = key.split()
            df = pd.read_csv(fix / ("irt_poly.csv" if model == "PCM" else "irt_dich.csv"))
            f = _forms(df[df.model == model] if model == "PCM" else df.assign(a=1.0, c=0.0), model)
            x, y = f["X"], f["Y"]
            z = irt.selected_link(x, y, method + " (A=1)", T, W, rasch=True, symmetric=sym == "TRUE")
            assert z["A"] == 1
            moved = [i.to_base(1.0, z["B"]) for i in x]
            t = irt.true_score(moved, y)["y_equivalent"]
            o = irt.observed_score(moved, y, (T, W), (T, W))["y_equivalent"]
            rows.append((key, abs(z["B"] - r["B"]), max(np.max(abs(t - r["true"])), np.max(abs(o - r["obs"])))))
    return rows
