"""Run the prespecified joint multigroup DIF fixtures and archive every fit for the R reference."""
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from core.python_mirt_dif import analyze_joint

HERE = Path(__file__).parent
PROTOCOL = json.loads((HERE / "PROTOCOL.json").read_text())


def fixture(kind):
    spec = PROTOCOL["fixtures"][kind]
    raw = Path(spec["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == spec["sha256"], kind
    f = pd.read_csv(spec["path"])
    i = np.arange(len(f))
    f["G3"] = np.where(f[spec["group"]] == spec["reference"], "R", np.where(i % 2 == 0, "F0", "F1"))
    return f, spec


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    fits, dif, coefs = [], [], []
    for case in PROTOCOL["cases"]:
        f, spec = fixture(case["fixture"])
        t = time.time()
        r = analyze_joint(f, items=spec["items"], group="G3", levels=["R", "F0", "F1"], model=case["model"],
                          anchors=[c for c in spec["items"] if c not in spec["studied"]], studied=spec["studied"],
                          labels=tuple(spec.get("labels") or ()) or None, withhold_unverified=False, **PROTOCOL["solver"])
        print(case["model"], round(time.time() - t, 1), "s", flush=True)
        for fit in r["fits"].values():   # same order as the Fits table: archived coefficients for cross-evaluation
            coefs.append({lab: dict(mean=float(fit.latent_distributions[i].mean[0]), var=float(fit.latent_distributions[i].cov[0, 0]),
                          items=[{k: np.atleast_1d(v).astype(float).tolist() for k, v in fit.model.get_group_model(i).get_item_parameters(j).items()}
                                 for j in range(len(spec["items"]))]) for i, lab in enumerate(fit.group_labels)})
        for row in r["tables"]["Fits"].to_dict("records"):
            row["Latent"] = json.dumps(row["Latent"]); fits.append(dict(Model=case["model"], Fixture=case["fixture"], **row))
        dif.append(r["tables"]["DIF"].assign(Model=case["model"], Fixture=case["fixture"]))
    pd.DataFrame(fits).to_csv(out / "python_fits.csv", index=False)
    (out / "python_coefficients.json").write_text(json.dumps(coefs))
    pd.concat(dif, ignore_index=True).to_csv(out / "python_dif.csv", index=False)
    for kind in PROTOCOL["fixtures"]:
        f, spec = fixture(kind)
        f[spec["items"] + ["G3"]].to_csv(out / f"data_{kind}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "joint_out")
