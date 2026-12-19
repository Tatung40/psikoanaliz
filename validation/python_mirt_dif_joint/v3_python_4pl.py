"""Protocol v3 4PL: independent Python mirt cold starts on all 32 archived specifications at 201 and 61 nodes (CPU benchmark)."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import mirt
from mirt.multigroup.invariance import InvarianceSpec

P = json.loads(Path(__file__).with_name("PROTOCOL.json").read_text())


def fit_row(src, k, quad):
    f = pd.read_csv(src / "python_fits.csv", keep_default_na=False).iloc[k]
    items = P["fixtures"][f.Fixture]["items"]; d = pd.read_csv(src / f"data_{f.Fixture}.csv")
    scope = f.Groups.split(" | "); lab = d.G3.map({"R": "reference", "F0": "F0", "F1": "F1"}).to_numpy()
    mask = np.isin(lab, scope); g = lab[mask]
    if scope[0] != "reference": g = np.where(g == scope[0], "reference", g)
    ix = lambda s: [items.index(i) for i in filter(None, s.split(","))] or None
    spec = InvarianceSpec("strict", free_discrimination=ix(f.Free_slopes), free_intercepts=ix(f.Free_intercepts))
    t = time.process_time()
    fit = mirt.fit_multigroup(d.loc[mask, items].to_numpy(int), g, model="4PL", invariance=spec, reference_group="reference",
                              item_names=items, max_iter=P["solver"]["max_iter"], tol=P["solver"]["tol"], n_quadpts=quad)
    cpu = time.process_time() - t
    coef = {lab_: dict(mean=float(fit.latent_distributions[i].mean[0]), var=float(fit.latent_distributions[i].cov[0, 0]),
                       items=[{kk: np.atleast_1d(v).astype(float).tolist() for kk, v in fit.model.get_group_model(i).get_item_parameters(j).items()}
                              for j in range(len(items))]) for i, lab_ in enumerate(fit.group_labels)}
    return dict(row=int(k), quadpts=quad, loglik=float(fit.log_likelihood), converged=bool(fit.converged), iterations=int(fit.n_iterations),
                parameters=int(fit.n_parameters), cpu_seconds=cpu, coefficients=coef)


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(src / "python_fits.csv", keep_default_na=False).query("Model == '4PL'").index
    res = {q: [] for q in (201, 61)}
    for k in rows:
        for q in (201, 61):
            r = fit_row(src, int(k), q); res[q].append(r)
            print(k, q, r["converged"], r["iterations"], round(r["cpu_seconds"], 1), flush=True)
    for q, v in res.items(): (out / f"python_v3_4pl_{q}.json").write_text(json.dumps(v))
    bench = {q: sum(r["cpu_seconds"] for r in v) for q, v in res.items()}
    bench["ratio_201_over_61"] = bench[201] / bench[61]; (out / "python_v3_4pl_cpu.json").write_text(json.dumps(bench, indent=1)); print(bench)
