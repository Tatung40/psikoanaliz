"""Writes one folder per case from the public routes. Usage: python cases.py OUTDIR [case ...]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit, softmax
from core.irt_masked_univariate import fit_partial, curvature, observed_EAP
from core import irt_observed_binary as binary, irt_observed_polytomous as poly
from core import irt_polytomous_modal_completion as poly_scores, irt_modal_completion as binary_scores
from validation.poly_recovery import native
from validation.integrated_irt.check import sim
FIX = Path("tests/fixtures/irt_b11/data_irt3pl_ok.csv"); FIX2 = Path("tests/fixtures/irt_b10/data_irt2pl_ok.csv")


def ordinal(model, N, J, C, seed, miss=0., block=False, blank=0):
    r = np.random.default_rng(seed); m = C - 1; t = r.normal(size=N)[:, None, None]
    a = r.uniform(.8, 1.9, J)[:, None]; loc = np.linspace(-.9, .9, J)[:, None]; b = loc + np.linspace(-1.1, 1.1, m)
    if model == "GRM":
        F = expit(a * (t - b)); P = -np.diff(np.concatenate([np.ones((N, J, 1)), F, np.zeros((N, J, 1))], 2), axis=2)
    elif model == "NRM":
        s = np.sort(r.uniform(.3, 1.8, (J, m)), 1); P = softmax(np.concatenate([np.zeros((N, J, 1)), s * t + r.uniform(-.6, .6, (J, m))], 2), axis=2)
    else:
        P = softmax(np.concatenate([np.zeros((N, J, 1)), np.cumsum((1. if model == "PCM" else a) * (t - b), 2)], 2), axis=2)
    x = (r.random((N, J))[..., None] > P.cumsum(2)[..., :-1]).sum(2).astype(float)
    x[r.random(x.shape) < miss] = np.nan
    if block:
        x[:N // 3, 2 * J // 3:] = np.nan; x[-(N // 3):, :J // 3] = np.nan
    x[:blank] = np.nan
    return x


CASES = {  # name: (model, estimation, common a, categories, data)
    "gpcm_complete_500x8x4": ("GPCM", "ML", False, 4, lambda: native.data(3)[1]),
    "grm_complete_500x8x4": ("GRM", "ML", False, 4, lambda: native.data(1)[1]),
    "grm_masked_refused_seed9": ("GRM", "ML", False, 4, lambda: native.data(2, 2, 9)[1]),
    "grm_masked_350x12x5": ("GRM", "ML", False, 5, lambda: ordinal("GRM", 350, 12, 5, 1, .15)),
    "grm_masked_120x5x3_blank": ("GRM", "ML", False, 3, lambda: ordinal("GRM", 120, 5, 3, 2, .1, blank=2)),
    "gpcm_masked_900x9x3_block": ("GPCM", "ML", False, 3, lambda: ordinal("GPCM", 900, 9, 3, 3, 0., True)),
    "pcm_masked_250x10x5": ("PCM", "ML", False, 5, lambda: ordinal("PCM", 250, 10, 5, 4, .3)),
    "nrm_masked_1200x6x4": ("NRM", "ML", False, 4, lambda: ordinal("NRM", 1200, 6, 4, 5, .1)),
    "1pl_fixed_map_350x6": ("1PL", "MAP", False, 2, lambda: sim(350, 6, 1, "r", 20261226)),
    "1pl_fixed_ml_350x6": ("1PL", "ML", False, 2, lambda: sim(350, 6, 1, "r", 20261226)),
    "1pl_common_map_400x8": ("1PL", "MAP", True, 2, lambda: sim(400, 8, 1, "r", 9000)),
    "2pl_map_700x15_block": ("2PL", "MAP", False, 2, lambda: sim(700, 15, 2, "block", 20261227)),
    "2pl_map_complete": ("2PL", "MAP", False, 2, lambda: pd.read_csv(FIX2).to_numpy(float)),
    "3pl_ml_interior_6000x10": ("3PL", "ML", False, 2, lambda: sim(6000, 10, 3, "r", 9003)),
    "3pl_ml_interior_1000x10": ("3PL", "ML", False, 2, lambda: sim(1000, 10, 3, "r", 9000)),
    "3pl_ml_boundary_1000x10": ("3PL", "ML", False, 2, lambda: sim(1000, 10, 3, "r", 9002)),
    "3pl_ml_complete": ("3PL", "ML", False, 2, lambda: pd.read_csv(FIX).to_numpy(float)),
}


def solve(name):
    model, est, common, C, data = CASES[name]; x = data(); items = [f"I{j}" for j in range(x.shape[1])]
    if np.isnan(x).any():
        out = fit_partial(x, model=model, estimation=est, common_discrimination=common, items=items,
                          n_categories=C if C > 2 else None, max_iter=500, tol=1e-4, n_quadpts=61)
    elif C > 2:
        out = poly.fit_numeric(x, model, C, items)
    else:
        out = binary.fit_numeric(x, model, est, items)
    return model, x, items, out


def main(target, names):
    for name in names or CASES:
        d = Path(target) / name; d.mkdir(parents=True, exist_ok=True)
        try:
            model, x, items, out = solve(name)
        except ValueError as error:
            print(name, "REFUSED", error, flush=True); continue
        r = curvature(out, x, items); t = r["tables"]; first = next(iter(t.values()))
        people = {"EAP": observed_EAP(out, x)}
        module = poly_scores if out.n_categories else binary_scores
        for method in ("MAP", "MLE", "WLE"):
            people[method] = module.person_scores(out, x, method=method)
        np.savetxt(d / "x", np.where(np.isnan(x), -1, x), fmt="%d", delimiter=",")
        np.savetxt(d / "est", first["Kestirim"], fmt="%.17g")
        if "Ortak_Kovaryans" in t:
            np.savetxt(d / "cov", t["Ortak_Kovaryans"].iloc[:, 1:].to_numpy(float), fmt="%.17g", delimiter=",")
        np.savetxt(d / "people", np.column_stack([p[c] for p in people.values() for c in ("Yetenek (θ)", "SH (θ)")]), fmt="%.17g", delimiter=",")
        case = out.masked_profile["case"]
        (d / "meta.json").write_text(json.dumps(dict(model=case, estimation=out.estimation, C=out.n_categories or 2, LL=r["metadata"]["LogLik"],
            objective=r["metadata"]["Amaç"], score=r["metadata"]["KKT_N"], boundary=list(out.masked_profile.get("boundary") or []))))
        scored = " ".join(f"{k} {int(p['Yetenek (θ)'].notna().sum())}" for k, p in people.items())
        print(f"{name}: shape {x.shape}, missing {int(np.isnan(x).sum())}, score/N {r['metadata']['KKT_N']:.1e}, SE {'yes' if 'Ortak_Kovaryans' in t else 'withheld'}, scores {scored}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
