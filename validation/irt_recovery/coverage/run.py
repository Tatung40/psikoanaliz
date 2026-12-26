"""python run.py STAGE SHARD SHARDS OUTDIR   (from the repository root, thread counts 1)"""
import hashlib, json, resource, sys, time
from pathlib import Path
import numpy as np
from scipy.special import expit
from core import irt_observed_polytomous as poly
from core.irt_masked_univariate import fit_partial, curvature
T = {k: np.array(v) for k, v in json.loads(Path("validation/poly_recovery/manifest.json").read_text())["truth"]["GRM"].items()}
TRUTH = np.c_[T["discrimination"], T["thresholds"]].ravel()
MASK = np.random.default_rng(2026120502).random((500, 8)) < .05
ITEMS = [f"I{j}" for j in range(8)]


def draw(stage, rep):
    rng = np.random.default_rng(np.random.SeedSequence([20261226, 324, 2941, 2, stage, rep, 0]))
    th = rng.standard_normal(500)[:, None, None]
    F = expit(T["discrimination"][:, None] * (th - T["thresholds"]))
    P = -np.diff(np.concatenate([np.ones_like(F[:, :, :1]), F, np.zeros_like(F[:, :, :1])], 2), axis=2)
    x = (rng.random((500, 8))[..., None] > P.cumsum(axis=2)[:, :, :-1]).sum(2).astype(float)
    x[MASK] = np.nan
    return x


def attempt(x):
    out = fit_partial(x, model="GRM", n_categories=4, items=ITEMS, **poly.SETTINGS)
    t = curvature(out, x, ITEMS)["tables"]["Madde_Egrilik_SS"]
    return out, t["Kestirim"].to_numpy(), t["Gözlenen bilgi eğrilik SS"].to_numpy()


if __name__ == "__main__":
    stage, shard, shards, folder = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    if stage == 2:
        resource.setrlimit(resource.RLIMIT_CPU, (383, 383))
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{stage}-{shard}.jsonl").open("x") as file:
        for rep in range(shard, 20 if stage == 1 else 5000, shards):
            t = time.process_time(); x = draw(stage, rep)
            r = dict(rep=rep, data=hashlib.sha256(x.tobytes()).hexdigest()[:8], hit=[0] * 32, reason=None)
            try:
                _, v, se = attempt(x)
                assert v.shape == se.shape == (32,) and np.isfinite(v).all() and (se > 0).all()
                r.update(hit=(abs(v - TRUTH) <= 1.96 * se).astype(int).tolist(), v=v.round(7).tolist(), se=se.round(7).tolist())
            except Exception as error:
                r["reason"] = f"{type(error).__name__}: {error}"
            r["cpu"] = round(time.process_time() - t, 4)
            file.write(json.dumps(r, ensure_ascii=False) + "\n"); file.flush()
