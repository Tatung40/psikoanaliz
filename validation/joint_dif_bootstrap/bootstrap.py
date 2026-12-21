"""Constrained parametric-bootstrap LR for joint 3-group omnibus DIF (3PL), falsification pilot. See PROTOCOL.json."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2
import mirt
from mirt.multigroup.invariance import InvarianceSpec
from core.python_mirt_dif import check_fit, _check_equal, _active_bounds, gate, holm

HERE = Path(__file__).parent; P = json.loads((HERE / "PROTOCOL.json").read_text())
SEED = json.loads((HERE / "AMENDMENT_1.json").read_text())["seed_value"]   # numeric form of the preregistered seed text
SRC = Path("validation/evidence/python_mirt_dif_joint_305/baseline")
ITEMS = [f"M{k}" for k in range(1, 13)]; STUDIED = P["studied"]; ANCHORS = [i for i in ITEMS if i not in STUDIED]
GROUPS = ["reference", "F0", "F1"]; SIZES = P["group_sizes"]


def fit(x, g, free):
    """Production H1/H0 fit: identical settings and constraint verification as core.python_mirt_dif.analyze_joint (Omnibus)."""
    ix = [ITEMS.index(i) for i in free] or None
    f = mirt.fit_multigroup(x, g, model="3PL", invariance=InvarianceSpec("strict", free_discrimination=ix, free_intercepts=ix),
                            reference_group="reference", item_names=ITEMS, **P["solver"])
    check_fit(f, ANCHORS); _check_equal(f, ITEMS, list(free), list(free))   # raises on any constraint violation -> STOP
    return f


def params(f):
    return {lab: dict(mean=float(f.latent_distributions[i].mean[0]), sd=float(np.sqrt(f.latent_distributions[i].cov[0, 0])),
                      a=np.array([np.asarray(f.model.get_group_model(i).get_item_parameters(j)["discrimination"]).ravel()[0] for j in range(12)]),
                      b=np.array([np.asarray(f.model.get_group_model(i).get_item_parameters(j)["difficulty"]).ravel()[0] for j in range(12)]),
                      c=np.array([np.asarray(f.model.get_group_model(i).get_item_parameters(j)["guessing"]).ravel()[0] for j in range(12)]))
            for i, lab in enumerate(f.group_labels)}


def truth():
    """Type-I generator: archived 3PL full-scope Omnibus H1 fit (row 44); studied items in F0/F1 set to the reference values (no DIF).
    Guessing parameters are kept exactly as estimated (many exactly 0: true values ON the model boundary)."""
    c = json.loads((SRC / "python_coefficients.json").read_text())[P["truth_row"]]
    t = {g: dict(mean=c[g]["mean"], sd=float(np.sqrt(c[g]["var"])), a=np.array([q["discrimination"][0] for q in c[g]["items"]]),
                 b=np.array([q["difficulty"][0] for q in c[g]["items"]]), c=np.array([q["guessing"][0] for q in c[g]["items"]])) for g in GROUPS}
    for g in ("F0", "F1"):
        for s in STUDIED:
            j = ITEMS.index(s); t[g]["a"][j], t[g]["b"][j], t[g]["c"][j] = t["reference"]["a"][j], t["reference"]["b"][j], t["reference"]["c"][j]
    return t


def verify_h0(p, item):
    """The generator must satisfy the H0 it represents exactly: anchors and the tested item equal in all groups."""
    for nm in ("a", "b", "c"):
        for j, it in enumerate(ITEMS):
            if it in ANCHORS + [item] and not all(p[g][nm][j] == p["reference"][nm][j] for g in GROUPS):
                raise RuntimeError(f"STOP: H0 generator violates equality {it}/{nm}")


def generate(p, rng):
    xs, gs = [], []
    for g in GROUPS:
        th = rng.normal(p[g]["mean"], p[g]["sd"], SIZES[g])
        pr = p[g]["c"] + (1 - p[g]["c"]) / (1 + np.exp(-p[g]["a"] * (th[:, None] - p[g]["b"])))
        xs.append((rng.random(pr.shape) < pr).astype(int)); gs += [g] * SIZES[g]
    return np.vstack(xs), np.array(gs)


def valid(x, g):
    return all(set(x[g == k][:, j]) == {0, 1} for k in GROUPS for j in range(12))


def actives(f):
    """Number of item parameters on a physical bound (production rule, tolerance 1e-6)."""
    return len(_active_bounds(f))


def lr(free_fit, con_fit):
    v, df, reason = gate(con_fit, free_fit, "3PL")
    return v, df, reason


def replicate(r, ledger, deadline):
    ss = np.random.SeedSequence([SEED, r]); data_ss, *item_ss = ss.spawn(1 + len(STUDIED))
    rec = dict(rep=r, status="ok", t0=time.process_time())
    x, g = generate(truth(), np.random.default_rng(data_ss))
    if not valid(x, g): rec.update(status="refusal: unobserved category"); return rec
    try:
        h1 = fit(x, g, STUDIED); h0 = {s: fit(x, g, [i for i in STUDIED if i != s]) for s in STUDIED}
    except RuntimeError: raise
    except Exception as e:
        rec.update(status=f"refusal: {type(e).__name__}"); return rec
    rec["conv"] = bool(h1.converged and all(f.converged for f in h0.values()))
    rec["active_H1"] = actives(h1); out = {}
    for s, sseq in zip(STUDIED, item_ss):
        L, df, reason = lr(h1, h0[s]); p_chi = float(chi2.sf(L, df)) if rec["conv"] and np.isfinite(L) and L >= 0 else np.nan
        p0 = params(h0[s]); verify_h0(p0, s); exceed = 0; fails = 0; stars = []
        for b, bs in enumerate(sseq.spawn(P["B"])):
            if time.time() > deadline: raise TimeoutError("watchdog")
            t = time.process_time(); xb, gb = generate(p0, np.random.default_rng(bs)); st = "ok"
            if not valid(xb, gb): st = "refusal: unobserved category"; Lb = np.inf
            else:
                try:
                    f1 = fit(xb, gb, STUDIED); f0 = fit(xb, gb, [i for i in STUDIED if i != s])
                    Lb, _, _ = lr(f1, f0)
                    if not (f1.converged and f0.converged and np.isfinite(Lb)): st = "nonconverged"; Lb = np.inf
                except RuntimeError: raise
                except Exception as e: st = f"refusal: {type(e).__name__}"; Lb = np.inf
            fails += st != "ok"; exceed += Lb >= L; stars.append(None if not np.isfinite(Lb) else float(Lb))
            ledger.write(json.dumps(dict(rep=r, item=s, draw=b, status=st, LR_star=stars[-1], cpu=time.process_time() - t)) + "\n"); ledger.flush()
        out[s] = dict(LR=float(L), df=int(df), p_chi2=p_chi, p_boot=(1 + exceed) / (P["B"] + 1) if rec["conv"] else np.nan,
                      boot_failures=fails, active_H0=actives(h0[s]), reason=reason)
    rec["items"] = out; rec["cpu"] = time.process_time() - rec.pop("t0"); return rec


def main(shard, out):
    out.mkdir(parents=True, exist_ok=True); reps = list(range(shard * P["reps_per_shard"], (shard + 1) * P["reps_per_shard"]))
    deadline = time.time() + 60 * P["watchdog_minutes_per_shard"]
    with open(out / f"ledger_{shard}.jsonl", "a") as ledger, open(out / f"reps_{shard}.jsonl", "a") as R:
        for r in reps:
            try: rec = replicate(r, ledger, deadline)
            except TimeoutError: R.write(json.dumps(dict(rep=r, status="TIMEOUT")) + "\n"); print("WATCHDOG STOP"); return
            R.write(json.dumps(rec, default=float) + "\n"); R.flush(); print(json.dumps(rec, default=float)[:400], flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
