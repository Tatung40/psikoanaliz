"""Bootstrap pilot V2 (PROTOCOL_V2.json): fresh domain-separated seeds, append-only output, parallel workers, hard watchdog.
A crash after any V2 draw terminates V2 (no rerun)."""
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path
import numpy as np
from scipy.stats import chi2
from validation.joint_dif_bootstrap import bootstrap as B

HERE = Path(__file__).parent; P2 = json.loads((HERE / "PROTOCOL_V2.json").read_text()); NS = P2["seed_namespace"]
OUT = Path(P2["output_path"])


def seed_for(rep):
    return np.random.SeedSequence([NS["base"], NS["protocol"], NS["model_id"], NS["cell_id"], NS["family_id"], int(rep)])


def seed_manifest():
    return [dict(rep=r, entropy=[NS["base"], NS["protocol"], NS["model_id"], NS["cell_id"], NS["family_id"], r],
                 state=seed_for(r).generate_state(4).tolist()) for r in range(P2["replications"])]


def replicate(r):
    t0 = time.process_time(); led = []
    data_ss, *item_ss = seed_for(r).spawn(1 + len(B.STUDIED))
    x, g = B.generate(B.truth(), np.random.default_rng(data_ss))
    if not B.valid(x, g): return dict(rep=r, status="refusal: unobserved category", cpu=time.process_time() - t0), led
    try:
        h1 = B.fit(x, g, B.STUDIED); h0 = {s: B.fit(x, g, [i for i in B.STUDIED if i != s]) for s in B.STUDIED}
    except RuntimeError: raise
    except Exception as e:
        return dict(rep=r, status=f"refusal: {type(e).__name__}", cpu=time.process_time() - t0), led
    conv = bool(h1.converged and all(f.converged for f in h0.values())); items = {}
    for s, sseq in zip(B.STUDIED, item_ss):
        L, df, reason = B.lr(h1, h0[s]); p0 = B.params(h0[s]); B.verify_h0(p0, s); exceed = fails = 0
        for b, bs in enumerate(sseq.spawn(P2["B"])):
            t = time.process_time(); xb, gb = B.generate(p0, np.random.default_rng(bs)); st = "ok"; Lb = np.inf
            if not B.valid(xb, gb): st = "refusal: unobserved category"
            else:
                try:
                    f1 = B.fit(xb, gb, B.STUDIED); f0 = B.fit(xb, gb, [i for i in B.STUDIED if i != s]); Lb, _, _ = B.lr(f1, f0)
                    if not (f1.converged and f0.converged and np.isfinite(Lb)): st = "nonconverged"; Lb = np.inf
                except RuntimeError: raise
                except Exception as e: st = f"refusal: {type(e).__name__}"; Lb = np.inf
            fails += st != "ok"; exceed += Lb >= L
            led.append(dict(rep=r, item=s, draw=b, status=st, LR_star=None if not np.isfinite(Lb) else float(Lb), cpu=time.process_time() - t))
        items[s] = dict(LR=float(L), df=int(df), p_chi2=float(chi2.sf(L, df)) if conv and np.isfinite(L) and L >= 0 else None,
                        p_boot=(1 + exceed) / (P2["B"] + 1) if conv else None, boot_failures=fails, active_H0=B.actives(h0[s]), reason=reason)
    return dict(rep=r, status="ok", conv=conv, active_H1=B.actives(h1), items=items, decision="WITHHELD", cpu=time.process_time() - t0), led


def _work(r):
    try: return replicate(r)
    except Exception: return dict(rep=r, status="CRASH", trace=traceback.format_exc()[-1500:]), []


def main(job):
    out = OUT / f"job_{job:02d}"; out.mkdir(parents=True, exist_ok=False)          # append-only: never reuse a directory
    reps = list(range(job * P2["reps_per_job"], (job + 1) * P2["reps_per_job"])); deadline = time.time() + 60 * P2["watchdog_minutes_per_job"]
    workers = min(os.cpu_count() or 1, P2["max_workers"]); crashed = False
    with mp.get_context("fork").Pool(workers) as pool, open(out / "reps.jsonl", "a") as R, open(out / "ledger.jsonl", "a") as Lg:
        it = pool.imap_unordered(_work, reps)
        for _ in reps:
            left = deadline - time.time()
            try: rec, led = it.next(timeout=max(left, 1))
            except mp.TimeoutError:
                R.write(json.dumps(dict(status="WATCHDOG", job=job)) + "\n"); pool.terminate(); print("WATCHDOG: V2 INCOMPLETE"); sys.exit(3)
            for l in led: Lg.write(json.dumps(l) + "\n")
            R.write(json.dumps(rec, default=float) + "\n"); R.flush(); Lg.flush()
            print("rep", rec["rep"], rec["status"], flush=True)                     # status only; no outcome printed
            if rec["status"] == "CRASH": crashed = True; pool.terminate(); break
    (out / "job.json").write_text(json.dumps(dict(job=job, workers=workers, crashed=crashed)))
    if crashed: print("CRASH: V2 TERMINATED (no rerun)"); sys.exit(2)


if __name__ == "__main__":
    if sys.argv[1] == "manifest":
        Path(sys.argv[2]).write_text(json.dumps(seed_manifest(), indent=0) + "\n")
    else:
        main(int(sys.argv[1]))
