"""V2 aggregation: Type-I / FWER with exact CP intervals; refusals, timeouts, None p count as non-rejections. Decisions WITHHELD."""
import json
import sys
from pathlib import Path
import numpy as np
from validation.joint_dif_bootstrap.v2 import P2, OUT
from validation.joint_dif_bootstrap.aggregate import cp
from validation.joint_dif_bootstrap.bootstrap import STUDIED
from core.python_mirt_dif import holm


def main():
    reps, led, term = {}, [], []
    for j in sorted(OUT.glob("job_*")):
        for l in (j / "reps.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r.get("status") in ("CRASH", "WATCHDOG"): term.append(r.get("status")); continue
            reps[r["rep"]] = r
        led += [json.loads(l) for l in (j / "ledger.jsonl").read_text().splitlines()]
    n = P2["replications"]; a = P2["alpha"]; res = dict(planned=n, completed=len(reps), terminated=sorted(set(term)))
    for m in ("chi2", "boot"):
        rej = {s: 0 for s in STUDIED}; fw = 0
        for r in reps.values():
            ps = [(r.get("items") or {}).get(s, {}).get(f"p_{m}") for s in STUDIED]; ps = [np.nan if p is None else p for p in ps]
            for s, p in zip(STUDIED, ps): rej[s] += bool(np.isfinite(p) and p <= a)
            fw += bool(np.nanmin(np.r_[holm(ps), 2.0]) <= a)
        res[m] = dict(type1={s: dict(k=k, n=n, rate=k / n, cp95=cp(k, n)) for s, k in rej.items()}, fwer=dict(k=fw, n=n, rate=fw / n, cp95=cp(fw, n)))
        g = P2["gates"]
        res[m]["pass"] = bool(not term and len(reps) == n and all(v["cp95"][0] <= a <= v["cp95"][1] and v["rate"] <= g["point_max"] for v in res[m]["type1"].values())
                              and res[m]["fwer"]["cp95"][0] <= a and res[m]["fwer"]["rate"] <= g["point_max"])
    st = [r["status"] for r in reps.values()]; bs = [l["status"] for l in led]
    res.update(observed_refusal_rate=sum(s != "ok" for s in st) / n, observed_nonconverged=sum(r.get("conv") is False for r in reps.values()),
               bootstrap_draws=len(bs), bootstrap_failure_rate=sum(s != "ok" for s in bs) / max(len(bs), 1),
               active_bound_rate_H1=float(np.mean([r.get("active_H1", 0) > 0 for r in reps.values()])) if reps else None,
               cpu_process_hours=sum(r.get("cpu", 0) for r in reps.values()) / 3600, decision="WITHHELD")
    res["stop"] = [k for k, v in (("terminated", bool(term)), ("incomplete", len(reps) < n), ("observed failure rate", res["observed_refusal_rate"] > P2["failure_rate_max"]),
                                  ("bootstrap failure rate", res["bootstrap_failure_rate"] > P2["failure_rate_max"])) if v]
    (OUT / "summary.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
