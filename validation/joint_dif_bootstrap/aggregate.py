"""Append-only evidence -> Type-I / FWER with exact Clopper-Pearson intervals. Refusals, timeouts and NaN p count as non-rejections."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import beta
from validation.joint_dif_bootstrap.bootstrap import P, STUDIED
from core.python_mirt_dif import holm


def cp(k, n, a=0.05):
    return (0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k)))


def main(d):
    d = Path(d); reps = {}
    for f in sorted(d.glob("reps_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line); reps[r["rep"]] = r
    led = [json.loads(l) for f in sorted(d.glob("ledger_*.jsonl")) for l in f.read_text().splitlines()]
    planned = P["shards"] * P["reps_per_shard"]; n = len(reps); a = P["alpha"]; res = dict(planned=planned, completed=n)
    for m in ("chi2", "boot"):
        rej = {s: 0 for s in STUDIED}; fw = 0
        for r in reps.values():
            ps = [r.get("items", {}).get(s, {}).get(f"p_{m}") for s in STUDIED]; ps = [np.nan if p is None else p for p in ps]
            for s, p in zip(STUDIED, ps): rej[s] += bool(np.isfinite(p) and p <= a)
            fw += bool(np.nanmin(np.r_[holm(ps), 2.0]) <= a)
        res[m] = dict(type1={s: dict(k=k, n=n, rate=k / n if n else None, cp95=cp(k, n)) for s, k in rej.items()},
                      fwer=dict(k=fw, n=n, rate=fw / n if n else None, cp95=cp(fw, n)))
        res[m]["pass"] = bool(n == planned and all(v["cp95"][0] <= a <= v["cp95"][1] and v["rate"] <= P["gates"]["point_max"] for v in res[m]["type1"].values())
                              and res[m]["fwer"]["cp95"][0] <= a and res[m]["fwer"]["rate"] <= P["gates"]["point_max"])
    st = [r.get("status") for r in reps.values()]; bf = [l["status"] for l in led]
    res["observed_refusal_or_timeout_rate"] = sum(s != "ok" for s in st) / max(n, 1)
    res["observed_nonconverged"] = sum(1 for r in reps.values() if r.get("conv") is False)
    res["bootstrap_draws"] = len(bf); res["bootstrap_failure_rate"] = sum(s != "ok" for s in bf) / max(len(bf), 1)
    res["active_bound_rate_H1"] = float(np.mean([r.get("active_H1", 0) > 0 for r in reps.values()])) if n else None
    res["cpu_hours"] = (sum(r.get("cpu", 0) for r in reps.values())) / 3600
    res["stop"] = [k for k, v in (("observed failure rate", res["observed_refusal_or_timeout_rate"] > P["failure_rate_max"]),
                                  ("bootstrap failure rate", res["bootstrap_failure_rate"] > P["failure_rate_max"]),
                                  ("incomplete", n < planned)) if v]
    res["inference"] = "WITHHELD"
    (d / "summary.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
