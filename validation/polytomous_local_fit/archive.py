"""Condense the R output to the values the permanent test reads. Usage: PYTHONPATH=. python archive.py CASES MIRT148 MIRT149 BINARY.json"""
import json
import sys
from pathlib import Path

import numpy as np

from validation.polytomous_local_fit.compare import array

KEEP = ("GRM_mixed", "GRM_skewed", "GRM_missing", "GRM_extreme", "PCM_mixed", "PCM_missing", "GPCM_mixed", "GPCM_skewed", "RSM_mixed", "RSM_missing",
        "NRM_mixed", "NRM_missing")


def text(data):
    """One string per person; a missing response is a dot."""
    return ["".join("." if v in (None, "NA") else str(int(v)) for v in row) for row in data]


def number(v):
    return None if v is None or not np.isfinite(v) else float(f"{v:.13g}")


def main(cases, first, second, binary):
    out = dict(cases={}, binary={})
    for name in KEEP:
        case = json.loads((Path(cases) / f"{name}.json").read_text())
        old, new = (json.loads((Path(p) / f"{name}.json").read_text()) for p in (first, second))
        J, m = len(case["K"]), old["fixed"]
        up = np.triu_indices(J, 1)
        values = dict(X2=array(m["LD"]).T[up], G2=np.abs(array(m["LDG2"]).T[up]), p=array(m["LD_df"])[up], V=array(m["LD"])[up])
        if case["model"] != "NRM":
            values.update(Q3=array(m["Q3"])[up], sx2=array(m["sx2"]["stat"]), sx2_df=array(m["sx2"]["df"]), sx2_p=array(m["sx2"]["p"]),
                          rmsea=array(m["sx2"]["rmsea"]))
        gaps = [np.nanmax(np.abs(array(m[k]) - array(new["fixed"][k]))) for k in ("LD", "LDG2")]
        assert max(gaps) < 1e-9, (name, gaps)                       # both versions of mirt give the same values
        out["cases"][name] = dict(model=case["model"], K=case["K"], nodes=case["nodes"], sd=case["sd"], slope=case["slope"],
                                  intercept=case["intercept"], loglik=case["loglik"], data=text(case["data"]),
                                  mirt={k: [number(t) for t in v] for k, v in values.items()})
    ref = json.loads(Path(binary).read_text())
    for name, case in json.loads((Path(binary).parent / "bin.json").read_text()).items():
        r = ref["cases"][name]
        out["binary"][name] = dict({k: case[k] for k in "abcd"}, data=text(case["data"]),
                                   mirt=dict(X2=[number(abs(v)) for v in r["X2"]], G2=[number(abs(v)) for v in r["G2"]], V=[number(v) for v in r["V"]]))
    target = Path(__file__).with_name("reference_values.json")
    target.write_text(json.dumps(out, indent=None, separators=(",", ":")) + "\n")
    print(target, target.stat().st_size)


if __name__ == "__main__":
    main(*sys.argv[1:])
