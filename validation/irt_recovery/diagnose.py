"""Frozen diagnostic roster. No coverage extension or score-based selection."""
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from validation.irt_recovery.natural import GUESS, sim, native, poly, fit_partial


def peak():
    if sys.platform == "win32":
        buf = (ctypes.c_size_t * 10)()
        assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),
                                                        ctypes.byref(buf), ctypes.sizeof(buf))
        return int(buf[1])
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def roster():
    rows = Path("validation/poly_recovery/outcomes.tsv").read_text(encoding="utf8").splitlines()
    assert len(rows) == 5000
    for i, row in enumerate(rows):
        if row.split("\t")[0] != "OK":
            yield f"archive_{i}", "GRM", False, native.data(2,2,i)[1]
    for case, model in ((2,"GRM"),(4,"GPCM"),(6,"NRM"),(8,"PCM")):
        yield "general_"+model,model,False,native.data(case)[1][:400]
    for n,j,k in ((1000,10,10),(6000,10,4),(500,15,10)):
        for s in range(k):
            x = sim(n,j,3,"r",9000+s)
            name = f"{n}x{j}_{s}"
            yield "bounded_"+name,"3PL",False,x
            if (n,j,s) in GUESS:
                yield "optional_"+name,"3PL",True,x


def main(root):
    print(peak(),flush=True)
    previous = {}
    for file in root.glob("*/meta.json"):
        r = json.loads(file.read_text())
        previous[r["model"],r["natural"],r["fingerprint"]] = file.parent
    with (root.parent/"review.jsonl").open("x",encoding="utf8") as f:
        for name,m,opt,x in roster():
            sha = hashlib.sha256(x.tobytes()).hexdigest()
            d = previous.get((m,opt,sha))
            record = dict(case=name,sha256=sha)
            if d:
                previous_fit = json.loads((d/"python.json").read_text(encoding="utf8"))
                record.update(retained=d.name,result="boundary" if previous_fit["boundary"] else "interior")
            else:
                t = time.process_time()
                items = [f"I{j}" for j in range(x.shape[1])]
                try:
                    if name.startswith("archive"):
                        out = poly.fit_numeric(x,m,4,items)
                    else:
                        out = fit_partial(x,model=m,items=items,n_categories=None if m=="3PL" else 4,
                                          natural=opt,**poly.SETTINGS)
                    record.update(result="boundary" if out.masked_profile.get("boundary") else "interior")
                except ValueError as exc:
                    record.update(result="refused",reason=str(exc))
                record.update(cpu=time.process_time()-t,peak_bytes=peak())
            print(json.dumps(record,ensure_ascii=False),file=f,flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
