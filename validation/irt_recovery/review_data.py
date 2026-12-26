"""Prepare the independent R inputs without Python fits or coefficients."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from validation.irt_recovery import cases, natural

HERE = Path(__file__).parent
CHECK = (0, 1250, 2500, 3750)


def coverage():
    # Only import the generator definitions. The original Unix CPU-limited
    # campaign entry point is never called, including on Windows.
    source = (HERE/"coverage/run.py").read_text(encoding="utf8").split('if __name__')[0]
    ns = {}
    exec(compile(source.replace("resource, ", ""), "coverage/run.py", "exec"), ns)
    assert ns["MASK"].sum() == 194
    return ns


def inputs():
    for name,(model,est,common,c,fn) in cases.CASES.items():
        if model == "1PL":
            model += "_common" if common else "_fixed"
        yield name, model, est, c, False, fn()
    for name,(model,c,fn) in natural.CASES.items():
        if model != "3PL" or name in {"3pl_1000x10_4","3pl_1000x10_8","3pl_1000x10_9"}:
            yield name, model, "ML", c, True, fn()
    cov = coverage()
    for rep in CHECK:
        yield f"rep_{rep}", "GRM", "ML", 4, False, cov["draw"](2,rep)


def prepare(root):
    for index,(name,model,est,c,opt,x) in enumerate(inputs()):
        d = root/name
        d.mkdir(parents=True)
        np.savetxt(d/"x",np.where(np.isnan(x),-1,x),fmt="%d",delimiter=",")
        m = dict(index=index,model=model,estimation=est,C=c,natural=opt,
                 fingerprint=hashlib.sha256(x.tobytes()).hexdigest(),
                 source=hashlib.sha256((d/"x").read_bytes()).hexdigest())
        (d/"meta.json").write_text(json.dumps(m))
    assert index == 42


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
