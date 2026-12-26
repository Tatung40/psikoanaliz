"""python continuation.py sets|rcheck OUTDIR   from the repository root. Amendment 1: the 175 planned sets, or the R check cases."""
import hashlib, json, resource, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
for line in (HERE / "FREEZE.txt").read_text().splitlines()[1:]:                      # protocol 2 files must be unchanged
    digest, name = line.split()
    path = HERE / Path(name).name if name.startswith("..") else Path(name)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
from run import ITEMS, TRUTH, attempt, draw
REPS = sorted(r for first, r3 in ((4896, 0), (4816, 1), (4766, 2)) for r in range(first, 5000) if r % 3 == r3)
CHECK = (0, 1250, 2500, 3750)

if __name__ == "__main__":
    assert len(REPS) == 175
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    folder = Path(sys.argv[2]); done = {r["rep"]: r for f in folder.glob("2-[012].jsonl") for r in map(json.loads, f.open())}
    assert len(done) == 4825 and not set(done) & set(REPS) and set(done) | set(REPS) == set(range(5000))
    if sys.argv[1] == "sets":
        with (folder / "2-continuation.jsonl").open("x") as file:
            for rep in REPS:
                t = time.process_time(); x = draw(2, rep)
                r = dict(rep=rep, data=hashlib.sha256(x.tobytes()).hexdigest()[:8], hit=[0] * 32, reason=None)
                try:
                    _, v, se = attempt(x)
                    assert v.shape == se.shape == (32,) and np.isfinite(v).all() and (se > 0).all()
                    r.update(hit=(abs(v - TRUTH) <= 1.96 * se).astype(int).tolist(), v=v.round(7).tolist(), se=se.round(7).tolist())
                except Exception as error:
                    r["reason"] = f"{type(error).__name__}: {error}"
                r["cpu"] = round(time.process_time() - t, 4)
                file.write(json.dumps(r, ensure_ascii=False) + "\n"); file.flush()
    else:
        from validation.irt_recovery import cases
        def solve(name):
            rep = int(name.split("_")[1]); x = draw(2, rep); out, v, se = attempt(x); old = done[rep]
            assert hashlib.sha256(x.tobytes()).hexdigest()[:8] == old["data"] and np.max(abs(v - old["v"])) <= 1e-7 and np.max(abs(se - old["se"])) <= 1e-7
            return "GRM", x, ITEMS, out
        cases.solve = solve
        cases.main(sys.argv[3], [f"rep_{r}" for r in CHECK])
