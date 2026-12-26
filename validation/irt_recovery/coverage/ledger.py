"""Complete 5,000-set ledger. python ledger.py summary | python ledger.py replay START STOP STEP   (from the repository root)"""
import base64, hashlib, sys, zlib
from pathlib import Path
import numpy as np
raw = zlib.decompress(base64.b64decode((Path(__file__).parent / "LEDGER.b64").read_text())); N = 5000
REP = np.frombuffer(raw, "<u2", N); DATA = np.frombuffer(raw, "u1", 4 * N, 2 * N).reshape(N, 4)
WORD = np.frombuffer(raw, "<u4", N, 6 * N); REFUSED = np.frombuffer(raw, "u1", N, 10 * N) == 1
HIT = (WORD[:, None] >> np.arange(31, -1, -1)) & 1                       # item order a, b1, b2, b3
ORIGINAL = ~(((REP % 3 == 0) & (REP >= 4896)) | ((REP % 3 == 1) & (REP >= 4816)) | ((REP % 3 == 2) & (REP >= 4766)))

if sys.argv[1] == "summary":
    assert np.array_equal(REP, np.arange(N)) and not HIT[REFUSED].any()
    print("sets", N, "original campaign", ORIGINAL.sum(), "continuation", (~ORIGINAL).sum(), "refused", REFUSED.sum(), REP[REFUSED].tolist())
    for name, s in (("slopes", np.arange(32) % 4 == 0), ("thresholds", np.arange(32) % 4 > 0)):
        m = HIT[:, s].mean(1); p, se = m.mean(), m.std(ddof=1) / N ** .5; lo, hi = p - 2.69 * se, p + 2.69 * se
        ok = REFUSED.sum() <= 50 and se <= .004 and abs(p - .95) <= .02 and lo >= .925 and hi <= .975
        print(f"{name}: covered {HIT[:, s].sum()} of {HIT[:, s].size}, {p:.6f}, MCSE {se:.6f}, band [{lo:.6f}, {hi:.6f}], all gates {bool(ok)}")
else:
    from run import TRUTH, attempt, draw
    reps = range(*map(int, sys.argv[2:5])); same = 0
    for rep in reps:
        x = draw(2, rep); hit, refused = np.zeros(32, int), False
        try:
            _, v, se = attempt(x); hit = (abs(v - TRUTH) <= 1.96 * se).astype(int)
        except ValueError:
            refused = True
        good = hashlib.sha256(x.tobytes()).digest()[:4] == DATA[rep].tobytes() and refused == REFUSED[rep] and np.array_equal(hit, HIT[rep]); same += good
        if not good: print("differs", rep)
    print(f"{same} of {len(reps)} sets reproduced")
