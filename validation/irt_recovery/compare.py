"""Before/after on identical data. Works on the unpatched and the patched tree. Usage: python compare.py [ARCHIVED_COUNT]"""
import sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
sys.path[:0] = ["", str(Path(__file__).parent)]
from core import irt_masked_univariate as masked, irt_observed_binary as binary, irt_polytomous_methods as scores
from core.irt_python_mirt_adapter import fit_python_mirt
from core.polytomous_information import physical
from validation.integrated_irt.check import sim
from validation.poly_recovery import native
try:
    from core import irt_observed_polytomous as poly, irt_polytomous_modal_completion as scores
except ImportError:
    poly = None
S = dict(max_iter=500, tol=1e-4, n_quadpts=61); names = lambda x: [f"I{j}" for j in range(x.shape[1])]


def attempt(label, run):
    try:
        out = run(); note = "result"
        if (getattr(out, "masked_profile", None) or {}).get("boundary"): note = "boundary point, SE withheld"
    except ValueError as error:
        note = f"refused: {error}"[:110]
    print(f"{label:34s} {note}", flush=True); return note


x = native.data(3)[1]
attempt("GPCM complete 500x8x4", lambda: poly.fit_numeric(x, "GPCM", 4, names(x)) if poly else physical(native.fit("GPCM", x), x))
for case, model in ((2, "GRM"), (4, "GPCM"), (6, "NRM"), (8, "PCM")):
    y = native.data(case)[1][:400]
    attempt(f"{model} masked 400x8x4", lambda: masked.fit_partial(y, model=model, n_categories=4, items=names(y), **S))
z = sim(350, 6, 1, "r", 20261226)
for est, common in (("ML", False), ("MAP", False), ("MAP", True)):
    attempt(f"1PL {'common' if common else 'fixed'} {est} masked 350x6", lambda: masked.fit_partial(z, model="1PL", estimation=est, common_discrimination=common, items=names(z), **S))
y = sim(700, 15, 2, "block", 20261227)
attempt("2PL MAP masked 700x15", lambda: masked.fit_partial(y, model="2PL", estimation="MAP", items=names(y), **S))
binary.COMPLETE = binary.COMPLETE | {("2PL", "MAP")}
f = pd.read_csv("tests/fixtures/irt_b10/data_irt2pl_ok.csv")
priors = None
if poly is None:                                   # the frozen solver would otherwise receive the default 2PL prior set
    import mirt.estimation.priors as P
    P.default_priors = lambda case: {"discrimination": P.LogNormalPrior(mu=0, sigma=.5)}
attempt("2PL MAP complete 1200x10", lambda: binary.fit_numeric(f, "2PL", "MAP", list(f)))
print("3PL ML masked 1000x10, ten seeds  ", dict(Counter(attempt("   seed %d" % s, lambda: masked.fit_partial(sim(1000, 10, 3, "r", 9000 + s), model="3PL", items=names(np.empty((1, 10))), **S)) for s in range(10))))
v = native.data(1)[1]; out = native.fit("GRM", v)
for method in ("MAP", "MLE"):
    print(f"GRM complete 500x8x4 {method} scores", int(scores.person_scores(out, v, method=method)["Yetenek (θ)"].notna().sum()), "of", len(v))
count = int(sys.argv[1]) if len(sys.argv) > 1 else 0
if poly and count:
    rows = [line.split("\t")[0] for line in open("validation/poly_recovery/outcomes.tsv")]; tally = Counter()
    for rep in [i for i, s in enumerate(rows) if s != "OK"][:count]:
        try: poly.fit_numeric(native.data(2, 2, rep)[1], "GRM", 4, list("ABCDEFGH")); tally[rows[rep], "solved"] += 1
        except ValueError: tally[rows[rep], "refused"] += 1
    print("Archived masked GRM refusals:", dict(tally))
