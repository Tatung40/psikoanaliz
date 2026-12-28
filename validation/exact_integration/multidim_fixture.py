"""Fixed items and adversarial response rows for multidim.R (seeded; no fitting). Run from the repository root."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def outcome(name, slopes, places, r, x):
    """The part of a page result that core.irt_multidim_modes reads."""
    from types import SimpleNamespace
    key = {"2PL": ("slopes", "intercepts"), "GRM": ("discrimination", "thresholds"), "GPCM": ("discrimination", "steps"), "NRM": ("slopes", "intercepts")}[name]
    model = SimpleNamespace(parameters=dict(zip(key, (slopes, places))))
    return dict(model=name, fit=SimpleNamespace(model=model), covariance=np.array([[1, r], [r, 1]]), coded=pd.DataFrame(x))


def sets():
    g = np.random.default_rng(20261226)
    for name, J, slope, r in (("2PL", 12, 1.2, .3), ("2PL", 30, 2.8, .6), ("GRM", 8, 1.5, .5), ("GRM", 14, 3., -.4), ("GPCM", 8, 1.2, .5), ("NRM", 8, 1.3, .2)):
        a = np.zeros((J, 2)); a[np.arange(J), np.arange(J) % 2] = g.uniform(.7, 1.3, J) * slope; a[:2] += .4        # two items load on both
        C = 2 if name == "2PL" else 4; x = g.integers(0, C, (6, J)).astype(float)
        x[0] = 0; x[1] = C - 1; x[2] = np.where(np.arange(J) % 2, C - 1, 0); x[3] = np.where(a.sum(1) > np.median(a.sum(1)), C - 1, 0); x[4, ::3] = np.nan
        if name == "2PL":
            places = g.normal(0, 1.5, J)
        elif name == "NRM":
            places = np.c_[np.zeros(J), g.normal(0, 1, (J, 3))]; s = g.normal(0, slope, (J, 4, 2)); s[:, 0] = 0; a = s
        else:
            places = np.sort(g.normal(0, 1, (J, 3)), 1) + np.array([-.3, 0, .3])
        yield name, a, places, r, x


if __name__ == "__main__":
    from core import irt_multidim_modes as M
    items, rows = [], []
    for s, (name, a, places, r, x) in enumerate(sets(), 1):
        kind, A, B = M.items(outcome(name, a, places, r, x))
        for j in range(len(A)):
            for c in range(B.shape[1]):
                v = A[j] if kind == "graded" else A[j, c]
                items.append(dict(set=s, model=name, r=r, item=j + 1, cat=c, a1=repr(float(v[0])), a2=repr(float(v[1])), d=repr(float(B[j, c]))))
        rows += [dict(set=s, **{f"y{j+1}": "" if np.isnan(v) else int(v) for j, v in enumerate(y)}) for y in x]
    pd.DataFrame(items).to_csv(HERE / "MULTIDIM_ITEMS.csv", index=False); pd.DataFrame(rows).to_csv(HERE / "MULTIDIM_ROWS.csv", index=False)
