"""Fail CI if the independently executed R arithmetic differs. Never fits."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(folder):
    folder = Path(folder)
    p = pd.read_csv(folder/'python.csv')
    r = pd.read_csv(folder/'r.csv')
    k = pd.read_csv(folder/'critical_r.csv')
    assert len(p) == len(r) == 48 and len(k) == 18
    assert p[['Model','Contrast','Family','Item','df']].equals(r[['Model','Contrast','Family','Item','df']])
    for a,b in [('p','p_R'),('Holm','Holm_R')]:
        assert np.isfinite(r[b]).all()
        assert np.max(np.abs(p[a].to_numpy()-r[b].to_numpy())) <= 1e-12
    assert np.isfinite(k.LR_R).all() and np.max(np.abs(k.LR-k.LR_R)) <= 1e-12
    print('48 p/Holm rows and 18 critical roots agree within 1e-12; no fit or draw')


if __name__ == '__main__': main(sys.argv[1])
