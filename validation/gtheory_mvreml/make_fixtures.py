"""Deterministic synthetic fixtures for the multivariate REML protocol (seeded; written once)."""
import numpy as np, pandas as pd, sys
def fixture(seed, P, I, Sp, Si, Se, mu, drop_event=0., drop_score=0.):
    r = np.random.default_rng(seed); K = len(mu)
    p = r.multivariate_normal(np.zeros(K), Sp, P); i = r.multivariate_normal(np.zeros(K), Si, I)
    rows = []
    for a in range(P):
        for b in range(I):
            if r.random() < drop_event: continue
            e = r.multivariate_normal(np.zeros(K), Se)
            for k in range(K):
                if drop_score and r.random() < drop_score: continue
                rows.append((f"p{a:03d}", f"i{b:02d}", f"d{k}", mu[k] + p[a, k] + i[b, k] + e[k]))
    return pd.DataFrame(rows, columns=["person", "item", "dim", "y"])
out = sys.argv[1]
fixture(20261215, 120, 10, [[1., .6], [.6, .8]], [[.3, .1], [.1, .2]], [[1., .3], [.3, 1.2]], [0., .5]).round(6).to_csv(f"{out}/F1.csv", index=False)
fixture(20261216, 150, 12, [[1., .5, .3], [.5, .9, .4], [.3, .4, .7]], [[.25, .05, 0], [.05, .2, .05], [0, .05, .3]],
        [[1., .2, .1], [.2, 1.1, .3], [.1, .3, .9]], [0., .3, -.2], .15, .05).round(6).to_csv(f"{out}/F2.csv", index=False)
