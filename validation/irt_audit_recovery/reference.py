"""40-digit references by mpmath, independent of the application code. Usage: python reference.py (needs mpmath) -> REFERENCE.csv"""
import csv
import mpmath as mp
import numpy as np
import cases

mp.mp.dps = 40
M = mp.mpf


def logs(model, p, t):
    """Exact log category probabilities, binary as (0, 1)."""
    lower = lambda u: -mp.log1p(mp.exp(-u))                 # log logistic(u)
    if model == "Rasch": return [lower(M(p[0]) - t), lower(t - M(p[0]))]
    if model in ("2PL", "3PL", "4PL"):
        a, b, c, d = map(M, p); s = mp.exp(lower(a * (t - b))); r = mp.exp(lower(-a * (t - b)))
        return [mp.log((1 - d) * s + (1 - c) * r), mp.log(c * r + d * s)]
    if model == "GRM":
        a, *b = map(M, p); up = [M(1)] + [mp.exp(lower(a * (t - v))) for v in b] + [M(0)]; down = [M(0)] + [mp.exp(lower(-a * (t - v))) for v in b] + [M(1)]
        return [mp.log(up[k] * down[k + 1] - up[k + 1] * down[k]) for k in range(4)]                 # S_k - S_{k+1} = S_k(1-S_{k+1}) - S_{k+1}(1-S_k)
    if model == "NRM": z = [M(p[k]) * t + M(p[4 + k]) for k in range(4)]
    else: z = [M(0)]; [z.append(z[-1] + M(p[0]) * (t - M(v))) for v in p[1:4]]
    top = max(z); n = top + mp.log(mp.fsum(mp.exp(v - top) for v in z)); return [v - n for v in z]


def moments(f, extra=()):
    """Mean, SD and log mass of exp(f) times the N(0,1) density, by tanh-sinh on short panels around the mode."""
    g = np.linspace(-12, 12, 481); h = [float(f(M(float(t))) - M(float(t)) ** 2 / 2) for t in g]; centre = M(float(g[int(np.argmax(h))])); top = M(max(h))
    edge = sorted({M(-16), M(16), *[centre + M(k) / 4 for k in range(-20, 21)], *map(M, extra)}); edge = [e for e in edge if abs(e) <= 16]
    def part(k): return mp.fsum(mp.quad(lambda t: (t - centre) ** k * mp.exp(f(t) - t * t / 2 - top), [u, v], maxdegree=5) for u, v in zip(edge, edge[1:]))
    m0, m1, m2 = map(part, range(3)); return centre + m1 / m0, mp.sqrt(m2 / m0 - (m1 / m0) ** 2), mp.log(m0) + top - mp.log(2 * mp.pi) / 2


def main(only=None, out="REFERENCE.csv"):
    rows = []
    for name, (m, items, x) in cases.EAP.items():
        if only and name not in only: continue
        unique = {}
        for p, k in zip(items, x): unique[(tuple(p), k)] = unique.get((tuple(p), k), 0) + 1
        u, s, l = moments(lambda t: mp.fsum(n * logs(m, p, t)[k] for (p, k), n in unique.items()))
        rows += [(name, "theta", u), (name, "SD", s), (name, "log_mass", l)]
    if not only or "rest" in only:
        for name, (a1, a2, d, r) in cases.PLANE.items():
            # u = (a'F) / sd is N(0,1); F given u is linear in u with a normal remainder.
            a1, a2, d, r = map(M, (a1, a2, d, r)); v = a1 * a1 + 2 * r * a1 * a2 + a2 * a2; s = mp.sqrt(v); load = [(a1 + r * a2) / s, (r * a1 + a2) / s]
            mu, sd, l = moments(lambda t: -mp.log1p(mp.exp(-(s * t + d))), extra=[-d / s])
            C = [[(1 if i == j else r) + (sd * sd - 1) * load[i] * load[j] for j in range(2)] for i in range(2)]
            rows += [(name, "F1", load[0] * mu), (name, "F2", load[1] * mu), (name, "SD1", mp.sqrt(C[0][0])), (name, "SD2", mp.sqrt(C[1][1])), (name, "cov", C[0][1]), (name, "log_mass", l)]
        mp.mp.dps = 60
        for name, (m, p) in cases.INFORMATION.items():
            for t in cases.THETA:
                rows.append((name, f"info({t:g})", mp.fsum(mp.exp(logs(m, p, M(t))[k]) * mp.diff(lambda z: logs(m, p, z)[k], M(t)) ** 2 for k in range(4))))
        z, w = np.polynomial.hermite_e.hermegauss(61); w = w / w.sum()
        for J in (9, 17, 31):
            a, b, c, d, x = cases.four(J)
            def ll(h=0):                                    # h shifts the last difficulty, for the score
                B = [M(float(v)) for v in b]; B[-1] += h
                return mp.fsum(mp.log(mp.fsum(M(float(wq)) * mp.exp(mp.fsum(logs("4PL", (float(a[j]), B[j], float(c[j]), float(d[j])), M(float(q)))[int(row[j])] for j in range(J))) for q, wq in zip(z, w))) for row in x)
            rows += [(f"objective_{J}", "GH61_logLik", ll()), (f"objective_{J}", "GH61_score_b_last", mp.diff(ll, 0))]
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(("case", "quantity", "value")); w.writerows((a, b, mp.nstr(c, 20)) for a, b, c in rows)


if __name__ == "__main__":
    import sys
    main(sys.argv[2:] or None, sys.argv[1] if len(sys.argv) > 1 else "REFERENCE.csv")
