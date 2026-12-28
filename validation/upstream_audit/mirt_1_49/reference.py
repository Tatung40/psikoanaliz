"""High-precision references (mpmath, 40 digits): exact EAP moments, nominal ML, global maximum of log L + log(I)/2.
Usage: python reference.py OUT.csv. No mirt or application code is used."""
import csv, itertools, sys
from concurrent.futures import ProcessPoolExecutor
import mpmath as mp
mp.mp.dps = 40
f = mp.mpf
F = lambda z: 1/(1+mp.exp(-z))


def dich(a, b, g, y):
    a, b, g = f(a), f(b), f(g)
    return lambda t: mp.log(g+(1-g)*F(a*(t-b))) if y else mp.log((1-g)*F(-a*(t-b)))
def graded_top(a, b, y):
    a, b = f(a), [f(v) for v in b]
    return lambda t: mp.log(F(-a*(t-b[0]))) if y == 0 else mp.log(F(a*(t-b[-1])))
def gpcm(a, b, y):
    a, b = f(a), [f(v) for v in b]
    s = [a*sum(b[:k]) for k in range(4)]
    return lambda t: y*a*t-s[y]-mp.log(mp.fsum(mp.exp(k*a*t-s[k]) for k in range(4)))
def nominal(ak, d, y):
    ak, d = [f(v) for v in ak], [f(v) for v in d]
    return lambda t: ak[y]*t+d[y]-mp.log(mp.fsum(mp.exp(s*t+c) for s, c in zip(ak, d)))


def eap(name, items):
    g = lambda t: mp.fsum(n*h(t) for n, h in items)-t*t/2
    top = max(g(f(k)/10) for k in range(-120, 121))
    m = [mp.quad(lambda t: t**k*mp.exp(g(t)-top), mp.linspace(-14, 14, 57)) for k in range(3)]
    return [("EAP", name, "theta", m[1]/m[0]), ("EAP", name, "SD", mp.sqrt(m[2]/m[0]-(m[1]/m[0])**2))]


def ml(name, n, ak, d, y):
    h = nominal(ak, d, y)
    t = mp.findroot(lambda x: mp.diff(h, x), f(1)/3)
    return [("ML", name, "theta", mp.chop(t, f(10)**-25)), ("ML", name, "SE", 1/mp.sqrt(-n*mp.diff(h, t, 2)))]


A, B, C = [f(v) for v in ("1", "1", "1", "1.5", "2", "2")], [f(v) for v in ("-5", "-4", "0", "4", "5", "5.5")], f("0.2")
def objective(t, y):
    v, info = f(0), f(0)
    for a, b, x in zip(A, B, y):
        s = F(a*(t-b)); q = (1-C)*F(-a*(t-b)); p = C+(1-C)*s
        v += mp.log(p if x else q); info += (a*(1-C)*s*(1-s))**2/(p*q)
    return v+mp.log(info)/2
def wle(y):
    """All stationary maxima on [-20, 20]; returns the highest and, if present, the second one."""
    g = [f(k)/20 for k in range(-400, 401)]; v = [objective(t, y) for t in g]; found = []
    for i in range(1, 800):
        if v[i] >= v[i-1] and v[i] > v[i+1]:
            lo, hi = g[i-1], g[i+1]; r = (mp.sqrt(5)-1)/2
            for _ in range(75):
                x1, x2 = hi-r*(hi-lo), lo+r*(hi-lo)
                lo, hi = (x1, hi) if objective(x1, y) < objective(x2, y) else (lo, x2)
            found.append((objective((lo+hi)/2, y), (lo+hi)/2))
    found.sort(reverse=True); n = "3PL_"+"".join(map(str, y))
    r = [("WLE", n, "theta", found[0][1]), ("WLE", n, "objective", found[0][0]), ("WLE", n, "maxima", len(found))]
    return r+([("WLE", n, "second_theta", found[1][1]), ("WLE", n, "second_objective", found[1][0])] if len(found) > 1 else [])


def job(a):
    return globals()[a[0]](*a[1:])
def eap_case(n):
    low, b = [f("-3.2"), f("-3"), f("-2.8")], [f("5.5"), f("5.7"), f("5.9")]
    return eap(n, {"2PL_9": lambda: [(8, dich(1, -3, 0, 0)), (1, dich("4.9", "5.9", 0, 1))],
                   "3PL_31": lambda: [(30, dich(1, -3, "0.2", 0)), (1, dich("4.9", "5.9", 0, 1))],
                   "GRM_10": lambda: [(9, graded_top(1, low, 0)), (1, graded_top("4.9", b, 3))],
                   "GPCM_10": lambda: [(9, gpcm(1, low, 0)), (1, gpcm("4.9", b, 3))]}[n]())


if __name__ == "__main__":
    jobs = [("eap_case", n) for n in ("2PL_9", "3PL_31", "GRM_10", "GPCM_10")]
    jobs += [("ml", "NRM_100_slope.01", 100, (0, "0.01", "0.02"), (0, 1, 0), 1), ("ml", "NRM_6_slope.1", 6, (0, "0.1", "0.2"), (0, 4, 0), 1),
             ("ml", "NRM_6_slope.001", 6, (0, "0.001", "0.002"), (0, 1, 0), 1)]
    jobs += [("wle", y[::-1]) for y in itertools.product((0, 1), repeat=6) if 0 < sum(y) < 6 or True]
    with ProcessPoolExecutor(3) as pool, open(sys.argv[1], "w", newline="") as out:
        w = csv.writer(out, lineterminator="\n"); w.writerow(["check", "case", "quantity", "value"])
        for rows in pool.map(job, jobs):
            for r in rows:
                w.writerow([*r[:3], mp.nstr(r[3], 22) if not isinstance(r[3], int) else r[3]])
