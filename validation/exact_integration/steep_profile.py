"""Profile 3PL marginal log likelihood over the steepest slope. Usage: python validation/exact_integration/steep_profile.py CASE
Gauss-Legendre panels are placed around every steep threshold; all other parameters are re-estimated at each slope."""
import sys

import numpy as np
from scipy.optimize import minimize

from core import irt_observed_binary as B
from core.irt_joint_newton import NotSolved, ascend
from validation.irt_recovery import natural

X, W = np.polynomial.legendre.leggauss(8)


class Panels(B.Engine):
    def __call__(self, v, info=False):
        a, b = v[:self.J], v[self.J:2 * self.J]; edges = [np.arange(-8.5, 8.6, .25)]
        edges += [b[j] + np.array([-32, -16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16, 32]) / a[j] for j in np.flatnonzero(a > 5)]
        c = np.unique(np.clip(np.concatenate(edges), -8.5, 8.5)); c = c[np.r_[True, np.diff(c) > 1e-9]]; h = np.diff(c) / 2
        self.q = ((c[1:] + c[:-1])[:, None] / 2 + h[:, None] * X).ravel()
        self.lw = np.log((h[:, None] * W).ravel()) - self.q ** 2 / 2 - .5 * np.log(2 * np.pi)
        return super().__call__(v, info)


def profile(name, slopes=(14., 17., 20., 25., 35., 45., 11., 8.)):
    x = natural.CASES[name][2](); J = x.shape[1]; share = np.nanmean(x, 0); rule = B.Engine(x, "3PL", "ML").trapezoid(1 / 32)
    start = np.r_[np.full(J, 1.2), -np.log(share / (1 - share)), np.full(J, .1)]
    v = minimize(lambda p: (-rule(p)[0], -rule(p)[2]), start, jac=True, method="L-BFGS-B", bounds=[(.05, 14)] * J + [(-9, 9)] * J + [(0, .9)] * J,
                 options=dict(maxiter=600, maxfun=700, ftol=1e-14, gtol=1e-6)).x
    e = Panels(x, "3PL", "ML"); item = int(np.argmax(v[:J])); free = np.arange(3 * J) != item; kind = np.repeat([0, 1, 2], J)[free]; low, high = B.NATURAL[kind].T
    for slope in slopes:
        v[item] = slope

        def value(w, info):
            u = v.copy(); u[free] = w; r = e(u, info)
            return (r[0], r[2][free], r[3][np.ix_(free, free)]) if info else (r[0], r[2][free])
        try:
            v[free], *_ = ascend(value, v[free], len(x), low, high, closed=kind == 2, tol=1e-8); r = e(v)
            yield dict(case=name, item=item + 1, slope=slope, logL=round(r[0], 6), derivative=float(f"{r[2][item]:.3g}"), next_slope=round(float(np.delete(v[:J], item).max()), 3))
        except (NotSolved, ValueError) as error:
            yield dict(case=name, item=item + 1, slope=slope, logL=f"not solved: {str(error)[:40]}")


if __name__ == "__main__":
    for row in profile(sys.argv[1]):
        print(",".join(map(str, row.values())), flush=True)
