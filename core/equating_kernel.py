# SPDX-License-Identifier: GPL-3.0-only
# This file is a non-literal adaptation of the R package "kequate", version 1.6.4, file R/kernel.R
# (functions cdf, PEN, bandwidth.select, eqinv, kequateEG, kequateSG, kequateCB, kequateNEAT_PSE,
# kequateNEAT_CE), by Björn Andersson <bjoern.h.andersson@gmail.com> (aut, cre; ORCID 0000-0002-9007-2440),
# Kenny Bränberg (aut) and Marie Wiberg (aut; ORCID 0000-0001-5549-8262); CRAN Date/Publication 2022-04-13,
# distributed under "GPL-2 | GPL-3" (DESCRIPTION). Source: https://cran.r-project.org/package=kequate
# (mirror: github.com/cran/kequate tag 1.6.4, commit 4be8d73452922daef21ff1109e63f407ffa3b16b).
# The package contains no separate copyright statement; copyright is held by its authors.
# Method: von Davier, A. A., Holland, P. W. & Thayer, D. T. (2004), The Kernel Method of Test Equating,
# Springer, doi:10.1007/b97446.
# Modifications: re-expressed in vectorized Python by the EserPsychometrics contributors (2026); PEN2,
# SEE/SEED and NEC paths omitted; see git history.
#
# Licensed under the GNU General Public License version 3 only, electing the GPL-3 option of kequate's
# "GPL-2 | GPL-3" grant (both options are version-only). [Owner decision D4.]
# This file is distributed WITHOUT ANY WARRANTY; see the GNU General Public License for details.
# You should have received a copy of the GNU General Public License along with this program.
# If not, see <https://www.gnu.org/licenses/>.
"""Kernel equating (von Davier, Holland & Thayer, 2004), ported from R kequate 1.6.4 (``smoothed = FALSE`` paths).

Score probabilities are supplied directly; presmoothed probabilities can be passed in the same way.
- Continuization with gaussian, logistic (slog = 1) or uniform (bunif = 0.5) kernels; variance uses
  N/(N-1).
- Bandwidths minimize PEN1 (KPEN = 0) with Brent's method over [0, 4] (EG, via bandwidth.select) or [0, 10]
  (SG, CB, NEAT), or over [0, 1/(2 bunif (1 - 0.61803))] for the uniform kernel.
- The uniform kernel needs a unique inverse: scores outside the observed range, or at the level of a gap between observed
  scores, are refused. kequate returns a point that depends on its search interval there.
- Designs: EG, SG, CB (wcb = 1/2), NEAT post-stratification (PSE, w = 1/2) and NEAT chained (CE).
SEE, standard errors and the NEC (covariate) design are not produced.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq, fminbound
from scipy.special import expit, log_expit, log_ndtr, logsumexp
from scipy.stats import norm

KERNELS = ("gaussian", "logistic", "uniform")
DESIGNS = ("EG", "SG", "CB", "NEAT_PSE", "NEAT_CE")
SLOG, BUNIF = 1., .5
TOL_OPT = np.sqrt(np.finfo(float).eps)


def _shrink(var, h, kernel):
    if kernel == "gaussian":
        return np.sqrt(var / (var + h ** 2))
    if kernel == "logistic":
        return np.sqrt(var / (var + (np.pi ** 2 * SLOG ** 2 / 3) * h ** 2))
    return np.sqrt(var / (var + (BUNIF ** 2 / 3) * h ** 2))


def _K(z, kernel):
    if kernel == "gaussian":
        return norm.cdf(z)
    if kernel == "logistic":
        return expit(z / SLOG)
    return np.clip((z + BUNIF) / (2 * BUNIF), 0, 1)


def _k(z, kernel):
    if kernel == "gaussian":
        return norm.pdf(z)
    if kernel == "logistic":
        q = expit(z / SLOG)
        return q * (1 - q) / SLOG
    return ((z >= -BUNIF) & (z <= BUNIF)) / (2 * BUNIF)


def moments(r, x, n):
    m = float(x @ r)
    return m, float(n / (n - 1) * (x ** 2 @ r - m ** 2))


def cdf_at(points, r, x, h, mean, var, kernel):
    a = _shrink(var, h, kernel)
    z = (np.asarray(points, float)[:, None] - a * x[None, :] - (1 - a) * mean) / (a * h)
    return _K(z, kernel) @ r


def pen(h, r, x, mean, var, kernel):
    a = _shrink(var, h, kernel)
    z = (x[:, None] - a * x[None, :] - (1 - a) * mean) / (a * h)
    return float(np.sum((r - (_k(z, kernel) / (a * h)) @ r) ** 2))


def bandwidth(r, x, n, kernel, ulimit):
    mean, var = moments(r, x, n)
    upper = 1 / (2 * BUNIF * (1 - .61803)) if kernel == "uniform" else ulimit
    return float(fminbound(pen, 0, upper, args=(r, x, mean, var, kernel), xtol=TOL_OPT))


def invert(u, r, x, h, mean, var, kernel):
    lo, hi = x.min() - 1000, x.max() + 1000
    return np.array([brentq(lambda t: cdf_at([t], r, x, h, mean, var, kernel)[0] - ui, lo, hi, xtol=1e-14, rtol=4 * np.finfo(float).eps)
                     for ui in u])


def _log_tail(points, r, x, h, mean, var, kernel, sign):
    """log F (sign = 1) or log(1 - F) (sign = -1) of a continuized distribution, free of underflow and cancellation."""
    a, keep = _shrink(var, h, kernel), r > 0
    z = sign * (np.asarray(points, float)[:, None] - a * x[None, keep] - (1 - a) * mean) / (a * h)
    return logsumexp(log_ndtr(z) if kernel == "gaussian" else log_expit(z / SLOG), b=r[keep], axis=1)


def _plateaus(s, y, h, mean, var):
    """Levels at which the uniform-kernel distribution G stays constant between two observed scores.

    G rises only on intervals of width a h around a y + (1 - a) mean with s > 0. At the level of a gap every point of the
    gap solves G(t) = u. No inverse depending on u alone can repair this: it sends the whole gap to one point, so identical
    forms would not map to themselves. Such scores are refused. Rounding of at most 501 sums stays below 1.2e-13, and
    observed levels k/N and l/M differ by at least 1/(N M), so levels are compared at 1e-12.
    """
    a = _shrink(var, h, "uniform"); c = a * y[s > 0] + (1 - a) * mean
    return cdf_at((c[1:] + c[:-1])[np.diff(c) - 2 * BUNIF * a * h > 1e-9] / 2, s, y, h, mean, var, "uniform")


def _cdf_parts(point, distribution, kernel, sign=1):
    """F = sum(weights for z >= 0) + signed small tails; never round Phi(z) to 1."""
    r, x, h, mean, var = distribution
    keep = r > 0
    w = r[keep]
    a = _shrink(var, h, kernel)
    z = sign * (point - a * x[keep] - (1 - a) * mean) / (a * h)
    left = z >= 0
    log_tail = log_ndtr(-abs(z)) if kernel == "gaussian" else log_expit(-abs(z) / SLOG)
    return w[left], np.log(w) + log_tail, left


def _interior_inverse(point, candidate, source, target, kernel, sign=1):
    """Sign of G(y)-F(x) without cancellation of a common interior plateau mass.

    Compute the difference of the two step masses with fsum, then combine the
    remaining signed tails in log space. A monotone continuous CDF has a unique
    root even between widely separated observed scores.
    """
    base_x, tails_x, left_x = _cdf_parts(point, source, kernel, sign)

    def residual(y):
        base_y, tails_y, left_y = _cdf_parts(y, target, kernel, sign)
        delta = math.fsum([*base_y, *(-base_x)])
        positive = [tails_y[~left_y], tails_x[left_x]]
        negative = [tails_y[left_y], tails_x[~left_x]]
        if delta > 0:
            positive.append([math.log(delta)])
        elif delta < 0:
            negative.append([math.log(-delta)])
        lp = logsumexp(np.concatenate(positive))
        ln = logsumexp(np.concatenate(negative))
        if np.isneginf(lp) and np.isneginf(ln):
            raise ValueError("Çekirdek eşitlemede iç dağılım farkı sayısal olarak doğrulanamadı")
        return float(sign * np.tanh((lp - ln) / 2))

    # Keep the existing ordinary result if independently bracketed to this
    # numerical resolution; otherwise recover the original, unrounded equation.
    def certified(y):
        eps = max(1e-10, 64 * np.finfo(float).eps * abs(y))
        return residual(y - eps) < 0 < residual(y + eps)

    if np.isfinite(candidate) and certified(candidate):
        return candidate
    lo, hi = target[1].min() - 1000, target[1].max() + 1000
    if not residual(lo) < 0 < residual(hi):
        raise ValueError("Çekirdek eşitlemede iç dağılım kökü güvenilir biçimde sınırlandırılamadı")
    y = brentq(residual, lo, hi, xtol=1e-14, rtol=4 * np.finfo(float).eps, maxiter=500)
    if not certified(y):
        raise ValueError("Çekirdek eşitlemede iç dağılım kökü sayısal olarak doğrulanamadı")
    return y


def _equivalent(points, source, target, kernel):
    """G^-1(F(points)). The probability scale loses the tails: F underflows to 0 or rounds to 1 and the inverse would then
    return the edge of its search interval. There the same equation is solved on the log scale of the smaller tail."""
    points = np.asarray(points, float); u = cdf_at(points, *source, kernel)
    lower, upper = u < 1e-300, u > 1 - 1e-12
    if kernel == "uniform":  # bounded support: probability 0 or 1 is exact, and no single equivalent score exists
        r, x, h, mean, var = source; a = _shrink(var, h, kernel)
        empty = _K((a * x[None, :] + (1 - a) * mean - points[:, None]) / (a * h), kernel) @ r == 0
        if np.any(u == 0) or np.any(empty):
            raise ValueError("Tekdüze çekirdekte gözlenen aralığın dışındaki puanların tek bir eşdeğeri yoktur; "
                             "Gauss veya lojistik çekirdek seçin")
        if np.any(abs(u[:, None] - _plateaus(*target)) <= 1e-12):
            raise ValueError("Tekdüze çekirdekte bazı puanların tek bir eşdeğeri yoktur: birikimli dağılım, gözlenmeyen "
                             "puanlar boyunca sabit kalıyor")
        lower = upper = np.zeros(len(u), bool)
    out = np.empty(len(u)); middle = ~(lower | upper)
    if kernel == "uniform":
        out[middle] = invert(u[middle], *target, kernel)
    else:
        # Use the old fast inversion as a candidate, but check the original
        # equation, not its rounded probability, before accepting it.
        for j in np.flatnonzero(middle):
            try:
                candidate = invert(u[j:j+1], *target, kernel)[0]
            except ValueError:
                candidate = np.nan
            out[j] = _interior_inverse(points[j], candidate, source, target, kernel, -1 if u[j] > .5 else 1)
    for part, sign in ((lower, 1), (upper, -1)):
        if part.any():
            goal = _log_tail(points[part], *source, kernel, sign)
            lo, hi = target[1].min() - 1000, target[1].max() + 1000
            for j, g in zip(np.flatnonzero(part), goal):
                try:
                    candidate = brentq(lambda t: _log_tail([t], *target, kernel, sign)[0] - g,
                                       lo, hi, xtol=1e-14, rtol=4 * np.finfo(float).eps)
                except ValueError:
                    candidate = np.nan
                out[j] = _interior_inverse(points[j], candidate, source, target, kernel, sign)
    return out


def _prob(m, name):
    m = np.asarray(m, float)
    if np.any(m < 0) or not np.isclose(m.sum(), 1, atol=1e-9):
        raise ValueError(f"{name}: olasılıklar negatif olmamalı ve toplamı 1 olmalı")
    return m


def kernel_equate(design, *, kernel="gaussian", x=None, y=None, a=None, r=None, s=None, P=None, Q=None,
                  P12=None, P21=None, N=None, M=None, w=.5, wcb=.5):
    """Equated X scores on the Y scale (eqYx) with bandwidths; kequate conventions throughout."""
    if design not in DESIGNS or kernel not in KERNELS:
        raise ValueError("Desteklenmeyen çekirdek eşitleme deseni veya çekirdek")
    if not (N and N > 1) or (design in ("EG", "CB", "NEAT_PSE", "NEAT_CE") and not (M and M > 1)):
        raise ValueError("Örneklem büyüklükleri (N, M) > 1 olmalı")
    if design == "EG":
        r, s = _prob(r, "r"), _prob(s, "s"); x = np.arange(len(r), dtype=float); y = np.arange(len(s), dtype=float)
        hx, hy = bandwidth(r, x, N, kernel, 4.), bandwidth(s, y, M, kernel, 4.)
        (mx, vx), (my, vy) = moments(r, x, N), moments(s, y, M)
        h = dict(hx=hx, hy=hy)
    elif design in ("SG", "CB"):
        if design == "SG":
            P = _prob(P, "P"); r, s = P.sum(1), P.sum(0)
        else:
            P12, P21 = _prob(P12, "P12"), _prob(P21, "P21")
            r = wcb * P12.sum(1) + (1 - wcb) * P21.sum(1); s = wcb * P12.sum(0) + (1 - wcb) * P21.sum(0)
        x = np.arange(len(r), dtype=float); y = np.arange(len(s), dtype=float)
        hx, hy = bandwidth(r, x, N, kernel, 10.), bandwidth(s, y, N, kernel, 10.)  # kequate uses N for both
        (mx, vx), (my, vy) = moments(r, x, N), moments(s, y, N)
        h = dict(hx=hx, hy=hy)
    else:
        P, Q = _prob(P, "P"), _prob(Q, "Q")
        if P.shape[1] != Q.shape[1]:
            raise ValueError("NEAT: iki grubun ortak test ölçeği aynı olmalı")
        tP, tQ = P.sum(0), Q.sum(0)
        if np.any(tP <= 0) or np.any(tQ <= 0):
            raise ValueError("NEAT çekirdek eşitleme: her ortak test puanı iki grupta da gözlenmeli")
        x = np.arange(P.shape[0], dtype=float); y = np.arange(Q.shape[0], dtype=float); av = np.arange(P.shape[1], dtype=float)
        if design == "NEAT_PSE":
            r = (P * (w + (1 - w) * tQ / tP)).sum(1); s = (Q * (1 - w + w * tP / tQ)).sum(1)
            hx, hy = bandwidth(r, x, N, kernel, 10.), bandwidth(s, y, M, kernel, 10.)
            (mx, vx), (my, vy) = moments(r, x, N), moments(s, y, M)
            h = dict(hx=hx, hy=hy)
        else:
            rP, sQ = P.sum(1), Q.sum(1)
            hxP, hyQ = bandwidth(rP, x, N, kernel, 10.), bandwidth(sQ, y, M, kernel, 10.)
            haP, haQ = bandwidth(tP, av, N, kernel, 10.), bandwidth(tQ, av, M, kernel, 10.)
            (mx, vx), (my, vy) = moments(rP, x, N), moments(sQ, y, M)
            (maP, vaP), (maQ, vaQ) = moments(tP, av, N), moments(tQ, av, M)
            eAx = _equivalent(x, (rP, x, hxP, mx, vx), (tP, av, haP, maP, vaP), kernel)
            eqYx = _equivalent(eAx, (tQ, av, haQ, maQ, vaQ), (sQ, y, hyQ, my, vy), kernel)
            return dict(design=design, kernel=kernel, eqYx=eqYx, h=dict(hxP=hxP, hyQ=hyQ, haP=haP, haQ=haQ), eAx=eAx)
    eqYx = _equivalent(x, (r, x, h["hx"], mx, vx), (s, y, h["hy"], my, vy), kernel)
    return dict(design=design, kernel=kernel, eqYx=eqYx, h=h, r=r, s=s)

