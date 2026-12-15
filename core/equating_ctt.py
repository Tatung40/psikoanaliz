# SPDX-License-Identifier: GPL-3.0-only
# Portions of this file (equip_freq, circle_arc) are adapted from the R package "equate", version 2.0.9,
# files R/equipercentile.R (function equip) and R/circlearc.R (function circlearc),
# by Anthony Albano <tony.d.albano@gmail.com> (author and maintainer; CRAN Date/Publication 2026-02-24),
# distributed under the GNU General Public License version 3 (DESCRIPTION: "License: GPL-3").
# Source: https://cran.r-project.org/package=equate  (mirror: github.com/cran/equate tag 2.0.9,
# commit 6f5dc04273ebc17de40f2153da377d672928f8fd). The package contains no separate copyright statement;
# copyright is held by its author(s).
# Modifications: translated from R to Python by the EserPsychometrics contributors (2026); see git history.
#
# This file is free software: you can redistribute it and/or modify it under the terms of the GNU General
# Public License as published by the Free Software Foundation, version 3 of the License.
# (equate grants GPL version 3 only, so this file, as a whole, is GPL-3.0-only; owner decision D4.)
# This file is distributed WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this program.
# If not, see <https://www.gnu.org/licenses/>.
"""Classical (observed-score) test equating: EG, SG and NEAT designs.

Standard methods as documented by Kolen & Brennan (2014, ch. 2-5) and implemented in the R package
``equate`` (Albano), which serves as the independent numerical reference (validation/equating):
mean, linear and equipercentile equating; NEAT Tucker, Levine observed/true score, Braun-Holland,
frequency estimation, chained and nominal-weights methods; polynomial loglinear presmoothing.
Scores are integers on declared scales (0..K). No clipping, imputation or extrapolation is applied:
invalid or unsupported inputs raise ``ValueError``. Standard errors are not produced (WITHHELD).
"""
from __future__ import annotations

import numpy as np

STATUS = "NUMERICAL REFERENCE: R equate (see validation/equating); inferential outputs WITHHELD"
TYPES = ("mean", "linear", "equipercentile", "circle-arc")
NEAT_METHODS = ("nominal weights", "tucker", "levine", "braun/holland", "frequency estimation", "chained")
NEAT_SUPPORT = {"circle-arc": ("nominal weights", "tucker", "levine", "braun/holland", "chained"),
                "mean": ("nominal weights", "tucker", "levine", "chained"),
                "linear": ("nominal weights", "tucker", "levine", "braun/holland", "chained"),
                "equipercentile": ("frequency estimation", "chained")}


# ---------------------------------------------------------------- frequency tables
def freq(scores, K):
    """Counts for integer scores 0..K; refuses missing, non-integer or out-of-range values."""
    s = np.asarray(scores, float)
    if s.ndim != 1 or s.size < 2 or not np.isfinite(s).all():
        raise ValueError("Puanlar eksiksiz ve sonlu olmalı")
    if np.any(s != np.round(s)) or s.min() < 0 or s.max() > K:
        raise ValueError(f"Puanlar 0..{K} aralığında tam sayı olmalı (kırpma yapılmaz)")
    return np.bincount(s.astype(int), minlength=K + 1).astype(float)


def bifreq(x, v, Kx, Kv):
    x, v = np.asarray(x, float), np.asarray(v, float)
    if x.shape != v.shape:
        raise ValueError("Toplam ve ortak test puanları aynı kişiler için olmalı")
    fx, fv = freq(x, Kx), freq(v, Kv)  # validates both
    t = np.zeros((Kx + 1, Kv + 1))
    np.add.at(t, (x.astype(int), v.astype(int)), 1.)
    return t


def moments(f):
    p = f / f.sum(); s = np.arange(len(f))
    m = p @ s
    return m, np.sqrt(p @ (s - m) ** 2)


def sample_moments(f):
    """Mean and N-1 standard deviation of a frequency table (R equate ``sd.freqtab`` convention)."""
    n = f.sum(); s = np.arange(len(f)); m = (f @ s) / n
    return m, np.sqrt((f @ s ** 2 - (f @ s) ** 2 / n) / (n - 1))


def _check_var(sd, name):
    if not sd > 0:
        raise ValueError(f"{name} varyansı sıfır; doğrusal/eşit yüzdelikli eşitleme tanımsız")


# ---------------------------------------------------------------- equipercentile (K&B ch. 2)
def percentile_rank(f, x):
    """Continuized percentile rank (K&B eq. 2.14) for real x in [-.5, K+.5]."""
    p = f / f.sum(); F = np.cumsum(p); K = len(f) - 1
    if x < -.5:
        return 0.
    if x >= K + .5:
        return 100.
    xs = int(np.floor(x + .5))
    below = F[xs - 1] if xs > 0 else 0.
    return 100 * (below + (x - xs + .5) * p[xs])


def percentile_point(g, P):
    """Inverse of the continuized Y distribution (K&B eq. 2.18, upper form)."""
    q = g / g.sum(); G = np.cumsum(q); K = len(g) - 1; p = P / 100
    if p <= 0:
        return -.5
    if p >= 1:
        return K + .5
    ys = int(np.argmax(G > p))  # smallest y* with G(y*) > p
    below = G[ys - 1] if ys > 0 else 0.
    return (p - below) / (G[ys] - below) + ys - .5


def equip_freq(f, g):
    """Equipercentile inversion for frequency-table inputs, ported from R equate 2.0.9 ``equip``.

    Exact equate conventions: percentile ranks and the cumulative Y distribution rounded to 10
    decimals; ranks of exactly 0/1 map to the scale ends -1/2 / K+1/2; when Y has zero-frequency
    cells, the upper and lower inverses are averaged (K&B 2014, sec. 2.5.2).
    """
    f, g = np.asarray(f, float), np.asarray(g, float)
    p = f / f.sum()
    prank = np.round(np.cumsum(p) - .5 * p, 10)
    fy = np.round(np.cumsum(g / g.sum()), 10)
    sn = len(g); yscale = np.arange(sn, dtype=float)
    yx = np.zeros(len(prank))
    none, one = prank == 0, prank == 1
    bot, top = int(none.sum()), int((~one).sum())  # 0-based [bot, top) interior
    yx[none], yx[one] = -.5, sn - 1 + .5
    for i in range(bot, top):
        yu = int(np.sum(fy <= prank[i]))            # 0-based index of the upper Y score
        below = fy[yu - 1] if yu > 0 else 0.
        yx[i] = yscale[yu] - .5 + (prank[i] - below) / (fy[yu] - below)
    if np.any(g == 0):
        start = bot + int(np.sum(prank[~none] <= fy.min()))
        for i in range(start, top):
            yl = int(np.sum(fy < prank[i])) - 1     # 0-based lower index
            low = yscale[yl] + .5 + (prank[i] - fy[yl]) / (fy[yl + 1] - fy[yl])
            yx[i] = (yx[i] + low) / 2
    return yx


def equipercentile(f, g, points=None):
    if points is None:
        return equip_freq(f, g)
    pts = np.asarray(points, float)
    return np.array([percentile_point(g, percentile_rank(f, x)) for x in pts])


def _linear(x, mx, sx, my, sy):
    return sy / sx * (x - mx) + my


# ---------------------------------------------------------------- loglinear presmoothing
def loglinear(f, degree):
    """Polynomial loglinear presmoothing (Holland & Thayer); preserves the first ``degree`` moments."""
    if not (isinstance(degree, (int, np.integer)) and 1 <= degree <= 10):
        raise ValueError("Loglinear derece 1-10 arasında tam sayı olmalı")
    s = np.arange(len(f), dtype=float); z = (s - s.mean()) / s.std()
    X = np.column_stack([z ** k for k in range(degree + 1)])
    Q, _ = np.linalg.qr(X)
    beta = np.linalg.lstsq(Q, np.full(len(f), np.log(max(f.mean(), 1e-12))), rcond=None)[0]
    for _ in range(200):
        mu = np.exp(Q @ beta)
        step = np.linalg.solve(Q.T @ (mu[:, None] * Q), Q.T @ (f - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-13:
            break
    else:
        raise RuntimeError("Loglinear ön düzgünleştirme yakınsamadı")
    return np.exp(Q @ beta)


# ---------------------------------------------------------------- random/single groups
def equate_groups(fx, fy, type="equipercentile", smooth_degree=None):
    """EG (and SG via marginal distributions). Returns y-equivalents for every X score."""
    if type not in TYPES:
        raise ValueError("Geçersiz eşitleme türü")
    fx, fy = np.asarray(fx, float), np.asarray(fy, float)
    if smooth_degree is not None:
        if type != "equipercentile":
            raise ValueError("Ön düzgünleştirme yalnızca eşit yüzdelikli eşitlemede kullanılır")
        fx, fy = loglinear(fx, smooth_degree), loglinear(fy, smooth_degree)
    x = np.arange(len(fx), dtype=float)
    (mx, sx), (my, sy) = sample_moments(fx), sample_moments(fy)
    if type == "mean":
        # R equate general-linear mean equating: slope = ratio of score-scale ranges (1 for equal ranges).
        yx = (len(fy) - 1) / (len(fx) - 1) * (x - mx) + my
    elif type == "linear":
        _check_var(sx, "X"); _check_var(sy, "Y"); yx = _linear(x, mx, sx, my, sy)
    elif type == "circle-arc":
        yx = circle_arc(x, (0., mx, len(fx) - 1.), (0., my, len(fy) - 1.))
    else:
        if np.count_nonzero(fx) < 2 or np.count_nonzero(fy) < 2:
            raise ValueError("Eşit yüzdelikli eşitleme için en az iki dolu puan gerekli")
        yx = equipercentile(fx, fy)
    return dict(scale=x.astype(int), yx=yx, type=type, smoothing=smooth_degree, fx=fx, fy=fy)


def single_group(xy, type="equipercentile", smooth_degree=None):
    """SG design: one group takes both forms; equating uses the X and Y marginals of the bivariate table."""
    xy = np.asarray(xy, float)
    if xy.ndim != 2:
        raise ValueError("Tek grup deseni iki değişkenli frekans tablosu gerektirir")
    return equate_groups(xy.sum(1), xy.sum(0), type, smooth_degree) | {"design": "SG"}


# ---------------------------------------------------------------- NEAT (K&B ch. 4-5)
def _bistats(t):
    p = t / t.sum(); x = np.arange(t.shape[0]); v = np.arange(t.shape[1])
    px, pv = p.sum(1), p.sum(0)
    mx, mv = px @ x, pv @ v
    vx, vv = px @ (x - mx) ** 2, pv @ (v - mv) ** 2
    cxv = (x - mx) @ p @ (v - mv)
    return mx, mv, vx, vv, cxv


def neat(tx, ty, type="linear", method="tucker", w1=None, internal=True, lts=False):
    """tx: P-group (X total by anchor V) table; ty: Q-group (Y total by V). Returns y-equivalents.

    w1 is the synthetic weight of population P (X); default N_P/(N_P+N_Q). ``internal`` declares
    whether V is part of the total score (affects Levine only).
    """
    if type not in TYPES or method not in NEAT_SUPPORT[type]:
        raise ValueError(f"{type}/{method} kombinasyonu desteklenmiyor")
    tx, ty = np.asarray(tx, float), np.asarray(ty, float)
    if tx.ndim != 2 or ty.ndim != 2 or tx.shape[1] != ty.shape[1]:
        raise ValueError("NEAT: iki grup aynı ortak test ölçeğini kullanmalı")
    w1 = tx.sum() / (tx.sum() + ty.sum()) if w1 is None else float(w1)
    if not 0 <= w1 <= 1:
        raise ValueError("Sentetik ağırlık [0, 1] aralığında olmalı")
    w2 = 1 - w1
    x = np.arange(tx.shape[0], dtype=float)
    m1x, m1v, v1x, v1v, c1 = _bistats(tx)
    m2y, m2v, v2y, v2v, c2 = _bistats(ty)
    for val, nm in ((v1v, "P ortak test"), (v2v, "Q ortak test"), (v1x, "X"), (v2y, "Y")):
        _check_var(np.sqrt(val), nm)
    dm, dv = m1v - m2v, v1v - v2v
    if type == "circle-arc":
        Kx, Ky = tx.shape[0] - 1., ty.shape[0] - 1.
        if method == "chained":
            mid = (m1x, m2y + 1 * (m1v - m2v))
        elif method == "braun/holland":
            mid = tuple(moments(d)[0] for d in neat(tx, ty, "linear", "braun/holland", w1=w1)["fs_gs"])
        else:
            syn = neat(tx, ty, "linear", method, w1=w1, internal=internal)["synthetic"]
            mid = (syn["mean_x"], syn["mean_y"])
        yx = circle_arc(x, (0., mid[0], Kx), (0., mid[1], Ky))
        return dict(scale=x.astype(int), yx=yx, type=type, method=method, w1=w1)
    if method in ("tucker", "levine", "nominal weights"):
        # Sample (N-1) variances/covariances for these synthetic-population methods (R equate convention).
        k1, k2 = tx.sum() / (tx.sum() - 1), ty.sum() / (ty.sum() - 1)
        v1x, v1v, c1, v2y, v2v, c2 = v1x * k1, v1v * k1, c1 * k1, v2y * k2, v2v * k2, c2 * k2
        dv = v1v - v2v
        if method == "tucker":
            g1, g2 = c1 / v1v, c2 / v2v
        elif method == "nominal weights":
            Kv = tx.shape[1] - 1
            g1, g2 = (tx.shape[0] - 1) / Kv, (ty.shape[0] - 1) / Kv
        elif internal:
            g1, g2 = v1x / c1, v2y / c2
        else:
            g1, g2 = (v1x + c1) / (v1v + c1), (v2y + c2) / (v2v + c2)
        if method == "levine" and lts:
            if type != "linear":
                raise ValueError("Levine gerçek puan yalnızca doğrusal eşitlemede")
            yx = g2 / g1 * (x - m1x) + m2y + g2 * dm
            return dict(scale=x.astype(int), yx=yx, type=type, method="levine true score", w1=w1, gamma=(g1, g2))
        msx, msy = m1x - w2 * g1 * dm, m2y + w1 * g2 * dm
        vsx = v1x - w2 * g1 ** 2 * dv + w1 * w2 * g1 ** 2 * dm ** 2
        vsy = v2y + w1 * g2 ** 2 * dv + w1 * w2 * g2 ** 2 * dm ** 2
        yx = x - msx + msy if type == "mean" else _linear(x, msx, np.sqrt(vsx), msy, np.sqrt(vsy))
        return dict(scale=x.astype(int), yx=yx, type=type, method=method, w1=w1, gamma=(g1, g2),
                    synthetic=dict(mean_x=msx, sd_x=np.sqrt(vsx), mean_y=msy, sd_y=np.sqrt(vsy)))
    if method == "chained":
        s1x, s1v, s2y, s2v = map(np.sqrt, (v1x, v1v, v2y, v2v))
        if type == "mean":
            yx = x - m1x + m1v - m2v + m2y
        elif type == "linear":
            yx = _linear(_linear(x, m1x, s1x, m1v, s1v), m2v, s2v, m2y, s2y)
        else:
            v_eq = equipercentile(tx.sum(1), tx.sum(0))
            yx = equipercentile(ty.sum(0), ty.sum(1), points=v_eq)
        return dict(scale=x.astype(int), yx=yx, type=type, method=method, w1=w1)
    # frequency estimation (post-stratification) and Braun-Holland
    h1, h2 = tx.sum(0), ty.sum(0)
    if np.any((h1 == 0) & (h2 > 0)) or np.any((h2 == 0) & (h1 > 0)):
        raise ValueError("Frekans kestirimi: bir grupta gözlenmeyen ortak test puanı var (koşullu dağılım tanımsız)")
    with np.errstate(invalid="ignore", divide="ignore"):
        cx = np.where(h1 > 0, tx / np.where(h1 > 0, h1, 1), 0.)  # f1(x|v)
        cy = np.where(h2 > 0, ty / np.where(h2 > 0, h2, 1), 0.)  # g2(y|v)
    p1, p2 = h1 / h1.sum(), h2 / h2.sum()
    fs = w1 * tx.sum(1) / tx.sum() + w2 * cx @ p2
    gs = w1 * cy @ p1 + w2 * ty.sum(1) / ty.sum()
    if method == "braun/holland":
        (mx, sx), (my, sy) = moments(fs), moments(gs)
        yx = _linear(x, mx, sx, my, sy)
    else:
        yx = equipercentile(fs, gs)
    return dict(scale=x.astype(int), yx=yx, type=type, method=method, w1=w1, fs=fs, gs=gs, fs_gs=(fs, gs))


def circle_arc(x, xp, yp):
    """Simplified circle-arc equating (Livingston & Kim, 2009), ported from R equate ``circlearc`` (simple=TRUE).

    xp, yp: (low, mid, high) points. A linear function joins the end points; a circle through the
    three points' residuals from that line is added inside [low, high]; outside, the line is used.
    """
    x = np.asarray(x, float)
    slope = (yp[2] - yp[0]) / (xp[2] - xp[0]); intercept = yp[0] - slope * xp[0]
    yps = [yp[i] - (xp[i] * slope + intercept) for i in range(3)]
    out = slope * x + intercept
    inside = (x >= xp[0]) & (x <= xp[2])
    if yps[1] == 0:
        out[inside] = x[inside]
        return out
    cx = (xp[2] ** 2 - xp[0] ** 2) / (2 * (xp[2] - xp[0]))
    cy = ((xp[0] ** 2) * (xp[2] - xp[1]) - (xp[1] ** 2 + yps[1] ** 2) * (xp[2] - xp[0]) + (xp[2] ** 2) * (xp[1] - xp[0])) / (2 * (yps[1] * (xp[0] - xp[2])))
    r = np.hypot(cx - xp[0], cy)
    root = np.sqrt(r ** 2 - (x[inside] - cx) ** 2)
    out[inside] = (cy - root if yps[1] < 0 else cy + root) + out[inside]
    return out


def counterbalanced(t1, t2, type="linear"):
    """Counterbalanced single-group design: t1 = group taking X then Y, t2 = Y then X (both tables X by Y).

    Mean/linear equating with X and Y moments averaged equally over the two orders (R equate ``cb``).
    """
    if type not in ("mean", "linear"):
        raise ValueError("Dengelenmiş desen: yalnız ortalama ve doğrusal eşitleme (R referansı)")
    t1, t2 = np.asarray(t1, float), np.asarray(t2, float)
    if t1.shape != t2.shape or t1.ndim != 2:
        raise ValueError("İki sıralama grubu aynı X×Y tablosu biçiminde olmalı")
    m = [sample_moments(t.sum(ax)) for t in (t1, t2) for ax in (1, 0)]  # x1, y1, x2, y2
    mux, muy = (m[0][0] + m[2][0]) / 2, (m[1][0] + m[3][0]) / 2
    sx, sy = np.sqrt((m[0][1] ** 2 + m[2][1] ** 2) / 2), np.sqrt((m[1][1] ** 2 + m[3][1] ** 2) / 2)
    x = np.arange(t1.shape[0], dtype=float)
    if type == "mean":
        return dict(scale=x.astype(int), yx=(t1.shape[1] - 1) / (t1.shape[0] - 1) * (x - mux) + muy, type=type, design="CB")
    _check_var(sx, "X"); _check_var(sy, "Y")
    return dict(scale=x.astype(int), yx=_linear(x, mux, sx, muy, sy), type=type, design="CB")
