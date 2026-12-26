"""Complete only failed local stationarity checks with a single-mode veto."""
import numpy as np
from scipy.special import expit

from core.irt_binary_methods import KKT_TOL, _objective, modal_diagnostics, person_scores as _native_scores


def unique_mode(p, y, t, map_score):
    """Exclude every competing stationary point on [-6,6].

    Each log response has the form log(A+B exp(z))-log(1+exp(z)).
    Bound both sigmoids monotonically on each cell. On the hull of cells
    that could contain a zero, bound the second derivative above using
    extrema of the logistic density (peak at zero). Fail on ambiguity.
    """
    use = np.isfinite(y)
    a, b, g, u = p[:, use]
    if not (len(a) and abs(t) < 6-1e-4 and np.isfinite(p).all()
            and (a > 0).all() and (g >= 0).all() and (u <= 1).all() and (u > g).all()):
        return False
    A, B = np.where(y[use] == 1, (g, u), (1-g, 1-u))
    with np.errstate(divide="ignore"):
        shift = np.log(B) - np.log(A)
    grid = np.linspace(-6., 6., 513)
    z = a * (grid[:, None] - b)
    f, h = expit(z), expit(z + shift)
    lo = (h[:-1] - f[1:]) @ a - map_score * grid[1:]
    hi = (h[1:] - f[:-1]) @ a - map_score * grid[:-1]
    i = min(np.searchsorted(grid, t)-1, np.argmax(lo <= 0))
    j = max(np.searchsorted(grid, t), len(lo)-np.argmax(hi[::-1] >= 0))
    if not (lo[0] > 0 and hi[-1] < 0 and np.all(lo[:i] > 0) and np.all(hi[j:] < 0)):
        return False
    z = z[i:j+1]
    w = z + shift
    near = np.maximum(0, np.maximum(w[:-1], -w[1:]))
    far = np.maximum(abs(z[:-1]), abs(z[1:]))
    upper = (expit(near)*expit(-near) - expit(far)*expit(-far)) @ (a*a) - map_score
    return bool(np.all(upper < 0))


def _global_wle(outcome, frame, x):
    """Outside the library's limits a steep 3PL item can give the WLE objective several maxima. Keep only the highest."""
    rows = np.flatnonzero(frame["Yetenek (θ)"].notna())
    if len(rows):
        use, own = x[rows], frame["Yetenek (θ)"].to_numpy(float)[rows]
        value = _objective(outcome.fit.model, use, own, "WLE")
        best = np.max([_objective(outcome.fit.model, use, np.full(len(rows), t), "WLE") for t in np.linspace(-6., 6., 513)], axis=0)
        for k in rows[best > value + 1e-6]:
            frame.loc[k, ["Yetenek (θ)", "SH (θ)", "KKT artık", "Durum"]] = [np.nan, np.nan, np.nan, "Birden çok yerel maksimum; WLE puanı gösterilmedi"]
    return frame


def person_scores(outcome, responses, *, method, identifiers=None):
    import mirt
    frame = _native_scores(outcome, responses, method=method, identifiers=identifiers)
    if method == "WLE" and (getattr(outcome, "masked_profile", None) or {}).get("outside"):
        return _global_wle(outcome, frame, np.asarray(responses, float))
    bad = np.flatnonzero(frame["Durum"].str.startswith("Durağanlık"))
    if method not in ("MLE", "MAP") or not len(bad):
        return frame
    x = np.asarray(responses, float)[bad]
    name = "ML" if method == "MLE" else "MAP"
    model = outcome.fit.model
    p = model.parameters
    unit = np.ones(x.shape[1])
    chart = np.array([p.get("discrimination", unit), p["difficulty"],
                      p.get("guessing", unit*0), p.get("upper", unit)])
    raw = mirt.fscores(outcome.fit, x, method=name, bounds=(-6., 6.))
    initial = np.asarray(raw.theta, float).ravel()
    t = initial.copy()

    def check(v):
        return modal_diagnostics(model, x, v, name)

    def curvature(v):
        return (check(v-.001)["score"]-check(v+.001)["score"])/.002

    for _ in range(4):
        I = curvature(t)
        delta = np.divide(check(t)["score"], I, out=np.zeros_like(t), where=I>0)
        candidate = t+delta
        t = np.where(abs(candidate-initial) <= .001, candidate, t)
    d = check(t)
    H = curvature(t)
    I = H if name == "MAP" else sum(
        np.asarray(model.information(t[:,None], item_idx=j)).ravel()*np.isfinite(x[:,j])
        for j in range(x.shape[1]))
    base = check(initial)["objective"]
    ends = np.maximum(check(np.full_like(t, -6.))["objective"],
                      check(np.full_like(t, 6.))["objective"])
    se = np.asarray(raw.standard_error).ravel()
    ok = ((H>0) & np.isfinite(H) & np.isfinite(I) & (I>0) & (se>0) & np.isfinite(se)
          & (abs(initial)<6-1e-4) & (abs(t-initial)<=.001)
          & (abs(d["projected_score"])<=KKT_TOL) & (d["derivative_step_difference"]<=1e-6)
          & (d["objective"]>=base) & (d["objective"]>ends) & np.isfinite(d["objective"]))
    for k in np.flatnonzero(ok):
        if unique_mode(chart, x[k], t[k], int(name=="MAP")):
            frame.loc[bad[k], ["Yetenek (θ)", "SH (θ)", "KKT artık", "Durum"]] = [
                t[k], 1/np.sqrt(I[k]), d["projected_score"][k],
                "Hesaplandı; madde kestirimlerine koşullu (Newton ile tamamlandı)"]
    return frame
