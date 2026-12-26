"""Numerical dominance check over the native [-6,6] person search domain."""
import numpy as np
from scipy.special import log_expit, logsumexp


def _chart(model, params):
    a = np.asarray(params["discrimination"]).reshape(-1)
    if model in ("2PL", "3PL"):
        b = params["difficulty"]
        c = params.get("guessing", np.zeros_like(a))
        with np.errstate(divide="ignore"):
            lc = np.log(c)

        def terms(t):
            z = (t[:, None]-b)*a
            logp = np.logaddexp(lc, z) + log_expit(-z)
            logq = np.log1p(-c) + log_expit(-z)
            info = np.exp(2*np.log(a) + logq + 2*log_expit(z) - logp)
            return np.stack((logq, logp), axis=2), info

        return terms, a*a/4, 3*a*a/4
    if model == "GRM":
        b = params["thresholds"]

        def terms(t):
            z = (t[:, None, None]-b)*a[:, None]
            lo, hi = log_expit(z), log_expit(-z)
            mid = lo[:, :, :-1]+hi[:, :, 1:]+np.log(-np.expm1(np.diff(z, axis=2)))
            logs = np.concatenate((hi[:, :, :1], mid, lo[:, :, -1:]), axis=2)
            # Equivalent to a²(1-sum p³)/3, without subtracting from one.
            p = np.exp(logs)
            info = a*a*np.sum(p*(-np.expm1(2*logs)), axis=2)/3
            return logs, info

        return terms, a*a/2, 1.5*a*a
    if model != "GPCM":
        raise ValueError(model)
    b = params["steps"]
    k = np.arange(b.shape[1]+1)

    def terms(t):
        z = np.cumsum((t[:, None, None]-b)*a[:, None], axis=2)
        z = np.concatenate((np.zeros_like(z[:, :, :1]), z), axis=2)
        logs = z-logsumexp(z, axis=2, keepdims=True)
        p = np.exp(logs)
        return logs, a*a*np.sum(p*(k-(p@k)[:, :, None])**2, axis=2)

    bound = (a*k[-1])**2/4
    return terms, bound, 2*bound


def _screen(model, params, x, theta, method):
    """If f'' >= -L, f is bounded above by its chord plus L h²/8.
    Subdivide every uncertain cell. Refuse on exhaustion or any nonfinite value.
    This is a floating point screen, not a theorem about unbounded tails.
    """
    terms, loss, info_loss = _chart(model, params)
    obs = np.isfinite(x)
    category = np.where(obs, x, 0).astype(int)
    bound = obs @ loss
    if method == "WLE":
        bound += .5*np.max(obs*info_loss, axis=1)
    elif method == "MAP":
        bound += 1

    def value(i, t):
        logp, info = terms(t)
        ll = np.take_along_axis(logp, category[i, :, None], axis=2)[:, :, 0]
        val = np.where(obs[i], ll, 0.).sum(1)
        if method == "WLE":
            val += .5*np.log((info*obs[i]).sum(1))
        elif method == "MAP":
            val -= .5*t*t
        return val

    ids = np.arange(len(x))
    own = value(ids, theta)
    good = np.isfinite(own) & np.isfinite(bound) & (abs(theta) < 6-1e-4)
    grid = np.linspace(-6., 6., 513)
    logs, info = terms(grid)
    design = (x[:, :, None] == np.arange(logs.shape[-1])).reshape(len(x), -1)
    f = design @ logs.reshape(len(grid), -1).T
    if method == "WLE":
        f += .5*np.log(obs @ info.T)
    elif method == "MAP":
        f -= .5*grid**2
    target = own + 1e-6
    good &= np.isfinite(f).all(1) & (f.max(1) <= target)
    h = grid[1]-grid[0]
    row, cell = np.nonzero(good[:, None] & (np.maximum(f[:, :-1], f[:, 1:])
                                           + bound[:, None]*h*h/8 > target[:, None]))
    left, fl, fr = grid[cell], f[row, cell], f[row, cell+1]
    for _ in range(20):
        if not len(row):
            break
        # Work in bounded batches. An unresolved flat objective is refused.
        excessive = np.bincount(row, minlength=len(x)) > 128
        if excessive.any():
            good[excessive] = False
            keep = good[row]
            row, left, fl, fr = row[keep], left[keep], fl[keep], fr[keep]
            if not len(row):
                break
        h /= 2
        fm = value(row, left+h)
        good[row[~np.isfinite(fm) | (fm > target[row])]] = False
        row, left = np.tile(row, 2), np.r_[left, left+h]
        fl, fr = np.r_[fl, fm], np.r_[fm, fr]
        use = good[row] & (np.maximum(fl, fr)+bound[row]*h*h/8 > target[row])
        row, left, fl, fr = row[use], left[use], fl[use], fr[use]
    good[row] = False
    return good


def checked_scores(outcome, frame, x, method):
    rows = np.flatnonzero(frame["Yetenek (θ)"].notna())
    for start in range(0, len(rows), 64):
        use = rows[start:start+64]
        with np.errstate(all="ignore"):
            passed = _screen(outcome.model, outcome.fit.model.parameters, x[use],
                             frame["Yetenek (θ)"].to_numpy(float)[use], method)
        note = ("Birden çok yerel maksimum olasılığı dışlanamadı. WLE puanı gösterilmedi."
                if method == "WLE" else "Seçilen yöntem için en yüksek amaç değeri doğrulanamadı.")
        if not passed.all():
            frame.loc[use[~passed], ["Yetenek (θ)", "SH (θ)", "KKT artık"]] = np.nan
            frame.loc[use[~passed], "Durum"] = note
    return frame
