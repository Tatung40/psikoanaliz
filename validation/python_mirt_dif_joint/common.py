"""Protocol v2: common-likelihood cross-evaluation of archived Python and R mirt coefficients.

One independent evaluator maps both engines' coefficients to a common item parameterisation and evaluates
(i) each engine's own quadrature (mapping check: must reproduce the reported log-likelihood),
(ii) an exact common quadrature (201-point Gauss-Hermite in each group's own N(mu, sigma^2) metric), and
(iii) the analytic score of the exact log-likelihood on the constrained parameter space (softmax families).
Limits are those of PROTOCOL.json; nothing here changes them."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp, log_expit

HERE = Path(__file__).parent
P = json.loads((HERE / "PROTOCOL.json").read_text())
SOFTMAX = {"1PL", "2PL", "PCM", "GPCM", "NRM"}


def from_python(model, q):
    if model in ("1PL", "2PL", "3PL", "4PL"):
        a, b = q["discrimination"][0], q["difficulty"][0]
        g, u = (q.get("guessing") or [0.0])[0], (q.get("upper") or [1.0])[0]
        return ("bin", a, -a * b, g, u)
    if model == "GRM":
        a = q["discrimination"][0]; return ("cum", a, [-a * b for b in q["thresholds"]])
    if model in ("PCM", "GPCM"):
        a = q["discrimination"][0]; st = np.r_[0.0, np.asarray(q["steps"])]
        return ("soft", a * np.arange(len(st)), -a * np.cumsum(st))
    return ("soft", np.asarray(q["slopes"], float), np.asarray(q["intercepts"], float))


def from_r(model, q):
    if "ak0" in q:
        K = sum(k.startswith("ak") for k in q)
        return ("soft", q["a1"] * np.array([q[f"ak{c}"] for c in range(K)]), np.array([q[f"d{c}"] for c in range(K)]))
    if model == "GRM":
        return ("cum", q["a1"], [q[f"d{c}"] for c in range(1, sum(k.startswith("d") for k in q) + 1)])
    return ("bin", q["a1"], q["d"], q.get("g", 0.0), q.get("u", 1.0))


def logprob(item, theta, K):
    """(Q, K) category log-probabilities."""
    if item[0] == "bin":
        _, a, d, g, u = item
        if not 0 <= g <= u <= 1: raise ValueError('Invalid asymptotes')
        eta = a * theta + d
        with np.errstate(divide='ignore'):
            return np.c_[np.logaddexp(np.log1p(-u), np.log(u-g)+log_expit(-eta)),
                         np.logaddexp(np.log(g), np.log(u-g)+log_expit(eta))]
    if item[0] == "cum":
        _, a, d = item; d = np.asarray(d, float)
        if not np.isfinite(d).all() or np.any(np.diff(d)>0): raise ValueError('Invalid ordered thresholds')
        eta = a * theta[:, None] + d[None]
        with np.errstate(divide='ignore'):
            middle = log_expit(eta[:, :-1]) + log_expit(-eta[:, 1:]) + np.log(-np.expm1(np.diff(d)))[None]
        return np.c_[log_expit(-eta[:, 0]), middle, log_expit(eta[:, -1])]
    _, s, t = item; eta = np.outer(theta, s) + t
    return eta - logsumexp(eta, axis=1, keepdims=True)


def nodes(scheme, mean, var):
    sd = np.sqrt(var)
    if scheme == "python":
        z, w = np.polynomial.hermite_e.hermegauss(P["solver"]["n_quadpts"])
        lw = np.log(w) + (-0.5 * ((z - mean) / sd) ** 2 - np.log(sd)) + 0.5 * z ** 2
        return z, lw - logsumexp(lw), z
    if scheme == "r":
        th = np.linspace(-6, 6, P["solver"]["n_quadpts"]); lw = -0.5 * ((th - mean) / sd) ** 2
        return th, lw - logsumexp(lw), None
    z, w = np.polynomial.hermite_e.hermegauss(201)
    return mean + sd * z, np.log(w) - logsumexp(np.log(w)), z


def group_terms(Y, items, scheme, mean, var):
    th, lw, z = nodes(scheme, mean, var)
    K = int(Y.max()) + 1 if len(items) else 2
    lps = [logprob(it, th, max(K, 2)) for it in items]
    L = np.zeros((len(Y), len(th)))
    for j, lp in enumerate(lps): L += lp[:, Y[:, j]].T
    post = L + lw; ll = logsumexp(post, axis=1)
    return ll.sum(), np.exp(post - ll[:, None]), th, z


def evaluate(model, coef, data, scope, scheme, conv):
    total = 0.0; parts = {}
    for k, g in enumerate(scope):
        key = "reference" if k == 0 and "reference" in coef else g
        c = coef[key]; Y = data[g]
        items = [conv(model, q) for q in c["items"]]
        ll, post, th, z = group_terms(Y, items, scheme, c["mean"], c["var"])
        total += ll; parts[g] = (items, post, th, z, Y)
    return total, parts


def score(model, parts, scope, free_s, free_t, names):
    """Analytic exact-likelihood score on the constrained space (shared item parameters summed over groups;
    reference N(0,1) fixed). Softmax families only."""
    grads = {}
    def add(key, v): grads[key] = grads.get(key, 0.0) + v
    for k, g in enumerate(scope):
        items, post, th, z, Y = parts[g]
        dtheta = np.zeros((len(Y), len(th)))
        for j, it in enumerate(items):
            s, t = (np.array([0.0, it[1]]), np.array([0.0, it[2]])) if it[0] == "bin" else (it[1], it[2])
            eta = np.outer(th, s) + t; Pc = np.exp(eta - logsumexp(eta, axis=1, keepdims=True))
            ind = np.eye(len(s))[Y[:, j]]                                  # N x K
            resid = ind[:, None, :] - Pc[None]                             # N x Q x K
            gt = np.einsum("nq,nqk->k", post, resid); gs = np.einsum("nq,q,nqk->k", post, th, resid)
            dtheta += s[Y[:, j]][:, None] - (Pc @ s)[None]
            name = names[j]; ts = (name, g) if name in free_t else (name, "*"); ss = (name, g) if name in free_s else (name, "*")
            if model in ("1PL", "PCM"): slope = []
            elif model in ("2PL", "GPCM"): slope = [float(np.arange(len(s)) @ gs)]
            else: slope = list(gs[1:])
            for c, v in enumerate(gt[1:]): add(("t", c) + ts, v)
            for c, v in enumerate(slope): add(("s", c) + ss, v)
        if k:
            add(("mu", g), float(np.sum(post * dtheta)))
            add(("sd", g), float(np.sum(post * dtheta * z)))
    return max(abs(v) for v in grads.values())


def main(d):
    d = Path(d)
    pyf = pd.read_csv(d / "python_fits.csv", keep_default_na=False); rf = pd.read_csv(d / "r_fits.csv")
    pyc = json.loads((d / "python_coefficients.json").read_text()); rc = json.loads((d / "r_coefficients.json").read_text())
    fx = {k: pd.read_csv(d / f"data_{k}.csv") for k in P["fixtures"]}
    L = P["limits"]; rows = []
    for k in range(len(pyf)):
        f = pyf.iloc[k]; model = f.Model; scope = f.Groups.split(" | ")
        frame = fx[f.Fixture]; names = P["fixtures"][f.Fixture]["items"]
        lab = {"reference": "R", "F0": "F0", "F1": "F1"}
        data = {g: frame.loc[frame.G3 == lab[g], names].to_numpy(int) for g in scope}
        fs = set(filter(None, f.Free_slopes.split(","))); ft = set(filter(None, f.Free_intercepts.split(",")))
        py_c = {(scope[0] if g == "reference" else g): v for g, v in pyc[k].items()}
        r_c = rc[k]
        own_py, _ = evaluate(model, py_c, data, scope, "python", from_python)
        own_r, _ = evaluate(model, r_c, data, scope, "r", from_r)
        ex_py, parts_py = evaluate(model, py_c, data, scope, "exact", from_python)
        ex_r, parts_r = evaluate(model, r_c, data, scope, "exact", from_r)
        row = dict(row=k, Model=model, Groups=f.Groups, Free_slopes=f.Free_slopes, Free_intercepts=f.Free_intercepts,
                   map_err_python=abs(own_py - f.LogLik), map_err_r=abs(own_r - rf.LogLik[k]),
                   exact_python=ex_py, exact_r=ex_r, exact_r_minus_python=ex_r - ex_py,
                   reported_python=f.LogLik, reported_r=rf.LogLik[k])
        if model in SOFTMAX:
            row["score_max_python"] = score(model, parts_py, scope, fs, ft, names)
            row["score_max_r"] = score(model, parts_r, scope, fs, ft, names)
        if model in ("3PL", "4PL"):   # exact constraints and bounds in each engine's archived coefficients
            for eng, c in (("python", py_c), ("r", r_c)):
                conv = from_python if eng == "python" else from_r
                gu = np.array([[conv(model, q)[3:] for q in c[g]["items"]] for g in scope])
                row[f"gu_equal_{eng}"] = float(np.abs(gu - gu[:1]).max())
                row[f"g_min_{eng}"] = float(gu[..., 0].min()); row[f"u_max_{eng}"] = float(gu[..., 1].max())
        rows.append(row)
    fits = pd.DataFrame(rows)
    dif = pd.read_csv(d / "python_dif.csv")
    key = lambda m, g, ll: fits.index[(fits.Model == m) & (fits.Groups == g) & np.isclose(fits.reported_python, ll, rtol=0, atol=0)][0]
    out = []
    for t in dif.itertuples():
        h1, h0 = key(t.Model, t.Groups, t.LogLik_H1), key(t.Model, t.Groups, t.LogLik_H0)
        lr_py = 2 * (fits.exact_python[h1] - fits.exact_python[h0]); lr_r = 2 * (fits.exact_r[h1] - fits.exact_r[h0])
        out.append(dict(Model=t.Model, Contrast=t.Contrast, Groups=t.Groups, Family=t.Family, Item=t.Item, df=t.df,
                        LR_reported_python=t.LR, LR_exact_python=lr_py, LR_exact_r=lr_r,
                        exact_lr_diff=abs(lr_py - lr_r), reported_vs_exact_python=abs(t.LR - lr_py)))
    lr = pd.DataFrame(out)
    summary = {}
    for m in fits.Model.unique():
        F, Q = fits[fits.Model == m], lr[lr.Model == m]
        res = dict(map_python=float(F.map_err_python.max()), map_r=float(F.map_err_r.max()),
                   exact_loglik=float(F.exact_r_minus_python.abs().max()), exact_lr=float(Q.exact_lr_diff.max()),
                   reported_vs_exact_lr_python=float(Q.reported_vs_exact_python.max()),
                   r_higher_exact=int((F.exact_r_minus_python > L["loglik_abs"]).sum()),
                   python_higher_exact=int((F.exact_r_minus_python < -L["loglik_abs"]).sum()))
        if "score_max_python" in F: res.update(score_python=float(F.score_max_python.max()), score_r=float(F.score_max_r.max()))
        mapping = res["map_python"] <= P["v2"]["mapping_abs"] and res["map_r"] <= P["v2"]["mapping_abs"]
        common = res["exact_loglik"] <= L["loglik_abs"] and res["exact_lr"] <= L["lr_abs"]
        res["v2_common_likelihood"] = "PASS" if mapping and common else ("MAPPING FAIL" if not mapping else "FAIL")
        res["v2_reported_faithful"] = bool(res["reported_vs_exact_lr_python"] <= L["lr_abs"])
        summary[m] = res
    fits.to_csv(d / "common_fits.csv", index=False); lr.to_csv(d / "common_lr.csv", index=False)
    (d / "common_summary.json").write_text(json.dumps(summary, indent=1))
    print(pd.DataFrame(summary).T.to_string())
    cols = [c for c in fits.columns if c.startswith(("gu_equal", "g_min", "u_max"))]
    if cols: print(fits.groupby("Model")[cols].agg(["min", "max"]).dropna(how="all").to_string())
    worst = fits.loc[fits.exact_r_minus_python.abs() > L["loglik_abs"], ["Model", "Groups", "Free_slopes", "Free_intercepts", "exact_r_minus_python"]
                     + [c for c in ("score_max_python", "score_max_r") if c in fits]]
    print(worst.to_string())
    return summary


if __name__ == "__main__":
    s = main(sys.argv[1] if len(sys.argv) > 1 else "joint_out")
    sys.exit(0 if all(v["v2_common_likelihood"] != "MAPPING FAIL" for v in s.values()) else 1)
