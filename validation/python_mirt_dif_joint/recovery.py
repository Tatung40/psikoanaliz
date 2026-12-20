"""Preregistered, validation-only completion of archived fits; never a production estimator.

Physical coordinates, shared slots, normalized GH61 masses and analytic scores.
No archived file is modified. Run only after RECOVERY_PROTOCOL.json is committed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, root
from scipy.special import expit, log_expit, logsumexp

from validation.python_mirt_dif_joint.common import P, from_python, from_r, nodes


class Likelihood:
    def __init__(self, row, coefficients, frame, engine="python", scheme="python"):
        self.model = row.Model
        self.scope = row.Groups.split(" | ")
        self.names = P["fixtures"][row.Fixture]["items"]
        self.scheme = scheme
        self.keys, self.bounds, self.values = [], [], []
        self.slots, self.data, self.categories = {}, {}, {}
        fs = set(str(row.Free_slopes).split(",")); ft = set(str(row.Free_intercepts).split(","))
        conv = from_python if engine == "python" else from_r
        for gi, g in enumerate(self.scope):
            c = coefficients["reference" if gi == 0 and "reference" in coefficients else g]
            label = "R" if g == "reference" else g
            y, counts = np.unique(frame.loc[frame.G3 == label, self.names].to_numpy(int), axis=0, return_counts=True)
            self.data[g] = y, counts
            for j, q in enumerate(c["items"]):
                it = conv(self.model, q)
                self.categories[g, j] = len(it[1]) if self.model == 'NRM' else 2
                pars = {"s": it[1][1:], "t": it[2][1:]} if self.model == "NRM" else {
                    "a": [it[1]], "b": [-it[2] / it[1]], "c": [it[3]]}
                if self.model == "4PL": pars["u"] = [it[4]]
                for name, values in pars.items():
                    group = g if (name in ("a", "s") and self.names[j] in fs or name in ("b", "t") and self.names[j] in ft) else "*"
                    for k, value in enumerate(values):
                        key = name, j, group, k
                        box = {"a": (.1, 5), "b": (-6, 6), "c": (0, .5), "u": (.5, 1), "s": (-5, 5), "t": (-6, 6)}[name]
                        slot = self._add(key, value, box)
                        self.slots[g, j, name, k] = slot
            if gi:
                self._add(("mu", g), c["mean"], (-np.inf, np.inf))
                self._add(("sd", g), np.sqrt(c["var"]), (np.exp(-7), np.exp(7)))
        self.x = np.array(self.values)
        self.bounds = np.array(self.bounds)
        self.n = sum(counts.sum() for _, counts in self.data.values())

    def _add(self, key, value, box):
        if key in self.keys:
            k = self.keys.index(key)
            if not np.isclose(self.values[k], value, atol=1e-9, rtol=0):
                raise ValueError(f"Shared parameter differs: {key}")
            return k
        self.keys.append(key); self.values.append(float(value)); self.bounds.append(box)
        return len(self.keys) - 1

    def __call__(self, x):
        grad = np.zeros(len(x)); total = 0.
        for gi, g in enumerate(self.scope):
            y, freq = self.data[g]
            mu = x[self.keys.index(("mu", g))] if gi else 0.
            sd = x[self.keys.index(("sd", g))] if gi else 1.
            th, lw, z = nodes(self.scheme, mu, sd * sd)
            lps, params = [], []
            for j in range(len(self.names)):
                get = lambda name, k=0: x[self.slots[g, j, name, k]]
                if self.model == "NRM":
                    K = self.categories[g, j]
                    s = np.r_[0., [get("s", k) for k in range(K - 1)]]
                    t = np.r_[0., [get("t", k) for k in range(K - 1)]]
                    eta = np.outer(th, s) + t
                    lp = eta - logsumexp(eta, axis=1, keepdims=True)
                    params.append((s, t))
                else:
                    a, b, c = get("a"), get("b"), get("c")
                    u = get("u") if self.model == "4PL" else 1.
                    eta = a * (th - b)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        lp1 = np.logaddexp(np.log(c), np.log(u-c) + log_expit(eta))
                        lp0 = np.logaddexp(np.log1p(-u), np.log(u-c) + log_expit(-eta))
                    lp = np.c_[lp0, lp1]; params.append((a, b, c, u, eta))
                lps.append(lp)
            joint = sum(lp[:, y[:, j]].T for j, lp in enumerate(lps)) + lw
            ll = logsumexp(joint, axis=1)
            post = np.exp(joint - ll[:, None]) * freq[:, None]
            total += float(freq @ ll)
            nk = post.sum(axis=0); dtheta = np.zeros(len(th))
            for j, lp in enumerate(lps):
                obs = post.T @ np.eye(lp.shape[1])[y[:, j]]
                if self.model == "NRM":
                    s, _ = params[j]; resid = obs - nk[:, None] * np.exp(lp)
                    gs = th @ resid; gt = resid.sum(axis=0)
                    for k in range(len(s) - 1):
                        grad[self.slots[g, j, "s", k]] += gs[k + 1]
                        grad[self.slots[g, j, "t", k]] += gt[k + 1]
                    dtheta += resid @ s
                else:
                    a, b, c, u, eta = params[j]
                    lL, lQ = log_expit(eta), log_expit(-eta)
                    # Weighted physical derivatives stay meaningful at c=0 or u=1.
                    h = obs[:, 1] * np.exp(lL+lQ-lp[:, 1]) - obs[:, 0] * np.exp(lL+lQ-lp[:, 0])
                    h *= u-c
                    grad[self.slots[g, j, "a", 0]] += h @ (th-b)
                    grad[self.slots[g, j, "b", 0]] -= a * h.sum()
                    grad[self.slots[g, j, "c", 0]] += np.sum(obs[:, 1]*np.exp(lQ-lp[:, 1]) - obs[:, 0]*np.exp(lQ-lp[:, 0]))
                    if self.model == "4PL":
                        grad[self.slots[g, j, "u", 0]] += np.sum(obs[:, 1]*np.exp(lL-lp[:, 1]) - obs[:, 0]*np.exp(lL-lp[:, 0]))
                    dtheta += a * h
            if gi:
                if self.scheme == "exact":
                    gm, gs = dtheta.sum(), dtheta @ z
                else:
                    # d log normalized w = d log unnormalized w - E_prior[d log w].
                    prior = np.exp(lw)
                    hm = (th-mu) / sd**2
                    hs = (th-mu)**2 / sd**3 - 1/sd
                    gm = nk @ (hm - prior @ hm)
                    gs = nk @ (hs - prior @ hs)
                grad[self.keys.index(("mu", g))] = gm
                grad[self.keys.index(("sd", g))] = gs
        return total, grad

    def feasible(self, x):
        return bool(np.isfinite(x).all() and (x >= self.bounds[:, 0]-1e-9).all() and (x <= self.bounds[:, 1]+1e-9).all())

    def coefficients(self, x):
        out = {}
        for gi, g in enumerate(self.scope):
            items = []
            for j in range(len(self.names)):
                get = lambda name, k=0: float(x[self.slots[g, j, name, k]])
                if self.model == "NRM":
                    K = self.categories[g, j]
                    items.append(dict(slopes=[0.]+[get("s", k) for k in range(K-1)], intercepts=[0.]+[get("t", k) for k in range(K-1)]))
                else:
                    q = dict(discrimination=[get("a")], difficulty=[get("b")], guessing=[get("c")])
                    if self.model == "4PL": q["upper"] = [get("u")]
                    items.append(q)
            out[g] = dict(mean=float(x[self.keys.index(("mu", g))]) if gi else 0., var=float(x[self.keys.index(("sd", g))]**2) if gi else 1., items=items)
        return out


def diagnostics(fun, x, curvature=False):
    ll, score = fun(x); lower = abs(x-fun.bounds[:, 0]) <= 1e-6; upper = abs(fun.bounds[:, 1]-x) <= 1e-6
    residual = np.where(lower, np.maximum(score, 0), np.where(upper, np.minimum(score, 0), score))
    out = dict(loglik=ll, feasible=fun.feasible(x), score_max=float(abs(score).max()), kkt_per_person=float(abs(residual).max()/fun.n),
               active=[dict(parameter=str(fun.keys[i]), value=float(x[i]), physical_score=float(score[i])) for i in np.flatnonzero(lower|upper)],
               violations=[dict(parameter=str(fun.keys[i]), value=float(x[i]), bounds=fun.bounds[i].tolist())
                           for i in np.flatnonzero((x<fun.bounds[:, 0]-1e-9)|(x>fun.bounds[:, 1]+1e-9))])
    if curvature:
        inactive = np.flatnonzero(~(lower|upper)); matrices = []
        for step in (1e-4, 5e-5):
            H = np.zeros((len(inactive), len(inactive)))
            for col, i in enumerate(inactive):
                h = step * max(1., abs(x[i])); a=x.copy(); b=x.copy(); a[i]+=h; b[i]-=h
                H[:, col] = -(fun(a)[1][inactive]-fun(b)[1][inactive])/(2*h)
            matrices.append((H+H.T)/2)
        H1, H2 = matrices; ev = np.linalg.eigvalsh(H2)
        scale = np.sqrt(np.maximum(abs(np.diag(H2)), np.finfo(float).tiny))
        condition = float(ev[-1]/ev[0]) if ev[0]>0 else None
        stability = float(np.max(abs(H1-H2)/np.outer(scale, scale)))
        out.update(information_min=float(ev[0]), information_max=float(ev[-1]), condition=condition, curvature_stability=stability,
                   regular=bool(out["feasible"] and out["kkt_per_person"]<=1e-5 and ev[0]>0 and condition<=1e8 and stability<=.001),
                   curvature_scope="Inactive-coordinate tangent; boundaries preclude ordinary inference")
    return out


def derivative_check(fun, x):
    # Interior evaluation permits central differences of physical c/u at boundary fits.
    x = x.copy()
    for i, (lo, hi) in enumerate(fun.bounds):
        if np.isfinite(lo): x[i] = max(x[i], lo+.001)
        if np.isfinite(hi): x[i] = min(x[i], hi-.001)
    analytic = fun(x)[1]; errors = []
    for step in (1e-5, 5e-6):
        numeric = []
        for i in range(len(x)):
            h=step*max(1.,abs(x[i])); a=x.copy(); b=x.copy(); a[i]+=h; b[i]-=h
            numeric.append((fun(a)[0]-fun(b)[0])/(2*h))
        errors.append(float(abs(analytic-numeric).max()/fun.n))
    if max(errors)>1e-5: raise ValueError(f"Derivative check failed: {errors}")
    return errors


def main(source, output):
    source, output = Path(source), Path(output); output.mkdir(parents=True, exist_ok=True)
    fits = pd.read_csv(source/"python_fits.csv", keep_default_na=False)
    common = pd.read_csv(source/"common_fits.csv")
    py = json.loads((source/"python_coefficients.json").read_text()); rc = json.loads((source/"r_coefficients.json").read_text())
    result = dict(protocol_sha256=hashlib.sha256(Path(__file__).with_name("RECOVERY_PROTOCOL.json").read_bytes()).hexdigest(),
                  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()},
                  inference=False, baseline=[], completions=[])
    def make(k, engine="python", scheme="python"):
        row = fits.iloc[k]; frame = pd.read_csv(source/f"data_{row.Fixture}.csv")
        return Likelihood(row, (py if engine=="python" else rc)[k], frame, engine, scheme)
    for k in fits.index[fits.Model.isin(["3PL", "4PL"])]:
        for engine in ("python", "r"):
            f = make(k, engine)
            result["baseline"].append(dict(row=int(k), model=f.model, engine=engine, **diagnostics(f, f.x)))
    for model in ("NRM", "3PL", "4PL"):
        rows = [193, 194] if model=="NRM" else [int(common.loc[common.Model==model, "exact_r_minus_python"].abs().idxmax())]
        for k in rows:
            f = make(k); checks = derivative_check(f, f.x)
            starts = [("python", f.x)]
            if model!="NRM":
                r = make(k, "r"); starts.append(("r_projected", np.clip(r.x, f.bounds[:, 0], f.bounds[:, 1])))
            if model=="4PL":
                for label, c, u in (("boundary", 0., 1.), ("interior", .1, .9)):
                    x=f.x.copy()
                    for i, key in enumerate(f.keys):
                        if key[0]=="c": x[i]=c
                        if key[0]=="u": x[i]=u
                    starts.append((label,x))
            for label, x in starts:
                if model=="NRM":
                    opt = root(lambda v:f(v)[1], x, method="hybr", options=dict(maxfev=2000, xtol=1e-9))
                else:
                    def loss_grad(v):
                        ll, gradient = f(v)
                        return -ll, -gradient
                    opt = minimize(loss_grad, x, jac=True, method="L-BFGS-B", bounds=f.bounds,
                                   options=dict(maxiter=2000,maxfun=10000,ftol=1e-14,gtol=1e-7))
                ex = make(k, scheme="exact")
                rec = dict(row=k, model=model, start=label, derivative_errors_per_person=checks, solver_success=bool(opt.success),
                           message=str(opt.message), nfev=int(opt.nfev), gh61=diagnostics(f,opt.x,True),
                           gh201=diagnostics(ex,opt.x,True), coefficients=f.coefficients(opt.x))
                result["completions"].append(rec)
                print(k,model,label,rec["gh61"],flush=True)
                (output/"recovery.json").write_text(json.dumps(result,indent=1,allow_nan=False))
    cross_starts = []
    for model in ('3PL','4PL'):
        best = max((r for r in result['completions'] if r['model']==model and r['gh61']['feasible']), key=lambda r:r['gh61']['loglik'])
        row = fits.iloc[best['row']]
        cross_starts.append(dict(row=best['row'], model=model, scope=row.Groups.split(' | '),
                                 items=P['fixtures'][row.Fixture]['items'],
                                 free_slopes=list(filter(None,row.Free_slopes.split(','))),
                                 free_intercepts=list(filter(None,row.Free_intercepts.split(','))),
                                 parameters=int(row.Parameters),coefficients=best['coefficients']))
    (output/'cross_start_input.json').write_text(json.dumps(cross_starts,indent=1))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("source"); parser.add_argument("output")
    args=parser.parse_args(); main(args.source,args.output)
