"""Dedicated multigroup Rasch rating scale (RSM) block for joint LR DIF.

Model (group g, item j, category k = 0..K-1):
    eta_k = sum_{v=1..k} (theta - b_jg - tau_v),  eta_0 = 0,  P = softmax(eta)
Unit slopes; ONE global step vector tau shared by all items and groups, origin tau_1 = 0;
anchor (and non-studied) locations shared across groups; studied locations free per group;
reference group N(0,1); other group means/variances free. Shift b_j -> b_j + d, tau_v -> tau_v - d
(all v) leaves eta unchanged, which tau_1 = 0 removes. Free parameters:
#location slots + (K-2) + 2(G-1). Box (as the Python mirt route): b, tau in [-6, 6].
Integration: the Python mirt GH61 normalised masses log w + log N(theta; mu, sd) - log phi(theta).
Marginal ML by L-BFGS-B with the analytic score; no prior, no inference certification."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

BOX = (-6.0, 6.0)


class RSMFit:
    """Minimal result object with the attributes the joint-DIF gate reads."""
    def __init__(self, **kw): self.__dict__.update(kw)


class RSMLikelihood:
    def __init__(self, y, groups, scope, free_items, n_categories, n_quadpts=61, scheme="python"):
        self.scheme = scheme
        self.scope = list(scope); self.K = int(n_categories); self.J = y.shape[1]
        self.data = {}
        for g in self.scope:
            pat, cnt = np.unique(y[groups == g], axis=0, return_counts=True); self.data[g] = (pat, cnt)
        self.keys = []
        self.loc = {}
        for g in self.scope:
            for j in range(self.J):
                key = ("b", j, g if j in free_items else "*")
                if key not in self.keys: self.keys.append(key)
                self.loc[g, j] = self.keys.index(key)
        self.step = []
        for v in range(2, self.K): self.keys.append(("tau", v)); self.step.append(len(self.keys) - 1)
        self.lat = {}
        for g in self.scope[1:]:
            self.keys += [("mu", g), ("sd", g)]; self.lat[g] = (len(self.keys) - 2, len(self.keys) - 1)
        self.z, w = np.polynomial.hermite_e.hermegauss(201 if scheme == "exact" else n_quadpts); self.logw = np.log(w)
        self.n_quadpts = n_quadpts
        self.bounds = [BOX if k[0] in ("b", "tau") else ((None, None) if k[0] == "mu" else (np.exp(-7), np.exp(7))) for k in self.keys]
        self.n = sum(c.sum() for _, c in self.data.values())

    def nodes(self, mu, sd):
        """python: Python mirt GH reweighted masses; r: R mirt equispaced [-6,6] normalised density; exact: GH201 in N(mu, sd^2)."""
        if self.scheme == "python":
            th = self.z; lw = self.logw - 0.5 * ((th - mu) / sd) ** 2 - np.log(sd) + 0.5 * th ** 2
        elif self.scheme == "r":
            th = np.linspace(-6, 6, self.n_quadpts); lw = -0.5 * ((th - mu) / sd) ** 2
        else:
            th = mu + sd * self.z; lw = self.logw.copy()
        return th, lw - logsumexp(lw)

    def tau(self, x): return np.r_[0.0, x[self.step]] if self.K > 2 else np.zeros(1)

    def __call__(self, x):
        tau = self.tau(x); cumtau = np.cumsum(tau); kk = np.arange(self.K)
        total = 0.0; grad = np.zeros(len(x))
        for gi, g in enumerate(self.scope):
            pat, cnt = self.data[g]
            mu, sd = (x[self.lat[g][0]], x[self.lat[g][1]]) if gi else (0.0, 1.0)
            th, lw = self.nodes(mu, sd)
            lps = []
            for j in range(self.J):
                b = x[self.loc[g, j]]
                eta = np.outer(th, kk) - b * kk - np.r_[0.0, cumtau]
                lps.append(eta - logsumexp(eta, axis=1, keepdims=True))
            joint = sum(lp[:, pat[:, j]].T for j, lp in enumerate(lps)) + lw
            ll = logsumexp(joint, axis=1); total += float(cnt @ ll)
            post = np.exp(joint - ll[:, None]) * cnt[:, None]; nk = post.sum(axis=0)
            dth = np.zeros(len(th))
            for j, lp in enumerate(lps):
                obs = post.T @ np.eye(self.K)[pat[:, j]]
                resid = obs - nk[:, None] * np.exp(lp)            # d/d eta_k
                gk = resid.sum(axis=0)                             # sum over nodes
                grad[self.loc[g, j]] += -(gk @ kk)                 # d eta_k / d b = -k
                # d eta_k / d tau_v = -1 for v <= k  (v >= 2 free)
                for i, v in enumerate(range(2, self.K)): grad[self.step[i]] += -gk[v:].sum()   # tau_v, v >= 2 (tau_1 = 0)
                dth += resid @ kk
            if gi and self.scheme == "exact":   # moving nodes theta = mu + sd z
                grad[self.lat[g][0]] = float(dth.sum()); grad[self.lat[g][1]] = float(dth @ self.z)   # dth: posterior-aggregated d/dtheta
            elif gi:
                prior = np.exp(lw); hm = (th - mu) / sd ** 2; hs = (th - mu) ** 2 / sd ** 3 - 1 / sd
                grad[self.lat[g][0]] = nk @ (hm - prior @ hm); grad[self.lat[g][1]] = nk @ (hs - prior @ hs)
        return total, grad

    def start(self):
        x = np.zeros(len(self.keys))
        for g in self.scope[1:]: x[self.lat[g][1]] = 1.0
        return x


def fit(y, groups, scope, free_items, n_categories, n_quadpts=61, gtol=1e-9, maxiter=20000):
    """Deterministic cold start (locations 0, steps 0, N(0,1) groups); returns RSMFit."""
    L = RSMLikelihood(y, groups, scope, free_items, n_categories, n_quadpts)
    f = lambda x: tuple(-v for v in L(x))
    r = minimize(f, L.start(), jac=True, method="L-BFGS-B", bounds=L.bounds,
                 options=dict(maxiter=maxiter, maxfun=10 * maxiter, ftol=1e-15, gtol=gtol))
    ll, g = L(r.x)
    lo = np.array([b[0] if b[0] is not None else -np.inf for b in L.bounds]); hi = np.array([b[1] if b[1] is not None else np.inf for b in L.bounds])
    act_lo = np.abs(r.x - lo) <= 1e-6; act_hi = np.abs(hi - r.x) <= 1e-6
    resid = np.where(act_lo, np.maximum(g, 0), np.where(act_hi, np.minimum(g, 0), g))   # maximisation KKT
    kkt = float(np.abs(resid).max() / L.n)
    return RSMFit(log_likelihood=ll, n_parameters=len(L.keys), converged=bool(kkt <= 1e-5), kkt_per_person=kkt,
                  n_iterations=int(r.nit), x=r.x, keys=L.keys, active=int((act_lo | act_hi).sum()), likelihood=L,
                  standard_errors={}, group_labels=list(scope), optimizer_message=str(r.message))


def analyze_joint_rsm(data, *, items, group, levels, anchors, studied, n_quadpts=61, withhold_unverified=True):
    """Joint omnibus/pairwise location DIF with the dedicated RSM block (df = G-1 omnibus, 1 pairwise).
    First item must be an anchor (shared origin item for the exact R reference convention)."""
    import pandas as pd
    from scipy.stats import chi2
    from core.python_mirt_dif import JOINT_R_EQUIVALENCE, JOINT_STATUS, _joint_prepare, holm, joint_design, fingerprint
    items = list(items); anchors = list(anchors); studied = list(studied); levels = list(levels)
    if len(set(anchors)) < 2 or not set(anchors) <= set(items) or items[0] not in anchors:
        raise ValueError("RSM: at least two prespecified anchors, including the first item")
    if not studied or len(set(studied)) != len(studied) or not set(studied) <= set(items) - set(anchors):
        raise ValueError("Studied items must be unique nonanchors")
    x, g, names, lab, freq, excluded = _joint_prepare(data, items, group, levels, "PCM", None)   # ordered-category preparation only
    y = x.to_numpy(int); K = len(lab); cache = {}

    def run(scope, free):
        key = (scope, tuple(free))
        if key not in cache:
            mask = np.isin(g, scope); gg = g[mask]
            if scope[0] != "reference": gg = np.where(gg == scope[0], "reference", gg)
            sc = ["reference"] + list(scope[1:])
            cache[key] = fit(y[mask], gg, sc, {items.index(i) for i in free}, K, n_quadpts=n_quadpts)
        return cache[key]

    status = JOINT_R_EQUIVALENCE.get("RSM", "NOT VALIDATED"); rows = []
    for d in joint_design(items, anchors, studied, ("Uniform",), names):
        h1 = run(d["scope"], d["H1"][1]); h0 = run(d["scope"], d["H0"][1])
        lr = 2 * (h1.log_likelihood - h0.log_likelihood); df = h1.n_parameters - h0.n_parameters
        reasons = []
        if not (h0.converged and h1.converged): reasons.append("NOT CONVERGED (KKT)")
        if h0.active or h1.active: reasons.append("Active bound: chi-square reference not established")
        if not np.isfinite(lr) or lr < 0 or df <= 0: reasons.append("Invalid LR/df")
        p = np.nan  # Numerical R equivalence is not model x family x design certification.
        reasons.append('Inference WITHHELD: model x family x design not certified')
        rows.append(dict(Contrast="Omnibus" if len(d["scope"]) == len(names) and len(names) > 2 else "Pairwise", Groups=" | ".join(d["scope"]),
                         Family="Location", Item=d["item"], LR=lr, df=df, p_uncertified=p, LogLik_H1=h1.log_likelihood, LogLik_H0=h0.log_likelihood,
                         Params_H1=h1.n_parameters, Params_H0=h0.n_parameters, KKT_H1=h1.kkt_per_person, KKT_H0=h0.kkt_per_person,
                         Converged=bool(h0.converged and h1.converged), Decision="WITHHELD", Reason="; ".join(reasons) or "Hessian/SE regularity not independently validated"))
    table = pd.DataFrame(rows); table["Holm_uncertified"] = np.nan
    from core.joint_dif_inference import planned_holm
    table['Planned_family_size'] = 0
    for (contrast, _), idx in table.groupby(["Contrast", "Family"]).groups.items():
        planned = len(studied) * (len(names)*(len(names)-1)//2 if contrast == 'Pairwise' and len(names)>2 else 1)
        table.loc[idx, 'Planned_family_size'] = planned
        table.loc[idx, 'Holm_uncertified'] = planned_holm(table.loc[idx, 'p_uncertified'], planned)
    table["R_equivalence"] = status
    if withhold_unverified and status != "PASS": table[["p_uncertified", "Holm_uncertified"]] = np.nan
    fits = pd.DataFrame([dict(Groups=" | ".join(s), Free_locations=",".join(fr), LogLik=f.log_likelihood, Parameters=f.n_parameters,
                              KKT_per_person=f.kkt_per_person, Active_bounds=f.active, Converged=f.converged, Iterations=f.n_iterations)
                         for (s, fr), f in cache.items()])
    from core.python_mirt_dif import MODELS, joint_families
    support = pd.DataFrame([dict(Model=m, Families=", ".join(joint_families(m)) or "WITHHELD") for m in MODELS + ("RSM",)])
    meta = dict(Model="RSM", Engine="Dedicated multigroup RSM block (L-BFGS-B, GH61 normalised masses)", Status=JOINT_STATUS, Groups=names,
                Items=items, Anchors=anchors, Studied=studied, Category_labels=lab, Inference=False, n_quadpts=n_quadpts,
                Identification="Unit slopes; one global step vector across items and groups with tau_1=0; anchors shared; reference N(0,1)",
                Data_SHA256=fingerprint(data[items + [group]], ()), R_evidence_scope="Archived protocol fixture only (RECOVERY_PROTOCOL_V3); current fit not independently R-validated",
                Holm="Prespecified omnibus items / pairwise items x pairs; unavailable members do not shrink planned m",
                Limitations="NOT CERTIFIED. Dedicated RSM block: location DIF only; any contrast with an active bound is withheld. No inference, "
                            "size/power/anchor-robustness calibration, multigroup SE or global-optimum guarantee. Anchors assumed invariant; the first item must be an anchor.")
    table["R_evidence_scope"] = meta["R_evidence_scope"]
    return dict(metadata=meta, tables={"DIF": table, "Fits": fits, "Categories": freq, "Support": support}, fits=cache)
