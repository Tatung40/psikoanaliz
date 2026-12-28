"""Expected item information of GRM, PCM, GPCM and NRM without a probability cut-off. Items known.

Python mirt 1.2.0 drops every category with probability <= 1e-10 from sum_k P_k (d log P_k / d theta)^2. Where one category has almost all
the probability, the whole information comes from the dropped ones, so the library value can be wrong by orders of magnitude.
Both forms below add nonnegative terms only, so no digits are lost by cancellation:
  PCM, GPCM, NRM: I = Var(a_X) = sum_{c<d} P_c P_d (a_c - a_d)^2;
  GRM: by E[(d log P)^2] = -E[d^2 log P], I = a^2 sum_k P_k (w_k + w_{k+1}), w_k = F_k (1 - F_k), F_k = logistic(a (theta - b_k)),
       w at the two infinite thresholds is 0.
Library values that agree with these forms within TOLERANCE stay bit for bit; the others are replaced."""
import numpy as np
from scipy.special import expit, logsumexp

TOLERANCE = 1e-10          # relative. Rounding in the library stays below 2e-11; a dropped category costs more than this where it matters


def item_information(model, slopes, places, categories, theta):
    """Information (nodes, items). slopes and places are a and b, or the category slopes and intercepts for NRM."""
    t = np.asarray(theta, float).ravel(); C = np.asarray(categories, int); out = np.empty((len(t), len(C))); one, nil = np.ones((len(t), 1)), np.zeros((len(t), 1))
    for j, c in enumerate(C):
        if model == "GRM":
            a = float(slopes[j]); b = np.asarray(places[j], float)[:c - 1]; z = a * (t[:, None] - b); gap = a * np.diff(b)
            if not (a > 0 and np.isfinite(b).all() and (gap > 0).all()):
                raise ValueError("Pozitif eğim ve artan eşikler gerekli.")
            F, Q = np.c_[one, expit(z), nil], np.c_[nil, expit(-z), one]
            P = F[:, :-1] * Q[:, 1:]; P[:, 1:-1] *= -np.expm1(-gap); w = F * Q
            out[:, j] = a * a * (P * (w[:, :-1] + w[:, 1:])).sum(1)
        else:
            if model == "NRM":
                a, z = np.asarray(slopes[j], float)[:c], np.outer(t, slopes[j][:c]) + places[j][:c]
            elif model in ("PCM", "GPCM"):
                a = float(slopes[j]) * np.arange(c); z = np.c_[nil, np.cumsum(float(slopes[j]) * (t[:, None] - np.asarray(places[j], float)[:c - 1]), 1)]
            else:
                raise ValueError("Bu model için kesin bilgi yok.")
            p = np.exp(z - logsumexp(z, axis=1, keepdims=True)); u, v = np.triu_indices(c, 1); out[:, j] = (p[:, u] * p[:, v]) @ (a[u] - a[v]) ** 2
    return out


def of_model(model, name, theta):
    """item_information at the parameters of a fitted library model."""
    p = model.parameters; C = np.asarray(model._n_categories, int)
    if name == "NRM":
        return item_information(name, np.asarray(p["slopes"], float), np.asarray(p["intercepts"], float), C, theta)
    a = np.ones(len(C)) if name == "PCM" else np.asarray(p["discrimination"], float).ravel()
    return item_information(name, a, np.asarray(p["thresholds" if name == "GRM" else "steps"], float), C, theta)


def information(model, name, theta):
    """Item information (nodes, items) of the library, replaced where it is farther than TOLERANCE from the exact value."""
    t = np.asarray(theta, float).ravel(); exact = of_model(model, name, t)
    library = np.column_stack([np.asarray(model.information(t[:, None], item_idx=j), float).ravel() for j in range(exact.shape[1])])
    return np.where(abs(library - exact) <= TOLERANCE * exact, library, exact)


def matrices(engine, theta, items):
    """Fisher matrices (nodes, items, q, q) of a GRM or NRM with several factors by the forms above."""
    p = engine.parameters; t = np.asarray(theta, float); out = np.empty((len(t), items, t.shape[1], t.shape[1]))
    for j, c in enumerate(engine._n_categories):
        if "slopes" in p:
            a, b = np.asarray(p["slopes"][j], float)[:c], np.asarray(p["intercepts"][j], float)[:c]; z = t @ a.T + b
            P = np.exp(z - logsumexp(z, axis=1, keepdims=True)); u, v = np.triu_indices(c, 1); d = a[u] - a[v]; out[:, j] = np.einsum("nm,mr,ms->nrs", P[:, u] * P[:, v], d, d)
        else:                                                                                                     # logit = a't - (sum a) b_k
            a, b = np.asarray(p["discrimination"][j], float), np.asarray(p["thresholds"][j], float)
            out[:, j] = item_information("GRM", [1.], [a.sum() * b], [c], t @ a)[:, 0, None, None] * np.outer(a, a)
    return out


def surfaces(outcome, tables):
    """The information tables of a multidimensional GRM or NRM report, same nodes, layout and stability rule as core.irt_multidim.surface_tables.
    A library matrix within TOLERANCE of the exact one, relative to its trace, stays bit for bit; so do the total and SEM of a node without
    a replaced matrix."""
    from core.irt_mirt_diagnostics import _directions
    q = outcome["pattern"].shape[1]; nodes = tables["SEM"][["Theta1", "Theta2"]].to_numpy(float); theta = np.zeros((len(nodes), q)); theta[:, :2] = nodes
    exact = matrices(outcome["fit"].model, theta, outcome["coded"].shape[1]); library = tables["IIF"]["Information"].to_numpy(float).reshape(exact.shape)
    wrong = ~(abs(library - exact).max((2, 3)) <= TOLERANCE * np.trace(exact, axis1=2, axis2=3)); node = wrong.any(1)
    if not node.any():
        return {}
    M = np.where(wrong[:, :, None, None], exact, library); new = {k: tables[k].copy() for k in ("IIF", "TIF", "SEM")}; new["IIF"]["Information"] = M.ravel()
    total = tables["TIF"]["Information"].to_numpy(float).reshape(len(nodes), q, q).copy(); total[node] = M[node].sum(1); new["TIF"]["Information"] = total.ravel()
    eig = np.linalg.eigvalsh(total[node]); stable = eig[:, 0] > np.sqrt(np.finfo(float).eps) * np.maximum(eig[:, -1], 1)
    sem = np.full((len(stable), q), np.nan); sem[stable] = np.sqrt(np.diagonal(np.linalg.solve(total[node][stable], np.eye(q)[None]), axis1=1, axis2=2))
    new["SEM"].loc[node, "Stable"] = stable; new["SEM"].loc[node, [f"Joint_Fisher_SEM_F{j+1}" for j in range(q)]] = sem
    for name, source, by_item in (("Directional_IIF", "IIF", True), ("Directional_TIF", "TIF", False)):
        if name in tables: new[name] = _directions(new[source], q, by_item)
    return new
