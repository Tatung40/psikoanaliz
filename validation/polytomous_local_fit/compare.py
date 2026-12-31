"""Largest differences between the application and the R reference. Usage: PYTHONPATH=. python compare.py CASES REFERENCE [REPORT.json]"""
import json
import sys
from pathlib import Path

import numpy as np

from core import local_fit_models as models
from core import local_fit_polytomous as L
from core import local_fit_statistics as S


def array(v):
    return np.array([[np.nan if e in (None, "NA", "NaN") else e for e in row] for row in v] if isinstance(v[0], list)
                    else [np.nan if e in (None, "NA", "NaN") else e for e in v], float)


def gap(a, b, relative=False):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or (np.isnan(a) != np.isnan(b)).any():
        return np.inf
    d = abs(a - b) / (np.maximum(1., abs(b)) if relative else 1.)
    return float(np.nanmax(d)) if np.isfinite(d).any() else 0.


def compare(case, ref):
    model, K = case["model"], case["K"]
    x = array(case["data"])
    y, names, labels = L.prepare(x, model)
    curves = models.Curves(model, K)
    fit = models.fit(y, model, K)
    z, w = models.grid(fit["nodes"])
    P = curves.probabilities(fit["v"], z)
    rows = S.local_dependence(y, P, w, model != "NRM")
    J, up = len(K), np.triu_indices(len(K), 1)
    ld = {k: np.array([r[k] for r in rows]) for k in ("X2", "G2", "df", "p_X2", "V")}
    out, base = {}, array(ref["base"]["pairs"])
    out["base R: LD-X2"], out["base R: LD-G2"] = gap(ld["X2"], base[:, 2], True), gap(ld["G2"], base[:, 3], True)
    out["base R: LD df"], out["base R: LD p"] = gap(ld["df"], base[:, 4]), gap(ld["p_X2"], base[:, 5])
    out["base R: V"] = gap(abs(ld["V"]), base[:, 6])
    whole = np.isfinite(y).all(1)
    if model != "NRM":
        theta, expected = L.expected_scores(fit, y, "EAP")
        q = S.q3_matrix(y, expected)[0]
        out["base R: EAP"], out["base R: Q3"] = gap(theta, array(ref["base"]["eap"])), gap(q[up], array(ref["base"]["q3_eap"])[up])
        rowsw = np.array(ref["base"]["wle_rows"]) - 1
        out["base R: WLE"] = gap(L.expected_scores(fit, y, "WLE")[0][rowsw], array(ref["base"]["wle"]))
        sx = S.sx2(y[whole], P, w, K)
        out["base R: S-X2 expected"] = max(gap(r["expected"][1:-1], array(e)[1:-1]) for r, e in zip(sx, ref["base"]["expected"]))
    for source in ("fixed", "free"):
        m = ref[source]
        if "error" in m:
            out[f"{source}: error"] = m["error"]
            continue
        out[f"{source}: log-likelihood"] = float(m["loglik"] - fit["loglik"])
        lower = lambda v: array(v).T[up]
        out[f"{source}: LD-X2"], out[f"{source}: LD-G2"] = gap(ld["X2"], lower(m["LD"]), True), gap(ld["G2"], abs(lower(m["LDG2"])), True)
        out[f"{source}: LD df"], out[f"{source}: LD p"] = gap(ld["df"], lower(m["LD_df"])), gap(ld["p_X2"], array(m["LD_df"])[up])
        V = array(m["LD"])[up]
        out[f"{source}: V"] = gap(ld["V"], V) if model != "NRM" else gap(ld["V"], abs(V))
        if model == "NRM":
            continue
        out[f"{source}: EAP"], out[f"{source}: Q3"] = gap(theta, array(m["eap"])), gap(q[up], array(m["Q3"])[up])
        out[f"{source}: adjusted Q3"] = gap(S.adjusted(q)[0][up], S.adjusted(array(m["Q3"]))[0][up])
        if "sx2" not in m:
            continue
        r = m["sx2"]
        stat, df = array(r["stat"]), array(r["df"])
        shared = np.r_[0, np.ones(J - 1)] if model == "RSM" else np.zeros(J)     # R counts one parameter more: see README.md
        ours = {k: np.array([v[k] for v in sx], float) for k in ("stat", "df", "p", "rmsea")}
        out[f"{source}: S-X2 defined in one only"] = int((np.isfinite(ours["stat"]) != np.isfinite(stat)).sum())
        cells, equal, limit = 0., np.ones(J, bool), 0.
        for i, (own, O, E) in enumerate(zip(sx, r["O"], r["E"])):
            if own["groups"] is None or O is None or not isinstance(O[0], list):
                continue
            mine = [[(o, e) for o, e, _ in g] for g in own["groups"]]
            theirs = [[(o, e) for o, e in zip(p, q) if np.isfinite(e)] for p, q in zip(array(O), array(E))]
            equal[i] = [len(g) for g in mine] == [len(g) for g in theirs]
            if equal[i]:
                cells = max(cells, max(abs(p - q) for g, h in zip(mine, theirs) for c, e in zip(g, h) for p, q in zip(c, e)))
            else:                                                # how close to the limit is the cell that decided differently
                limit = max(limit, float(np.min(np.abs(np.r_[own["expected"].ravel(), [e for g in mine + theirs for _, e in g]] - S.MIN_EXPECTED))))
        out[f"{source}: S-X2 items pooled differently"] = int((~equal).sum())
        if not equal.all():
            out[f"{source}: distance of the deciding cell from the limit"] = limit
        both = np.isfinite(ours["stat"]) & np.isfinite(stat) & equal
        out[f"{source}: S-X2"], out[f"{source}: S-X2 df"] = gap(ours["stat"][both], stat[both], True), gap(ours["df"][both], (df + shared)[both])
        same = both & (shared == 0)
        out[f"{source}: S-X2 p"], out[f"{source}: RMSEA"] = gap(ours["p"][same], array(r["p"])[same]), gap(ours["rmsea"][same], array(r["rmsea"])[same])
        out[f"{source}: S-X2 cells"] = float(cells)
    return out


def main(cases, reference, report=None):
    worst, each = {}, {}
    for path in sorted(Path(cases).glob("*.json")):
        other = Path(reference) / path.name
        if not other.exists():
            print("no reference:", path.stem)
            continue
        case, ref = json.loads(path.read_text()), json.loads(other.read_text())
        each[path.stem] = result = compare(case, ref)
        for key, value in result.items():
            entry = worst.setdefault(case["model"], {}).setdefault(key, [0., ""])
            if isinstance(value, str) or abs(value) > abs(entry[0]) or not entry[1]:
                worst[case["model"]][key] = [value, path.stem]
    for model, rows in worst.items():
        print(model)
        for key, (value, where) in rows.items():
            print(f"  {key:38s} {value if isinstance(value, str) else format(value, '.3g'):>10}  {where}")
    if report:
        Path(report).write_text(json.dumps(dict(mirt=ref["mirt"], R=ref["R"], largest=worst, cases=each), indent=None, separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
