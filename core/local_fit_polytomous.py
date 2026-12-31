# SPDX-License-Identifier: GPL-3.0-or-later
"""Local dependence and item fit for GRM, PCM, GPCM, RSM and NRM, and LD-X2 / LD-G2 for the binary models.

core.local_fit_models calibrates, core.local_fit_statistics defines the statistics. This module prepares the responses, decides
which statistic a model and a data set allow, and builds the tables. A statistic that is not available leaves a reason and
does not stop the others:
  Q3     ordered categories (GRM, PCM, GPCM, RSM); missing responses allowed
  LD     all models; missing responses allowed
  S-X2   ordered categories; complete responses, or the persons with complete responses when the user asks for it
P-values use the published chi-square reference distributions, except S-X2 for the PCM and the RSM: with jointly estimated
parameters no whole-number df is right (core.local_fit_sx2_reference), and p comes from a conditional test that is valid for
every sample size (core.local_fit_sx2_conditional), within the range of its validation. Its random numbers come from a new seed
for every analysis, which is stored with the result. These p-values test the model for the whole table. They get no FDR
correction: when one item deviates the hypotheses of the others are false as well, and their dependence is not of a kind for
which the Benjamini-Hochberg procedure is proven. On request the test without every item in turn gives a p for the single item.
The other p-values are approximate. No decision is derived from any of them. An LD p-value is given only when the expected
frequencies meet the rule of Cochran (1954): none below 1 and at most 20 % below 5.
"""
import numpy as np
import pandas as pd

from core import local_fit_models as models
from core import local_fit_statistics as S
from core import local_fit_sx2_conditional as conditional
from core.local_fit_sx2_reference import MODELS as RASCH, Reference

MODELS, ORDERED = models.MODELS, models.ORDERED
PERSON_METHODS = ("EAP", "WLE")
MAX_BOOTSTRAP = 200
SEVERAL = .05                              # no p for single items when "at most one item deviates" is rejected at this level
NO_Q3 = "Q3 kategori puanlarına dayanır; sırasız kategorilerde tanımlı değildir."
NO_SX2 = "S-X² toplam puana dayanır; sırasız kategorilerde toplam puan, kategorilere verilen kodlara göre değişir."
MISSING = "S-X² eksiksiz yanıt gerektirir: toplam puan, bütün maddeleri yanıtlayan kişiler için karşılaştırılabilir."


# ------------------------------------------------------------------ responses
def prepare(data, model):
    """Codes 0..K_i - 1 with NaN for missing responses, and the category labels of every item."""
    if model not in MODELS:
        raise ValueError("Geçersiz model.")
    frame = pd.DataFrame(data)
    names = [str(c) for c in frame.columns]
    if len(set(names)) != len(names) or len(names) < 3:
        raise ValueError("En az üç madde ve benzersiz madde adları gerekir.")
    x, labels, empty = np.full(frame.shape, np.nan), [], []
    if model == "NRM":
        for j, name in enumerate(names):
            column = frame.iloc[:, j]
            numeric = pd.to_numeric(column, errors="coerce")
            if pd.api.types.is_numeric_dtype(column) and (numeric.dropna() == numeric.dropna().round()).all():
                column = numeric.astype("Int64")
            text = column.astype("string").str.strip().str.upper()
            text = text.where(text != "")
            found = sorted(text.dropna().unique(), key=lambda v: (0, float(v), "") if v.lstrip("-").isdigit() else (1, 0., v))
            labels.append(found)
            x[:, j] = text.map({v: float(k) for k, v in enumerate(found)}).astype("Float64").to_numpy(float, na_value=np.nan)
    else:
        numeric = frame.apply(pd.to_numeric, errors="coerce")
        x = numeric.to_numpy(float, na_value=np.nan)
        if (np.isnan(x) & frame.notna().to_numpy()).any() or np.isinf(x).any() or (x[np.isfinite(x)] % 1 != 0).any():
            raise ValueError("Sıralı modeller tam sayı kategori puanları gerektirir. Harfle kodlanmış yanıtlar için NRM seçin.")
        origin = np.nanmin(x) if np.isfinite(x).any() else 0.
        if origin not in (0., 1.):
            raise ValueError("Kategori puanları 0 veya 1'den başlamalıdır.")
        x = x - origin
        for j, name in enumerate(names):
            top = int(np.nanmax(x[:, j])) if np.isfinite(x[:, j]).any() else 0
            labels.append([str(int(k + origin)) for k in range(top + 1)])
            if top < models.MAX_CATEGORIES:
                empty += [f"{name} = {labels[j][k]}" for k in range(top + 1) if not (x[:, j] == k).any()]
    K = [len(v) for v in labels]
    if max(K) > models.MAX_CATEGORIES:
        raise ValueError("Bir maddede en çok 20 kategori olabilir.")
    constant = [n for n, c in zip(names, x.T) if len(np.unique(c[np.isfinite(c)])) < 2]
    if constant:
        raise ValueError("Yanıt değişkenliği olmayan maddeler: " + ", ".join(constant))
    if empty:
        raise ValueError(f"Hiç seçilmeyen kategoriler var: {', '.join(empty[:10])}. Bu kategorileri komşu kategoriyle birleştirin.")
    if model == "RSM" and (len(set(K)) > 1 or K[0] < 3):
        raise ValueError("RSM'de bütün maddeler aynı basamakları paylaşır: kategori sayıları eşit ve en az üç olmalıdır.")
    if np.isfinite(x).any(1).sum() < 30:
        raise ValueError("En az 30 kişinin yanıtı gerekir.")
    return x, names, labels


def parameter_table(fit, names, labels):
    """Item parameters in the usual metric: thresholds or steps b, or the category slopes and intercepts of the NRM."""
    curves, rows = fit["curves"], []
    s, d = curves.lines(fit["v"])
    for j, name in enumerate(names):
        at = slice(curves.first[j], curves.first[j] + curves.K[j])
        slope, line = s[at], d[at]
        if fit["model"] == "NRM":
            rows += [{"Madde": name, "Kategori": labels[j][k], "a": slope[k], "c": line[k]} for k in range(curves.K[j])]
            continue
        row = {"Madde": name, "a": slope[1] if fit["model"] in ("GRM", "GPCM") else 1.}
        b = -line[1:] / slope[1] if fit["model"] == "GRM" else -np.diff(line) / (slope[1] if fit["model"] == "GPCM" else 1.)
        row.update({f"b{k + 1}": v for k, v in enumerate(b)})
        rows.append(row)
    table = pd.DataFrame(rows)
    return table if fit["model"] in ("GRM", "GPCM", "NRM") else table.drop(columns="a")


# ------------------------------------------------------------------ diagnostics
def expected_scores(fit, x, method="EAP"):
    """Person estimates in the metric of z and the expected score of every item at them."""
    curves, v = fit["curves"], fit["v"]
    if method == "EAP":
        z, w = models.grid(fit["nodes"])
        theta = S.eap(x, curves.probabilities(v, z), z, w)
    elif method == "WLE":
        theta = S.wle(x, lambda t: curves.derivatives(v, t))
    else:
        raise ValueError("Kişi kestirimi WLE veya EAP olmalıdır.")
    known = np.isfinite(theta)
    out = np.full(x.shape, np.nan)
    out[known] = np.column_stack([p @ np.arange(p.shape[1]) for p in curves.probabilities(v, theta[known])])
    return theta, out


def _pairs(names, **columns):
    upper = np.triu_indices(len(names), 1)
    return pd.DataFrame({"Madde 1": [names[i] for i in upper[0]], "Madde 2": [names[j] for j in upper[1]],
                         **{k: v[upper] for k, v in columns.items()}})


def q3_table(fit, x, names, method="EAP", bootstrap=0, seed=2026):
    """Q3, adjusted Q3 and, on request, the parametric bootstrap distribution of the largest adjusted Q3."""
    theta, expected = expected_scores(fit, x, method)
    q, n = S.q3_matrix(x, expected)
    adjusted, mean = S.adjusted(q)
    if not np.isfinite(mean):
        raise S.Unavailable("Hiçbir madde çiftinde Q3 hesaplanamadı.")
    out = dict(q3=pd.DataFrame(q, names, names), adjusted=pd.DataFrame(adjusted, names, names), mean=mean,
               expected=-1. / (len(names) - 1), method=method, bootstrap=None,
               unscored=int((~np.isfinite(theta) & np.isfinite(x).any(1)).sum()),
               theta=theta * (np.exp(fit["v"][0]) if fit["model"] in ("PCM", "RSM") else 1.))
    table = _pairs(names, **{"Q3": q, "Düzeltilmiş Q3": adjusted, "Ortak yanıt": n})
    if bootstrap:
        rng, curves = np.random.default_rng(seed), fit["curves"]
        largest, every, failed = [], [], 0
        upper = np.triu_indices(len(names), 1)
        for _ in range(int(bootstrap)):
            try:
                y = simulate(fit, len(x), rng)
                y[~np.isfinite(x)] = np.nan
                if any(len(np.unique(c[np.isfinite(c)])) < k for c, k in zip(y.T, curves.K)):
                    raise ValueError                                  # a category without responses has no ML estimate
                again = models.fit(y, fit["model"], curves.K, start=fit["v"], full=False)
                values = S.adjusted(S.q3_matrix(y, expected_scores(again, y, method)[1])[0])[0][upper]
                largest.append(np.nanmax(values))
                every.append(values)
            except (ValueError, np.linalg.LinAlgError):
                failed += 1
        used, seen = len(largest), float(np.nanmax(adjusted[upper]))
        out["bootstrap"] = dict(replications=int(bootstrap), used=used, failed=failed, seed=int(seed), largest=seen,
                                critical=float(np.quantile(largest, .95)) if used else np.nan,
                                p=(1 + sum(v >= seen for v in largest)) / (used + 1) if used else np.nan)
        table["Bootstrap %95 (çift)"] = np.nanquantile(every, .95, axis=0) if used else np.nan
    out["pairs"] = table.sort_values("Düzeltilmiş Q3", ascending=False, na_position="last", ignore_index=True)
    return out


def simulate(fit, n, rng):
    """Responses of n persons with z ~ N(0, 1) from the calibrated model."""
    P = fit["curves"].probabilities(fit["v"], rng.normal(size=n))
    return np.column_stack([(rng.random(n)[:, None] > p.cumsum(1)[:, :-1]).sum(1) for p in P]).astype(float)


def ld_table(x, P, w, names, ordered=True):
    """LD-X2 and LD-G2 of every pair with df, V and approximate p-values under Cochran's rule."""
    from core.local_fit import bh_fdr
    rows = S.local_dependence(x, P, w, ordered)
    supported = np.array([r["min_expected"] >= 1 and r["low"] <= .2 for r in rows])
    p = {k: np.where(supported, [r[k] for r in rows], np.nan) for k in ("p_X2", "p_G2")}
    V = np.full((len(names), len(names)), np.nan)
    for r in rows:
        V[r["i"], r["j"]] = V[r["j"], r["i"]] = r["V"]
    table = pd.DataFrame({"Madde 1": [names[r["i"]] for r in rows], "Madde 2": [names[r["j"]] for r in rows],
                          "LD-X²": [r["X2"] for r in rows], "LD-G²": [r["G2"] for r in rows], "Serbestlik derecesi": [r["df"] for r in rows],
                          "p (LD-X²)": p["p_X2"], "p (LD-G²)": p["p_G2"], "p (LD-X², BH-FDR)": bh_fdr(p["p_X2"]),
                          "Cramér V": [r["V"] for r in rows], "Ortak yanıt": [r["n"] for r in rows],
                          "En küçük beklenen": [r["min_expected"] for r in rows]})
    order = table["Cramér V"].abs().sort_values(ascending=False, na_position="last").index
    return dict(pairs=table.loc[order].reset_index(drop=True), V=pd.DataFrame(V, names, names), ordered=ordered,
                withheld=int((~supported).sum()))


def _span(values):
    """Neighbouring labels as a range: 3-5, or a list when they are not neighbours."""
    values = sorted(values)
    return str(values[0]) if len(values) == 1 else f"{values[0]}–{values[-1]}"


def _sx2_items(records, names):
    from core.local_fit import bh_fdr
    p = np.array([r["p"] for r in records])
    return pd.DataFrame({"Madde": names, "S-X²": [r["stat"] for r in records], "Serbestlik derecesi": [r["df"] for r in records], "p": p,
                         "p (BH-FDR)": bh_fdr(p), "RMSEA": [r["rmsea"] for r in records]})


def _sx2_items_rasch(records, names, fit, x, seed, single):
    """PCM and RSM: S-X2, its mean under the model and the p-values of the conditional test. No df and no RMSEA: no whole-number
    df is right (validation/polytomous_local_fit/SX2_NULL_DISTRIBUTION.md, SX2_CONDITIONAL_TEST.md).
    p (model): the model holds for the whole table. p (madde), when single is set: this item follows the model."""
    whole, mean = np.isfinite(x).all(1), np.full(len(records), np.nan)
    try:
        reference = Reference(fit, records[0]["observed"].sum(1), x[~whole & np.isfinite(x).any(1)])
        for i, r in enumerate(records):
            if np.isfinite(r["stat"]):
                mean[i] = reference.weights(i, r["groups"]).sum()
    except S.Unavailable:
        mean[:] = np.nan
    table = pd.DataFrame({"Madde": names, "S-X²": [r["stat"] for r in records], "Beklenen S-X²": mean})
    model, K = fit["model"], fit["curves"].K
    out = dict(items=table, withheld=conditional.outside(x[whole], K, model), single=None)
    if out["withheld"] or not any(r["groups"] for r in records):
        return out
    seed = conditional.new_seed() if seed is None else int(seed)
    try:
        p, common, _ = conditional.test(x[whole], model, K, [r["groups"] for r in records], seed)
    except ValueError as error:
        out["withheld"] = str(error)
        return out
    table["p (model)"] = p
    out.update(seed=seed, tests=pd.DataFrame({"Sınanan varsayım": ["Model bütün maddeler için geçerlidir"], "p": [common]}))
    if single:
        out["single"] = conditional.outside_own(int(whole.sum()), len(names))
        if out["single"] is None:
            each, every = conditional.without(x[whole], model, K, seed)
            own, one = conditional.own(p, common, each, every)
            out["tests"].loc[1] = ["En çok bir madde modele uymaz", one]
            table["p (madde çıkarılınca model)"] = every
            if one > SEVERAL:
                table["p (madde)"] = own
            else:
                out["single"] = "Maddeye özgü p verilmedi: birden çok madde modele uymuyor ya da model bu test için uygun değil."
    return out


def sx2_table(fit, x, P, w, names, labels, seed=None, single=False):
    """S-X2 of every item for the persons with complete responses, and the pooled and unpooled frequencies.

    x: all responses of the calibration. seed, single: of the conditional test (PCM, RSM)."""
    whole = np.isfinite(x).all(1)
    if fit["model"] in RASCH:
        records = S.sx2(x[whole], P, w, [0] * len(names))
        head = _sx2_items_rasch(records, names, fit, x, seed, single)
    else:
        records = S.sx2(x[whole], P, w, [len(v) for v in labels])
        head = dict(items=_sx2_items(records, names), withheld=None)
    cells, scores = {}, {}
    origin = sum(int(v[0]) for v in labels)
    for name, r, own in zip(names, records, labels):
        O, E = r["observed"], r["expected"]
        n, code = O.sum(1), np.arange(O.shape[1])
        use = np.flatnonzero(n > 0)
        use = use[(use > 0) & (use < len(O) - 1)]
        scores[name] = pd.DataFrame({"Toplam puan": use + origin, "n": n[use].astype(int),
                                     "Gözlenen ortalama": O[use] @ code / n[use] + int(own[0]),
                                     "Beklenen ortalama": E[use] @ code / n[use] + int(own[0])})
        if r["groups"] is None:
            continue
        rows = []
        for group in r["groups"]:
            span = _span({s + origin for _, _, members in group for s, _ in members})
            for o, e, members in group:
                rows.append({"Toplam puan": span, "Kategori": _span({int(own[k]) for _, k in members}),
                             "Gözlenen": int(o), "Beklenen": e, "Standart artık": (o - e) / np.sqrt(e)})
        cells[name] = pd.DataFrame(rows)
    return dict(head, cells=cells, scores=scores, n=int(whole.sum()),
                reasons={name: r["reason"] for name, r in zip(names, records) if r["reason"]})


# ------------------------------------------------------------------ complete analyses
def run(data, model="GRM", person_method="EAP", bootstrap=0, seed=2026, complete_cases=False, sx2_seed=None, sx2_single=False):
    """Calibrate one model once and return every diagnostic the model and the responses allow.

    sx2_seed: seed of the conditional S-X2 test (PCM, RSM); None draws a new one. Give a stored seed only to repeat a stored
    analysis: a seed chosen after a look at p makes the test invalid. sx2_single: also p for single items (slower)."""
    if person_method not in PERSON_METHODS:
        raise ValueError("Kişi kestirimi WLE veya EAP olmalıdır.")
    if not (isinstance(bootstrap, (int, np.integer)) and 0 <= bootstrap <= MAX_BOOTSTRAP):
        raise ValueError(f"Bootstrap tekrar sayısı 0–{MAX_BOOTSTRAP} olmalıdır.")
    x, names, labels = prepare(data, model)
    if model in ORDERED and max(map(len, labels)) == 2:
        raise ValueError("Bütün maddeler iki kategorili; iki kategorili modellerden birini seçin.")
    fit = models.fit(x, model, [len(v) for v in labels])
    z, w = models.grid(fit["nodes"])
    P = fit["curves"].probabilities(fit["v"], z)
    ordered = model in ORDERED
    out = dict(model=model, n=fit["n"], complete=int(np.isfinite(x).all(1).sum()), names=names, labels=labels, items=parameter_table(fit, names, labels),
               latent_sd=float(np.exp(fit["v"][0])) if model in ("PCM", "RSM") else None,
               fit={k: fit[k] for k in ("loglik", "parameters", "nodes", "score", "condition")},
               v=fit["v"], q3=None, sx2=None, reasons={})
    out["ld"] = ld_table(x, P, w, names, ordered)
    if not ordered:
        out["reasons"].update(q3=NO_Q3, sx2=NO_SX2)
        return out
    try:
        out["q3"] = q3_table(fit, x, names, person_method, bootstrap, seed)
    except S.Unavailable as reason:
        out["reasons"]["q3"] = str(reason)
    whole = np.isfinite(x).all(1)
    if not whole.all() and not complete_cases:
        out["reasons"]["sx2"] = MISSING
        return out
    try:
        if whole.sum() < 30:
            raise S.Unavailable("S-X² için bütün maddeleri yanıtlayan en az 30 kişi gerekir.")
        out["sx2"] = sx2_table(fit, x, P, w, names, labels, sx2_seed, sx2_single)
    except S.Unavailable as reason:
        out["reasons"]["sx2"] = str(reason)
    return out


def probabilities(result):
    """Grid weights and category probabilities of a stored result; no new calibration."""
    curves = models.Curves(result["model"], [len(v) for v in result["labels"]])
    z, w = models.grid(result["fit"]["nodes"])
    return w, curves.probabilities(result["v"], z)


def binary_probabilities(items):
    """Grid weights and P(X = 0), P(X = 1) from the a, b, c, d table of a binary calibration with theta ~ N(0, 1)."""
    from scipy.special import expit
    z, w = models.grid(models.NODES[0])
    a, b, c, d = (items[k].to_numpy(float)[None, :] for k in "abcd")
    up = expit(a * (z[:, None] - b))
    p = c + (d - c) * up
    q = (1 - d) + (d - c) * expit(-a * (z[:, None] - b))
    return w, [np.column_stack(v) for v in zip(q.T, p.T)]


def binary_ld(data, items):
    """LD-X2 and LD-G2 for binary responses at the parameters of the existing calibration."""
    x = data.apply(pd.to_numeric, errors="coerce").to_numpy(float)
    w, P = binary_probabilities(items)
    return ld_table(x, P, w, [str(c) for c in data.columns])


def pair_cells(data, one, two, result=None, items=None):
    """Observed and expected frequency and standardized residual of every category pair of two items.

    result: a result of run(); items: the parameter table of a binary calibration. No new calibration.
    """
    if result is None:
        x = data.apply(pd.to_numeric, errors="coerce").to_numpy(float)
        names, labels = [str(c) for c in data.columns], [["0", "1"]] * data.shape[1]
        w, P = binary_probabilities(items)
    else:
        x, names, labels = prepare(data, result["model"])
        w, P = probabilities(result)
    i, j = names.index(one), names.index(two)
    O, E = S.pair_table(x, P, w, i, j)
    with np.errstate(divide="ignore", invalid="ignore"):
        residual = (O - E) / np.sqrt(E)
    a, b = np.indices(O.shape)
    return pd.DataFrame({one: np.array(labels[i], object)[a.ravel()], two: np.array(labels[j], object)[b.ravel()],
                         "Gözlenen": O.ravel().astype(int), "Beklenen": E.ravel(), "Standart artık": residual.ravel()})
