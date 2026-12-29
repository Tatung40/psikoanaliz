"""Test Bağlama ve Test Eşitleme.

Only R-referenced, scientifically compatible combinations are offered (validation/equating/CERTIFICATION.md).
Results are cached per session by a hash of every result-affecting input; nothing is shared across sessions.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from core.reproducible import recorded

from core import equating_inputs as inputs
from core import equating_ctt as C
from core import equating_irt as I
from core import equating_kernel as KE
from core.equating_scope import CTT_SCOPE, IRT_SCOPE, WITHHELD, scope_label

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "validation/equating/fixtures"
KEY = "_equating_results"
DESIGNS = {"Eşdeğer gruplar (EG)": "EG", "Tek grup (SG)": "SG", "Dengelenmiş tek grup (CB)": "CB", "Ortak test ile denk olmayan gruplar (NEAT)": "NEAT"}
TYPES_TR = {"mean": "Ortalama", "linear": "Doğrusal", "equipercentile": "Eşit yüzdelikli", "circle-arc": "Dairesel yay", "kernel": "Çekirdek (kernel)"}
METHODS_TR = {"tucker": "Tucker", "levine": "Levine (gözlenen puan)", "levine true": "Levine (gerçek puan)",
              "braun/holland": "Braun–Holland", "frequency estimation": "Frekans kestirimi",
              "chained": "Zincirleme", "nominal weights": "Nominal ağırlıklar",
              "NEAT_PSE": "Çekirdek: art-tabakalama (PSE)", "NEAT_CE": "Çekirdek: zincirleme (CE)"}
KERNELS_TR = {"gaussian": "Gauss", "logistic": "Lojistik", "uniform": "Tekdüze (uniform)"}
SIM_TR = {"mean-mean": "Çoklu Ortalama/Ortalama (IPF)", "mean-gmean": "Çoklu Ortalama/Geometrik ortalama",
          "irf": "Çoklu madde tepki fonksiyonu (IRF)", "trf": "Çoklu test tepki fonksiyonu (TRF)"}
FAMILIES = {"İki kategorili 3PL": ("dich", "3PL"), "İki kategorili 2PL": ("dich", "2PL"),
            "İki kategorili 1PL/Rasch (A=1)": ("dich", "1PL"), "GRM": ("poly", "GRM"), "GPCM": ("poly", "GPCM"),
            "PCM (A=1)": ("poly", "PCM"), "Karma format (3PL + GPCM)": ("mixed", "MIXED"),
            "NRM": ("nrm", "NRM"), "RSM": ("poly", "RSM"), "4PL": ("dich", "4PL")}
FAMILIES.update({v[1]: v for v in FAMILIES.values()})
LINK_TR = {"mean/mean": "Ortalama/Ortalama", "mean/sigma": "Ortalama/Sigma", "mean/gmean": "Ortalama/Geometrik ortalama",
           "haebara": "Haebara", "stocking-lord": "Stocking–Lord", "mean (A=1)": "Ortalama kaydırma (A=1)",
           "haebara (A=1)": "Haebara (A=1)", "stocking-lord (A=1)": "Stocking–Lord (A=1)"}
THETA = np.linspace(-4, 4, 41)
WEIGHTS = np.exp(-THETA ** 2 / 2) / np.exp(-THETA ** 2 / 2).sum()
NOTE = "SEE ve güven aralıkları yalnız sonuçta belirtilen yöntem, popülasyon ve örnekleme koşullarında geçerlidir."


def _hash(*parts):
    h = hashlib.sha256()
    for p in parts:
        payload = (p.to_csv(index=False).encode() if isinstance(p, pd.DataFrame)
                   else json.dumps(p, sort_keys=True, default=str).encode())
        h.update(len(payload).to_bytes(8,"big"))
        h.update(payload)
    return h.hexdigest()


def _cached(page, key, compute):
    """Session-local, one result per page; recomputed only when an input hash changes. Failures are never cached."""
    from core.reproducible import _ACTIVE, displayed
    store = st.session_state.get(KEY, {})
    if store.get(page, {}).get("key") != key:
        store.pop(page, None)
        recorder = _ACTIVE.get();start = len(recorder.keep) if recorder is not None else 0
        error_start = len(recorder.errors) if recorder is not None else 0
        result = compute()  # raises on refusal: nothing is stored
        produced = list(recorder.keep[start:]) if recorder is not None else []
        store = st.session_state.setdefault(KEY, {})
        store[page] = dict(key=key, result=result, bundle=None, producers=produced, producer_recorder=recorder,
                           recording_errors=list(recorder.errors[error_start:]) if recorder is not None else [])
    else:
        # Cached result shown on a rerun/navigation: link the recorded producer outputs again (no recomputation), so
        # the Akademik Word and script lifecycle survive exactly as for other cached pages.
        current = _ACTIVE.get(); source = store[page].get("producer_recorder")
        previous_others = current.others if current is not None else ()
        try:
            if current is not None and source is not None and source is not current:
                current.others = current.others + (source,)
            displayed(*store[page].get("producers", ()))
            if current is not None and source is None:
                current.errors.append("Cached calculation has no original producer recording; faithful replay is unavailable.")
            if current is not None:
                current.errors.extend(e for e in store[page].get("recording_errors", ()) if e not in current.errors)
        finally:
            if current is not None:
                current.others = previous_others
    return store[page]


def _figure(kind, result):
    from reports.equating_report import figure
    from ui.i18n import current
    return figure(kind, result, current())


def _exports(page, title, entry, kind, *, summary=None, notes=None, tabs=None):
    """Build the exact same files for downloads and the independent replay contracts."""
    from ui.i18n import current
    from reports import equating_report as report
    if entry["bundle"] is None or entry.get("locale") != current():
        result = entry["result"]
        entry["bundle"] = report.bundle(entry, title, summary or {}, notes or result["warnings"],
                                         tabs or report.tables(result, current()), _figure(kind, result), current())
        entry["locale"] = current()
    return entry["bundle"]


def kernel_compute(df, design, method, kernel, kx, ky, kv):
    if design == "EG":
        if not {"form", "score"} <= set(df.columns):
            raise ValueError("EG verisi 'form' (X/Y) ve 'score' sütunları gerektirir")
        fx, fy = C.freq(df.score[df.form == "X"], kx), C.freq(df.score[df.form == "Y"], ky)
        r = KE.kernel_equate("EG", kernel=kernel, r=fx / fx.sum(), s=fy / fy.sum(), N=fx.sum(), M=fy.sum())
    elif design == "SG":
        if not {"x", "y"} <= set(df.columns):
            raise ValueError("SG verisi aynı kişilere ait 'x' ve 'y' sütunları gerektirir")
        P = C.bifreq(df.x, df.y, kx, ky); r = KE.kernel_equate("SG", kernel=kernel, P=P / P.sum(), N=len(df))
    elif design == "CB":
        if not {"group", "x", "y"} <= set(df.columns):
            raise ValueError("CB verisi 'group' (1: X sonra Y, 2: Y sonra X), 'x' ve 'y' sütunları gerektirir")
        g1, g2 = df[df.group.astype(str) == "1"], df[df.group.astype(str) == "2"]
        A, B = C.bifreq(g1.x, g1.y, kx, ky), C.bifreq(g2.x, g2.y, kx, ky)
        r = KE.kernel_equate("CB", kernel=kernel, P12=A / A.sum(), P21=B / B.sum(), N=len(g1), M=len(g2))
    else:
        if not {"group", "total", "anchor"} <= set(df.columns):
            raise ValueError("NEAT verisi 'group' (P/Q), 'total' ve 'anchor' sütunları gerektirir")
        P, Q = df[df.group == "P"], df[df.group == "Q"]
        A, B = C.bifreq(P.total, P.anchor, kx, kv), C.bifreq(Q.total, Q.anchor, ky, kv)
        r = KE.kernel_equate(method, kernel=kernel, P=A / A.sum(), Q=B / B.sum(), N=len(P), M=len(Q))
    des = method if design == "NEAT" else design
    lbl = scope_label("kernel", des, kernel)
    htab = pd.DataFrame([dict(Bant=k, h=v) for k, v in r["h"].items()])
    tab = pd.DataFrame({"x_puanı": np.arange(len(r["eqYx"])), "y_eşdeğeri": r["eqYx"]})
    warnings = ["Çekirdek eşitlemede güven aralığı kapsaması doğrulanmadı; GA gösterilmez."]
    if design == "EG":
        from core.equating_kernel_uncertainty import kernel_eg_see
        try:
            tab["SEE (kernel, analitik EG)"] = kernel_eg_see(fx, fy, kernel=kernel, equating=r)
        except ValueError as exc:
            warnings.append(f"Analitik kernel SEE raporlanmadı: {exc}")
        warnings.append("SEE seçilen bant genişliğine koşulludur; bant seçimi belirsizliğini içermez.")
    elif kernel=="gaussian" and (design=="SG" or (design=="NEAT"and method=="NEAT_CE")):
        from core.equating_shared_uncertainty import joint_kernel_see
        try:
            countsP,countsQ=(P,None) if design=="SG" else(A,B)
            se=joint_kernel_see(des,countsP,countsQ,equating=r,kernel=kernel)
            tab["SEE (kernel, analitik SG/NEAT)"]=se["SEE"]
            warnings.append("SEE bant genişliğine koşulludur; GA kapsaması doğrulanmadı.")
        except ValueError as exc:warnings.append(f"Analitik SEE raporlanmadı: {exc}")
    else:
        warnings.append("Bu desende çekirdek SEE henüz doğrulanmadı; gösterilmez.")
    if "SEE (kernel, analitik SG/NEAT)" in tab:lbl=lbl.replace("SEE WITHHELD","SEE LIMITED / kayıtlı pozitif ortak frekans profili")
    return dict(meta={"Desen": des, "Tür": TYPES_TR["kernel"], "Çekirdek": KERNELS_TR[kernel], "Yöntem": METHODS_TR.get(method, "—"),
                      "Bant genişliği seçimi": "PEN1 (KPEN=0), Brent; kequate 1.6.4 kuralları", "Bilimsel durum": lbl},
                tables={"Puan dönüşüm tablosu": tab, "Bant genişlikleri": htab}, warnings=warnings)


@recorded
def neat_mean(tx, ty, method, w1, internal):
    """Mean equating with the slope rule of the EG and CB designs: the ratio of the score ranges (R equate).

    The chained method keeps slope 1, also as in R equate. Equal ranges leave the engine's result unchanged.
    """
    r = C.neat(tx, ty, "mean", method, w1=w1, internal=internal)
    if tx.shape[0] == ty.shape[0] or "synthetic" not in r:
        return r
    slope, mean = (ty.shape[0] - 1) / (tx.shape[0] - 1), r["synthetic"]
    return dict(r, yx=slope * (r["scale"] - mean["mean_x"]) + mean["mean_y"])


def ctt_compute(df, design, type_, method, w1, degree, kx, ky, kv, internal=True, kernel=None, ci_profile=None, independent_population=False, frequency_profile=False, frequency_population=False, frequency_seed=None, conditional_eg=False):
    inputs._scores(df, design)
    if type_ == "kernel":
        return kernel_compute(df, design, method, kernel or "gaussian", kx, ky, kv)
    warnings = []
    qualified_frequency=None
    if frequency_profile:
        if not(design=="SG"and type_ in("linear","equipercentile")and degree is None and kx==ky==7 and ci_profile is None):
            raise ValueError("Kayıtlı frekans GA yalnız ön düzgünleştirmesiz SG/0–7 puan kapsamındadır.")
        if not {"x", "y"} <= set(df.columns):
            raise ValueError("SG verisi aynı kişilere ait 'x' ve 'y' sütunları gerektirir")
        from core.frequency_qualified_intervals import compute
        qualified_frequency=compute(C.bifreq(df.x,df.y,kx,ky),type_,declared=frequency_population,seed=frequency_seed)
    if ci_profile is not None and not(design=="EG"and type_=="linear"and degree is None):
        raise ValueError("GA seçimi yalnız ön düzgünleştirmesiz bağımsız EG doğrusal yönteminde geçerli.")
    if design == "EG":
        if not {"form", "score"} <= set(df.columns):
            raise ValueError("EG verisi 'form' (X/Y) ve 'score' sütunları gerektirir")
        fx, fy = C.freq(df.score[df.form == "X"], kx), C.freq(df.score[df.form == "Y"], ky)
        if type_ == "mean" and kx != ky:
            warnings.append("Farklı puan aralıkları: ortalama eşitlemede eğim puan aralıkları oranıdır (R equate genel doğrusal kuralı).")
        r = C.equate_groups(fx, fy, type_, degree)
    elif design == "CB":
        if not {"group", "x", "y"} <= set(df.columns):
            raise ValueError("CB verisi 'group' (1: X sonra Y, 2: Y sonra X), 'x' ve 'y' sütunları gerektirir")
        g1, g2 = df[df.group.astype(str) == "1"], df[df.group.astype(str) == "2"]
        r = C.counterbalanced(C.bifreq(g1.x, g1.y, kx, ky), C.bifreq(g2.x, g2.y, kx, ky), type_)
        if type_ == "mean" and kx != ky:
            warnings.append("Farklı puan aralıkları: ortalama eşitlemede eğim puan aralıkları oranıdır.")
        warnings.append("CB: iki sıralamanın momentleri eşit ağırlıkla birleştirilir; sıralama etkisi varsayımı kullanıcıya aittir.")
    elif design == "SG":
        if not {"x", "y"} <= set(df.columns):
            raise ValueError("SG verisi aynı kişilere ait 'x' ve 'y' sütunları gerektirir")
        r = qualified_frequency["equating"] if qualified_frequency is not None else C.single_group(C.bifreq(df.x, df.y, kx, ky), type_, degree)
    else:
        if not {"group", "total", "anchor"} <= set(df.columns):
            raise ValueError("NEAT verisi 'group' (P/Q), 'total' ve 'anchor' sütunları gerektirir")
        P, Q = df[df.group == "P"], df[df.group == "Q"]
        tx, ty = C.bifreq(P.total, P.anchor, kx, kv), C.bifreq(Q.total, Q.anchor, ky, kv)
        if type_ == "mean":
            r = neat_mean(tx, ty, method, w1, internal)
            if kx != ky:
                warnings.append("Farklı puan aralıkları: zincirleme ortalama eşitlemede eğim 1'dir (R equate kuralı)." if method == "chained" else
                                "Farklı puan aralıkları: ortalama eşitlemede eğim puan aralıkları oranıdır (R equate genel doğrusal kuralı).")
        else:
            r = C.neat(tx, ty, type_, "levine" if method == "levine true" else method, w1=w1, lts=method == "levine true", internal=internal)
        warnings.append("NEAT: ortak test her iki grupta aynı yapıyı ölçmeli; yöntem varsayımları (ör. Tucker/Levine) farklıdır.")
    if degree:
        warnings.append("Loglinear ön düzgünleştirme: R equate ile sayısal fark glm yakınsama toleransı düzeyindedir (bkz. kapsam).")
    lbl = scope_label("ctt", design, type_, method, degree)
    tab = pd.DataFrame({"x_puanı": r["scale"], "y_eşdeğeri": r["yx"]})
    boot=None
    if degree is None and ((design=="SG"and type_ in("linear","equipercentile"))or(design=="EG"and type_=="equipercentile")):
        from core.equating_shared_uncertainty import bootstrap_frequency_see
        try:
            boot=qualified_frequency["bootstrap"] if qualified_frequency is not None else bootstrap_frequency_see(design,type_,xy=C.bifreq(df.x,df.y,kx,ky))if design=="SG"else bootstrap_frequency_see(design,type_,fx=fx,fy=fy)
            tab["SEE (bootstrap, 64)"]=boot["SEE"]
            warnings.append("Bootstrap SEE64 tekrara koşulludur; GA kapsaması doğrulanmadı.")
        except ValueError as exc:warnings.append(f"Bootstrap SEE raporlanmadı: {exc}")
    if design == "EG" and type_ == "linear" and degree is None:
        from core.equating_uncertainty import eg_linear_see
        try:
            tab["SEE (analitik, EG)"] = eg_linear_see(fx, fy)
        except ValueError as exc:
            warnings.append(f"Analitik SEE raporlanmadı: {exc}")
        warnings.append("SEE bağımsız eşdeğer gruplar için analitiktir; güven aralığı kapsaması doğrulanmadığından GA raporlanmaz.")
    if not any(str(column).startswith("SEE (") for column in tab.columns):
        warnings.append("Bu eşitleme profilinde SEE ve güven aralıkları doğrulanmadı; raporlanmaz (WITHHELD).")
    meta={"Desen": design, "Tür": TYPES_TR[type_], "Yöntem": METHODS_TR.get(method, "—"),"Sentetik ağırlık (P)": r.get("w1", "—"), "Bilimsel durum": lbl}
    if conditional_eg is True:
        if design!="EG" or type_!="linear" or degree is not None or ci_profile is not None:
            raise ValueError("Conditional EG linear intervals require independent groups, no smoothing and no population-certified interval selection.")
        se=np.asarray(tab.get("SEE (analitik, EG)",[]),float)
        point=tab["y_eşdeğeri"].to_numpy(float)
        if se.shape!=point.shape or not np.isfinite(se).all() or np.any(se<0) or not np.isfinite(point).all():
            raise ValueError("Matched analytical EG SEE unavailable.")
        note="Pointwise asymptotic 95% Wald intervals conditional on independent identically distributed sampling within equivalent populations, finite nonzero score variances and the unsmoothed linear delta-method SEE. Finite-sample coverage and simultaneous bands unverified."
        tab["%95 GA alt"]=point-1.96*se;tab["%95 GA üst"]=point+1.96*se
        tab["Method"]=note
        meta["Conditional_interval"]=note
        warnings=[w for w in warnings if w!="SEE bağımsız eşdeğer gruplar için analitiktir; güven aralığı kapsaması doğrulanmadığından GA raporlanmaz."]
        warnings.append(note)
    if ci_profile is not None:
        from core.equating_intervals import intervals
        ci=intervals(fx,fy,ci_profile,independent_population=independent_population)
        tab["%95 GA alt"]=ci["lower"];tab["%95 GA üst"]=ci["upper"];meta.update(ci["metadata"])
        warnings=[w for w in warnings if w!="SEE bağımsız eşdeğer gruplar için analitiktir; güven aralığı kapsaması doğrulanmadığından GA raporlanmaz."]
        warnings.append(ci["metadata"]["GA_uyarı"]);warnings.append(ci["metadata"]["GA_kapsamı"])
    if qualified_frequency is not None:
        tab["%95 GA alt"]=qualified_frequency["lower"];tab["%95 GA üst"]=qualified_frequency["upper"]
        meta.update(qualified_frequency["metadata"])
        warnings=[w for w in warnings if w!="Bootstrap SEE64 tekrara koşulludur; GA kapsaması doğrulanmadı."]
        warnings.append(qualified_frequency["metadata"]["GA_uyarı"])
    if boot is not None:meta.update(SEE_durumu="AVAILABLE WITH LIMITED EVIDENCE",SEE_yöntemi=boot["uncertainty"],Bootstrap_seed=boot["seed"],Bootstrap_tekrar=boot["reps"],Bootstrap_frekans_sha256=boot["draw_sha256"],Bootstrap_RNG=boot["RNG"])
    return dict(meta=meta,tables={"Puan dönüşüm tablosu": tab},warnings=warnings,raw_bootstrap=boot)


def _item(model, p, item_id):
    """Item parameters enter the analysis through the public constructor, recorded like any producer call so that
    link/tcc/equate calls on them are faithfully replayable (no reimplementation; values unchanged)."""
    from core.reproducible import public_call
    return public_call("core.equating_irt", "Item", model, np.asarray(p, float), item_id)


def _to_base(item, A, B):
    """Recorded public Item.to_base (same computation) so transformed items stay replayable."""
    from core.reproducible import public_call
    return public_call("core.equating_irt", "Item.to_base", item, A, B)


def _forms(df, family):
    return inputs._forms(df, FAMILIES[family][1])


def _mixed_forms(dich, poly):
    d = inputs._forms(dich, "3PL", prefix="D:")
    g = inputs._forms(poly, "GPCM", prefix="G:")
    return {f: d[f] + g[f] for f in ("X", "Y")}


def _parameters(items, model):
    rows = []
    for i in items:
        name = model if model != "MIXED" else ("3PL" if i.model == "drm" else "GPCM")
        if i.model == "nrm":
            labels = [f"{k}{j+1}" for k in ("a", "c") for j in range(i.ncat)]
        elif i.model == "rsm":
            labels = ["a", "b", *[f"τ{j}" for j in range(1, i.ncat)]]
        elif i.model in ("drm", "4pl"):
            labels = ["a", "b", "c", "d"][:len(i.p)]
        else:
            labels = ["a", *[f"b{j}" for j in range(1, i.ncat)]]
        values = np.insert(i.p, 2, 0.) if i.model == "rsm" else i.p
        rows.append({"Madde":i.id, "Model":name, **dict(zip(labels, values, strict=True))})
    return pd.DataFrame(rows)


@recorded
def direct_compute(frames, family, equate, method, symmetric, conversion):
    """Record the data and the chosen estimand together, including transformations and conversions."""
    forms = _mixed_forms(*frames) if family == "MIXED" else _forms(frames[0], family)
    return irt_compute(forms, family, equate, method, .5, symmetric, conversion)


def irt_compute(forms, family, equate, method, w1, symmetric, conversion="both"):
    model = FAMILIES[family][1]
    if model == "NRM" and equate:
        raise ValueError("NRM için puan eşitleme reddedilir")
    if method not in inputs._methods(model) or conversion not in ("true", "observed", "both"):
        raise ValueError("Invalid method")
    ax, ay = I.anchors(forms["X"], forms["Y"])
    fit = I.selected_link(forms["X"], forms["Y"], method, THETA, WEIGHTS,
                          symmetric=symmetric, rasch=model in inputs.FIXED)
    A, B = fit["A"], fit["B"]
    X = [i.to_base(A, B) for i in forms["X"]]
    def difference(x, y):
        return np.max(np.abs(x.to_base(A,B).probs(THETA) - y.probs(THETA)))
    anchor = pd.DataFrame({"Madde":[i.id for i in ax], "Kategori":[i.ncat for i in ax],
                           "max |ΔP|":[difference(i,j) for i,j in zip(ax,ay)]})
    constants = {"A":[A], "B":[B]}
    if "criterion" in fit:
        constants["Q1 + Q2" if symmetric else "Q1"] = [fit["criterion"]]
    tables = {"Bağlama Sabitleri":pd.DataFrame(constants), "Ortak (Çapa) Maddeler":anchor,
              "X · Özgün madde parametreleri":_parameters(forms["X"],model),
              "Y · Özgün madde parametreleri":_parameters(forms["Y"],model),
              "X · Y ölçeğinde madde parametreleri":_parameters(X,model)}
    warnings = []
    if model == "NRM":
        # Nominal categories have no score order. Report the matched category curves.
        rows = []
        for a,y in zip(ax,ay):
            px,py = a.to_base(A,B).probs(THETA), y.probs(THETA)
            for k in range(a.ncat):
                rows.append(pd.DataFrame({"Madde":a.id,"Kategori":k+1,"theta":THETA,
                                          "P(X → Y)":px[:,k],"P(Y)":py[:,k]}))
        tables["Kategori olasılıkları"] = pd.concat(rows,ignore_index=True)
        warnings.append("NRM: kategori sırası iki formda aynı olmalıdır. Az sayıda ortak maddeyle ölçek kararsız olabilir.")
    else:
        tables["Test karakteristik eğrileri"] = pd.DataFrame({"theta":THETA,
            "X (önce)":I.tcc(forms["X"],THETA), "X (Y ölçeğinde)":I.tcc(X,THETA), "Y":I.tcc(forms["Y"],THETA)})
    if model in inputs.FIXED:
        warnings.append("A = 1 sabittir. Yalnızca B kestirilir.")
    label = scope_label("equate" if equate else "link", family, method, symmetric)
    if model in ("4PL","RSM"):
        label = "LIMITED EVIDENCE — independent base R, fixed item parameters, no inference"
    meta = {"Model ailesi":model,"Yöntem":LINK_TR[method],"A":A,"B":B,"D":1.7 if model!="NRM" else 1.,
            "Ölçüt":("Q1 + Q2" if symmetric else "Q1") if "criterion" in fit else "Moment",
            "Bilimsel durum":label}
    if equate and conversion in ("true","both"):
        t = I.true_score(X, forms["Y"])
        keep = np.isfinite(t["y_equivalent"])
        if model == "4PL":
            warnings.append("4PL: yalnızca X eğrisinin açık değer aralığındaki tam puanlar dönüştürülür.")
        elif not keep.all():
            raise ValueError("Nonfinite score")
        elif model in ("3PL","MIXED"):
            warnings.append("Alt asimptota kadar oransal uç değer kuralı uygulanır. Bu satırlarda sonlu θ yoktur.")
        if keep.any():
            tables["Gerçek puan eşitleme"] = pd.DataFrame({"x_puanı":t["score"][keep],
                "theta":t["theta"][keep],"y_eşdeğeri":t["y_equivalent"][keep]})
        elif conversion == "true":
            raise ValueError("No attainable integer true score")
        else:
            warnings.append("Sonlu θ ile ulaşılabilen tam gerçek puan yoktur.")
    if equate and conversion in ("observed","both"):
        o = I.observed_score(X, forms["Y"], (THETA, WEIGHTS), (THETA, WEIGHTS), w1=w1)
        tables["Gözlenen puan eşitleme"] = pd.DataFrame({"x_puanı":o["score"],"y_eşdeğeri":o["y_equivalent"],"f(x)":o["fx"]})
        tables["Y puan dağılımı"] = pd.DataFrame({"y":np.arange(len(o["gy"])), "g(y)":o["gy"]})
        warnings.append("İki form için Y ölçeğinde aynı dağılım kullanılır. Sürekleştirilmiş eşdeğerler puan sınırına kırpılmaz.")
        meta["Sentetik ağırlık"] = w1
    return dict(meta=meta,tables=tables,warnings=warnings)


@recorded
def poly_chain_compute(df, family):
    model = FAMILIES[family][1]
    if not {"form", "item", "ncat", "a"} <= set(df.columns):
        raise ValueError("Parametre tablosu 'form', 'item', 'ncat', 'a', 'b1..' sütunları gerektirir")
    if set(df.form) != {"X","Y","Z"}:
        raise ValueError("Zincir eşitleme üç form gerektirir")
    forms = inputs._forms(df, model, "XYZ")
    yx = I.selected_link(forms["Y"], forms["X"], "stocking-lord", THETA, WEIGHTS)
    zy = I.selected_link(forms["Z"], forms["Y"], "stocking-lord", THETA, WEIGHTS)
    zx = I.compose(zy, yx)
    on_x = dict(X=forms["X"], Y=[_to_base(i, yx["A"], yx["B"]) for i in forms["Y"]], Z=[_to_base(i, zx["A"], zx["B"]) for i in forms["Z"]])
    tse = {f: I.true_score(on_x["X"], on_x[f]) for f in "YZ"}
    ose = {f: I.observed_score(on_x["X"], on_x[f], (THETA, WEIGHTS), (THETA, WEIGHTS), w1=.5) for f in "YZ"}
    const = pd.DataFrame([dict(Bağlantı="Y→X (doğrudan)", A=yx["A"], B=yx["B"]), dict(Bağlantı="Z→Y (doğrudan)", A=zy["A"], B=zy["B"]),
                          dict(Bağlantı="Z→Y→X (zincir bileşimi)", A=zx["A"], B=zx["B"])])
    cats = pd.DataFrame([dict(Form=f, Madde=len(forms[f]), En_yüksek_puan=sum(i.ncat - 1 for i in forms[f])) for f in forms])
    lbl = scope_label("chain", family)
    return dict(meta={"Model ailesi": family, "Bağlama": "Stocking–Lord (Q1), ardışık çok gruplu (plink)", "Temel form": "X",
                      "Zincir": "Z→Y→X", "D": 1.7, "Bilimsel durum": lbl},
                tables={"Zincir bağlama sabitleri": const, "Form yapısı": cats,
                        "Gerçek puan eşitleme": pd.DataFrame({"x_puanı": tse["Y"]["score"], "theta": tse["Y"]["theta"],
                                                              "y_eşdeğeri": tse["Y"]["y_equivalent"], "z_eşdeğeri": tse["Z"]["y_equivalent"]}),
                        "Gözlenen puan eşitleme": pd.DataFrame({"x_puanı": ose["Y"]["score"], "y_eşdeğeri": ose["Y"]["y_equivalent"],
                                                                "z_eşdeğeri": ose["Z"]["y_equivalent"], "f(x)": ose["Y"]["fx"]})},
                warnings=["Zincir: Z, Y üzerinden X ölçeğine bileşik dönüşümle taşınır (A_ZX = A_YX·A_ZY, B_ZX = A_YX·B_ZY + B_YX); hata zincir boyunca birikir.",
                          "Gözlenen puan eşitlemede en düşük puan Kolen–Brennan sürekleştirmesini izler (plink 0'a sabitler). Çok kategorili bisektör, SE ve GA WITHHELD."])


@recorded
def network_compute(df, family, method, start, end, via):
    model = FAMILIES[family][1]; rasch = model == "1PL"
    names, forms = _multi_forms(df, model)
    if len(names) < 3:
        raise ValueError("Çoklu form ağı en az üç form gerektirir")
    direct = I.network(forms, method, THETA, WEIGHTS, rasch=rasch)
    reached = {start}
    for _ in names:
        reached.update(j for i,j in direct if i in reached)
    if set(names) != reached:
        raise ValueError("Disconnected anchor network")
    path = [start] + ([via] if via else []) + [end]
    if len(set(path)) != len(path):
        raise ValueError("Geçersiz yol: formlar tekrarlanamaz")
    ch = I.chain(direct, path); back = I.chain(direct, path[::-1]); bis = I.bisector(direct, start, end)
    lbl = scope_label("network", family, method, False)
    rows = [dict(Bağlantı=f"{a}→{b}", A=v["A"], B=v["B"], Tür="doğrudan") for (a, b), v in sorted(direct.items())]
    rows += [dict(Bağlantı="→".join(path), A=ch["A"], B=ch["B"], Tür="zincir"),
             dict(Bağlantı="→".join(path[::-1]), A=back["A"], B=back["B"], Tür="ters zincir"),
             dict(Bağlantı=f"{start}→{end}", A=bis["A"], B=bis["B"], Tür="ağırlıksız bisektör (" + ", ".join(bis["paths"]) + ")")]
    inv = I.inverse(ch); roundtrip = I.compose(ch, back)
    return dict(meta={"Model ailesi": family, "Yöntem": LINK_TR[method], "Yol": "→".join(path), "Bilimsel durum": lbl},
                tables={"Bağlama ağı": pd.DataFrame(rows),
                        "Ters dönüşüm ve yön bağımlılığı": pd.DataFrame([dict(Gösterge="Zincirin matematiksel tersi", A=inv["A"], B=inv["B"]),
                                                                       dict(Gösterge="İleri∘ters zincir (1, 0 değilse yön bağımlı)", A=roundtrip["A"], B=roundtrip["B"])])},
                warnings=["Zincir bağlama hatayı biriktirir ve tek yönlü ölçütlerle yön bağımlıdır (ileri∘ters ≠ özdeşlik); bisektör yol ortalamasıdır. Ağırlıklı bisektör ve SE WITHHELD."])


def _multi_forms(df, model):
    forms = inputs._forms(df, model, None)
    return list(forms), forms


@recorded
def simultaneous_compute(df, family, method, base):
    model = FAMILIES[family][1]
    if not {"form", "item", "b"} <= set(df.columns):
        raise ValueError("Parametre tablosu 'form', 'item', 'a', 'b', 'c' sütunları gerektirir")
    names, forms = _multi_forms(df, model)
    if base not in names:
        raise ValueError("Referans form tabloda yok")
    r = I.simultaneous([forms[f] for f in names], names.index(base), method, rasch=model == "1PL")
    lbl = scope_label("simultaneous", family, method)
    tab = pd.DataFrame([dict(Form=f, Dönüşüm=f"{f}→{base}", A=r["A"][i], B=r["B"][i], Referans="evet" if f == base else "")
                        for i, f in enumerate(names)])
    common = pd.DataFrame([dict(Madde=k, Formlar=", ".join(f for f in names if k in {i.id for i in forms[f]}))
                           for k in sorted({i.id for f in names for i in forms[f]})])
    common = common[common.Madde.map(lambda k: sum(any(i.id == k for i in items) for items in forms.values()) >= 2)]
    meta = {"Model ailesi": family, "Yöntem": SIM_TR[method], "Referans (temel) form": base, "Bağlama türü": "eşzamanlı (tüm formlar birlikte)",
            "Ortak madde sayısı (≥2 form)": int(r["n_common"]), "Amaç fonksiyonu": r["objective"] if r["objective"] is not None else "— (moment yöntemi)",
            "Bilimsel durum": lbl}
    warnings = ["Eşzamanlı bağlama tüm formları tek bir en küçük kareler/amaç fonksiyonu ile ortak ölçeğe taşır; ikili ağ (doğrudan/zincir/bisektör) "
                "sonuçlarından farklıdır. θ_temel = A·θ_form + B. Olabilirlik tabanlı yöntem (lik) madde parametre kovaryansı gerektirir: WITHHELD. SE WITHHELD."]
    if lbl.startswith("LIMITED"):
        warnings.append("1PL için IRF/TRF: R equateMultiple nlminb bu fixture'da yakınsamadı; Python daha düşük amaç değerine ulaştı. Sertifikasız (LIMITED EVIDENCE).")
    return dict(meta=meta, tables={"Bağlama ağı": tab, "Ortak maddeler": common.reset_index(drop=True)}, warnings=warnings)


def render(page):
    # UI dependencies stay outside the numerical replay module.
    from ui.equating_screen import render_page
    render_page(page)


def _numeric_packet(packet):
    """Explicit uploaded numerical fields, not an invented producer or opaque serializer."""
    result=dict(packet)
    for field in("center","covariance"):result[field]=np.asarray(packet[field],dtype=float)
    return result
