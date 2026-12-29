"""Explicit, session-local test linking and test equating workflows."""

import csv
import hashlib
import json
from itertools import combinations

import numpy as np
import pandas as pd
import streamlit as st

from core import equating_inputs as data
from reports import equating_report as report
from ui import equating_view as v
from ui.i18n import current, translate
from ui.presentation import UNCERTIFIED_LABEL, short_status

EXAMPLES = v.ROOT / "examples/equating"
CTT = "Test Eşitleme: KTK"
SCORE = "Test Eşitleme: MTK Puan Eşitleme"


def L(tr, en):
    return en if current() == "en" else tr


def _label(m):
    return {"1PL": "1PL / Rasch", "MIXED": "3PL + GPCM"}.get(m, m)


def _link(m):
    return L(
        v.LINK_TR[m],
        {
            "mean/mean": "Mean/Mean",
            "mean/sigma": "Mean/Sigma",
            "mean/gmean": "Mean/Geometric mean",
            "mean (A=1)": "Mean shift (A=1)",
        }.get(m, v.LINK_TR[m]),
    )


def _select(key, model):
    st.session_state[key] = model


def _family(equate):
    key = "eq_model_" + str(equate)
    active = st.session_state.get(key, "3PL")
    st.caption(L("Seçili model", "Selected model") + " · " + _label(active))
    groups = [
        (L("İki kategorili modeller", "Dichotomous models"), data.BINARY),
        (L("Çok kategorili modeller", "Polytomous models"), data.ORDINAL + (() if equate else ("NRM",))),
        (L("Karma model", "Mixed model"), ("MIXED",)),
    ]
    for heading, models in groups:
        with st.expander(heading, expanded=active in models):
            cols = st.columns(min(3, len(models)))
            for i, m in enumerate(models):
                cols[i % len(cols)].button(
                    _label(m),
                    key=key + "_" + m,
                    type="primary" if m == active else "secondary",
                    width="stretch",
                    on_click=_select,
                    args=(key, m),
                )
    return active


def _choice(tag):
    return st.radio(
        L("Veri kaynağı", "Data source"),
        ["upload", "example"],
        index=None,
        format_func=lambda k: L("Kendi verimi yükle", "Upload my own data")
        if k == "upload"
        else L("Örnek veri seti kullan", "Use an example dataset"),
        key="eq_source_" + tag,
        horizontal=True,
    )


def _example(name, model=None):
    if name in ("4PL.csv", "RSM.csv"):
        return (EXAMPLES / name).read_bytes()
    if name == "internal.csv":
        return (EXAMPLES / name).read_bytes()
    frame = pd.read_csv(v.FIX / name)
    if name in ("irt_dich.csv", "irt_multi.csv"):
        if model in ("1PL", "2PL"):
            frame["c"] = 0.0
        if model == "1PL":
            frame["a"] = 1.0
    if name in ("irt_poly.csv", "irt_grm3.csv", "irt_gpcm3.csv"):
        frame = frame.loc[frame.model == model].dropna(axis=1, how="all")
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")


def _source(choice, label, key, example, model=None):
    if choice == "example":
        name = (model + "_" if model and model not in ("4PL", "RSM") else "") + example
        raw = _example(example, model)
        st.download_button(
            L("Örnek CSV indir", "Download example CSV") + " · " + name,
            raw,
            name,
            "text/csv",
            key=key + "_tpl",
            on_click="ignore",
        )
    else:
        file = st.file_uploader(label, type=["csv"], key=key)
        if file is None:
            return None
        raw, name = file.getvalue(), file.name
    return data._csv(raw), name, hashlib.sha256(raw).hexdigest()


def _summary(choice, sources, **details):
    values = {
        L("Kaynak", "Source"): L("Örnek veri", "Example data") if choice == "example" else L("Yükleme", "Upload"),
        L("Dosya", "File"): " · ".join(s[1] for s in sources),
        **details,
    }
    return values


def _preview(values):
    with st.container(border=True):
        st.markdown("**" + L("Analiz ve veri özeti", "Analysis and data summary") + "**")
        for k, val in values.items():
            st.text(f"{k} · {val}")


def _run(page, button_key, action, summary, key, compute, kind, title, notes):
    _preview(summary)
    clicked = st.button(action, key=button_key, type="primary")
    cached = st.session_state.get(v.KEY, {}).get(page, {})
    if cached.get("key") != key and not clicked:
        return
    # Replace intent on a successful click only. Changing any input invalidates
    # both the numerical result and its downloads, even on a validation error.
    entry = v._cached(page, key, compute)
    r = entry["result"]
    if not r["tables"] or any(t.empty for t in r["tables"].values()):
        raise ValueError("Empty result")
    if kind == "equating":
        for tab in r["tables"].values():
            for col in ("y_eşdeğeri", "z_eşdeğeri"):
                if col in tab and not np.isfinite(tab[col]).all():
                    raise ValueError("Nonfinite conversion")
    scope = r["meta"]["Bilimsel durum"]
    if short_status(scope) or "LIMITED" in scope or scope.startswith("EXPERIMENTAL"):
        st.caption(UNCERTIFIED_LABEL)
    notes = list(notes)
    if "A" in r["meta"]:
        a, b = r["meta"]["A"], r["meta"]["B"]
        notes.insert(0, f"θ(Y) = {a:.8g} × θ(X) {b:+.8g}")
    for w in r["warnings"]:
        if "fixture" in w:
            notes.append(
                L(
                    "1PL IRF/TRF karşılaştırmasında R paketinin çözümü yakınsamadı. Bağımsız sabit eğimli hesapla uyum yalnızca sayısal kanıttır.",
                    "The R package did not converge in the 1PL IRF/TRF comparison. Agreement with a separate fixed-slope check is numerical evidence only.",
                )
            )
        elif w.startswith("Eşzamanlı") or w.startswith("Zincir bağlama"):
            continue  # method-specific direction and uncertainty are stated by the network selector
        elif w.startswith("Zincir:"):
            continue
        elif w.startswith("Gözlenen puan eşitlemede"):
            notes.append(
                L(
                    "Sürekleştirilmiş eşdeğerler kırpılmaz. Zincirde belirsizlik birikir.",
                    "Continuized scores are not clipped. Uncertainty accumulates across links.",
                )
            )
        elif w.startswith("NRM:"):
            notes.append(
                L(w, "Keep the same category order on both forms. Sparse anchors may yield an unstable scale.")
            )
        elif w.startswith("4PL:"):
            notes.append(
                L(w, "4PL true scores are restricted to integers strictly inside the range of the X curve.")
            )
        elif w.startswith("Alt asimptota"):
            notes.append(
                L(w, "Scores through the lower asymptote use proportional conversion and have no finite θ.")
            )
        elif w.startswith("Sonlu θ"):
            notes.append(L(w, "No integer true score corresponds to a finite θ."))
        elif w.startswith("İki form"):
            notes.append(L(w, "Both forms use the same distribution on Y. Continuized scores are not clipped."))
        elif w.startswith("A = 1"):
            notes.append(L(w, "A is fixed at 1. Only B is estimated."))
        elif w.startswith("Pointwise"):
            notes.append(
                L(
                    "Bağımsız eşdeğer gruplar ve grup içi bağımsız özdeş örnekleme altında asimptotik noktasal %95 Wald aralıkları. Sonlu örneklem kapsaması ve eşzamanlı bantlar doğrulanmadı.",
                    w,
                )
            )
        elif "WITHHELD" in w:
            notes.append(
                L(
                    "Bu yöntem ve desen için eşitleme standart hatası veya güven aralığı verilmez.",
                    "No equating standard error or confidence interval is available for this method and design.",
                )
            )
        else:
            notes.append(translate(w.replace("bağlantılama", "bağlama")))
    tabs = report.tables(r, current())
    for j, (name, frame) in enumerate(tabs.items()):
        # Explicit panels take precedence over the generic theta/person heuristic.
        with st.expander(name, expanded=j == 0):
            st.dataframe(frame, hide_index=True, width="stretch")
    bundle = v._exports(page, title, entry, kind, summary=summary, notes=notes, tabs=tabs)
    chart = {
        "equating": L("Puan dönüşüm grafiği", "Score conversion plot"),
        "network": L("Formların eğimleri", "Form scale factors"),
        "nrm": L("İlk ortak madde · kategori eğrileri", "First anchor · category curves"),
        "tcc": L("Test eğrilerinin karşılaştırması", "Comparison of test curves"),
    }[kind]
    with st.expander(chart, expanded=True):
        st.image(bundle["png"], width="stretch")
    st.markdown("**" + L("Yorum ve sınırlılıklar", "Interpretation and limitations") + "**")
    for note in dict.fromkeys(notes):
        st.write(note)
    st.markdown("**" + L("Raporlar ve indirmeler", "Reports and downloads") + "**")
    columns = st.columns(3)
    formats = {
        "csv": "text/csv",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "png": "image/png",
        "manifest": "application/json",
        "zip": "application/zip",
    }
    for i, (ext, mime) in enumerate(formats.items()):
        name = "manifest.json" if ext == "manifest" else f"equating.{ext}"
        columns[i % 3].download_button(
            {"xlsx": "Excel", "docx": "Word", "manifest": "JSON"}.get(ext, ext.upper()),
            bundle[ext],
            name,
            mime,
            key=f"eq_dl_{page}_{ext}",
            width="stretch",
            on_click="ignore",
        )
    return page


def _ctt():
    from core.equating_shared_uncertainty import _fingerprint
    from core.equating_intervals import fingerprint as ci_fingerprint
    from core.frequency_qualified_intervals import fingerprint as frequency_fingerprint

    st.subheader(L("Test Eşitleme · Klasik Test Kuramı", "Test Equating · Classical test theory"))
    choice = _choice("ctt")
    if not choice:
        return
    design = v.DESIGNS[
        st.selectbox(
            L("Veri toplama deseni", "Data collection design"),
            list(v.DESIGNS),
            format_func=lambda d: L(
                d,
                dict(
                    EG="Equivalent groups",
                    SG="Single group",
                    CB="Counterbalanced",
                    NEAT="Nonequivalent groups with anchor test",
                )[v.DESIGNS[d]]
                + " ("
                + v.DESIGNS[d]
                + ")",
            ),
            key="eq_ctt_design",
        )
    ]
    st.caption(
        {
            "EG": "form (X/Y), score",
            "SG": "x, y",
            "CB": "group (1 = X→Y, 2 = Y→X), x, y",
            "NEAT": "group (P = X, Q = Y), total, anchor",
        }[design]
    )
    types = (["mean", "linear"] if design == "CB" else list(v.C.TYPES)) + ["kernel"]
    type_ = st.selectbox(
        "Eşitleme türü",
        types,
        index=min(2, len(types) - 1),
        format_func=lambda k: L(v.TYPES_TR[k], k.capitalize()),
        key=f"eq_ctt_type_{design}",
    )
    method, w1, degree, internal, kernel = None, None, None, True, None
    if type_ == "kernel":
        kernel = st.selectbox(
            "Çekirdek",
            list(v.KERNELS_TR),
            format_func=lambda k: L(v.KERNELS_TR[k], k.title()),
            key="eq_ctt_kernel",
        )
        if design == "NEAT":
            method = st.selectbox(
                "NEAT çekirdek yöntemi",
                ["NEAT_PSE", "NEAT_CE"],
                format_func=lambda k: L(v.METHODS_TR[k], k.title()),
                key="eq_ctt_kmethod",
            )
    elif design == "NEAT":
        opts = list(v.C.NEAT_SUPPORT[type_]) + (["levine true"] if type_ == "linear" else [])
        method = st.selectbox(
            "NEAT yöntemi", opts, format_func=lambda k: L(v.METHODS_TR[k], k.title()), key=f"eq_ctt_method_{type_}"
        )
        if method not in ("chained", "levine true"):
            w1 = st.slider("Sentetik popülasyon ağırlığı (P grubu)", 0.0, 1.0, 0.5, 0.05, key="eq_ctt_w1")
        if method.startswith("levine"):
            internal = st.checkbox("Ortak test toplam puana dahil (iç çapa)", value=False, key="eq_ctt_internal")
    elif type_ == "equipercentile" and st.checkbox("Loglinear ön düzgünleştirme", key="eq_ctt_smooth"):
        degree = int(st.number_input("Loglinear derece", 1, 6, 3, key="eq_ctt_degree"))
    example = (
        "internal.csv"
        if design == "NEAT" and (method or "").startswith("levine") and internal
        else "ctt_" + design.lower() + ".csv"
    )
    source = _source(choice, L("Puan verisi", "Score data") + " (CSV)", f"eq_ctt_up_{design}", example)
    if not source:
        return
    df, filename, digest = source
    data._scores(df, design)
    identity = (choice, filename, digest, design)
    if st.session_state.get("_eq_score_data") != identity:
        for key in (
            f"eq_ctt_kx_{design}",
            f"eq_ctt_ky_{design}",
            "eq_ctt_kv",
            "eq_ctt_ci_assumptions",
            "eq_conditional_eg",
            "eq_frequency_population",
        ):
            st.session_state.pop(key, None)
        st.session_state["_eq_score_data"] = identity
    c1, c2, c3 = st.columns(3)

    def num(col, sel=None):
        if col not in df:
            return 0
        v = pd.to_numeric(df[col] if sel is None else df.loc[sel, col], errors="coerce")
        return int(v.max()) if v.notna().any() else 0

    xmax = (
        num("score", df.form == "X")
        if design == "EG" and "form" in df
        else num("x")
        if design in ("SG", "CB")
        else num("total", df.group == "P")
        if "group" in df
        else 0
    )
    ymax = (
        num("score", df.form == "Y")
        if design == "EG" and "form" in df
        else num("y")
        if design in ("SG", "CB")
        else num("total", df.group == "Q")
        if "group" in df
        else 0
    )
    st.caption("Puan aralığı test uzunluğuna göre bildirilmelidir; varsayılan gözlenen en yüksek puandır.")
    if example == "internal.csv" and choice == "example":
        xmax = ymax = 20
    kx = int(c1.number_input("X en yüksek puan", 1, 500, max(xmax, 1), key=f"eq_ctt_kx_{design}"))
    ky = int(c2.number_input("Y en yüksek puan", 1, 500, max(ymax, 1), key=f"eq_ctt_ky_{design}"))
    kv = (
        int(c3.number_input("Ortak test en yüksek puan", 1, 500, max(num("anchor"), 1), key="eq_ctt_kv"))
        if design == "NEAT"
        else None
    )
    if (method or "").startswith("levine") and internal:
        delta = df.total - df.anchor
        if kv > min(kx, ky) or (delta < 0).any() or (delta > np.where(df.group == "P", kx, ky) - kv).any():
            raise ValueError(
                L("İç çapa toplam puanla uyumsuz.", "Internal anchor is incompatible with total score.")
            )
    ci_profile = None
    independent_population = False
    if design == "EG" and type_ == "linear" and degree is None:
        from core.equating_intervals import PROFILES, population

        ci_profile = st.selectbox(
            "Noktasal %95 GA için beyan edilen popülasyon",
            [None, *PROFILES],
            format_func=lambda v: "GA kapalı" if v is None else PROFILES[v],
            key="eq_ctt_ci_profile",
        )
        if ci_profile is not None:
            st.dataframe(population(ci_profile), hide_index=True)
            independent_population = st.checkbox(
                "Gruplar bağımsız; gerçek popülasyon puan dağılımları bu tablodakilerle aynıdır.",
                key="eq_ctt_ci_assumptions",
            )
            st.warning(
                "Bu varsayımlar örneklemden doğrulanamaz. GA yalnız eşit N300/1000 ve gösterilen popülasyonlarda doğrulandı."
            )
    conditional_eg = False
    if design == "EG" and type_ == "linear" and degree is None and ci_profile is None:
        conditional_eg = st.checkbox(
            "Koşullu asimptotik GA: gruplar bağımsız, grup içi örnekleme i.i.d. ve popülasyonlar eşdeğer; sonlu örneklem kapsaması doğrulanmadı.",
            key="eq_conditional_eg",
        )
    frequency_profile = False
    frequency_population = False
    frequency_seed = None
    if design == "SG" and type_ in ("linear", "equipercentile") and degree is None and kx == ky == 7:
        from core.frequency_qualified_intervals import population

        data_key = v._hash(df, kx, ky)
        if st.session_state.get("_eq_frequency_data") != data_key:
            import secrets

            st.session_state["_eq_frequency_data"] = data_key
            st.session_state["eq_frequency_population"] = False
            st.session_state["_eq_frequency_seed"] = secrets.randbits(128)
        frequency_profile = st.checkbox(
            "Kayıtlı ortak popülasyon için noktasal %95 GA", key="eq_frequency_profile"
        )
        if frequency_profile:
            st.dataframe(population(), width="stretch")
            frequency_population = st.checkbox(
                "Kişi çiftleri bağımsız örneklendi; gerçek ortak popülasyon dağılımı gösterilen tabloyla aynıdır.",
                key="eq_frequency_population",
            )
            st.warning(
                "Varsayımlar örneklemden doğrulanamaz. Doğrusal GA N300/1000; eşit yüzdelikli GA yalnız N1000 için doğrulandı."
            )
            frequency_seed = st.session_state["_eq_frequency_seed"]
    args = (
        design,
        type_,
        method,
        w1,
        degree,
        kx,
        ky,
        kv,
        internal,
        kernel,
        ci_profile,
        independent_population,
        frequency_profile,
        frequency_population,
        frequency_seed,
        conditional_eg,
    )
    key = v._hash(identity, args, _fingerprint(), ci_fingerprint(), frequency_fingerprint())
    summary = _summary(
        choice,
        [source],
        **{
            L("Desen", "Design"): design,
            L("Kayıt", "Records"): len(df),
            L("Formlar ve puan aralıkları", "Forms and ranges"): f"X (0–{kx}) → Y (0–{ky})",
            L("Yöntem", "Method"): L(v.TYPES_TR[type_], type_.title())
            + " "
            + L(v.METHODS_TR.get(method, ""), method or "")
            + " "
            + (kernel or ""),
        },
    )
    if kv:
        summary[L("Ortak test", "Anchor test")] = f"0–{kv}"
    if method and method.startswith("levine"):
        summary[L("Çapa", "Anchor")] = L("İç", "Internal") if internal else L("Dış", "External")
    if w1 is not None:
        summary[L("P ağırlığı", "P weight")] = w1
    if degree:
        summary[L("Loglineer derece", "Loglinear degree")] = degree
    if design == "EG":
        summary[L("Grup büyüklükleri", "Group sizes")] = " · ".join(
            f"{f} ({len(g)})" for f, g in df.groupby("form")
        )
    if design in ("CB", "NEAT"):
        summary[L("Grup büyüklükleri", "Group sizes")] = " · ".join(
            f"{f} ({len(g)})" for f, g in df.groupby("group")
        )
    return _run(
        CTT,
        "eq_ctt_run",
        L("Eşitlemeyi çalıştır", "Run equating"),
        summary,
        key,
        lambda: v.ctt_compute(df, *args),
        "equating",
        L("Test Eşitleme · KTK", "Test Equating · CTT"),
        [
            L(
                "Tablo, X puanının Y formundaki karşılığını verir. Aynı yapıyı ölçen formlar gereklidir.",
                "The table converts X scores to the Y scale. The forms must measure the same construct.",
            )
        ],
    )


def _sampling(page, model):
    from core.equating_link_uncertainty import fingerprint
    from core.reproducible import public_call

    st.caption(
        L(
            "Her form için tam kovaryanslı ML paketi gerekir. Aynı maddeleri aynı sırada kullanın.",
            "Supply full-covariance ML packets with identical items in identical order.",
        )
    )
    choice = _choice("ml_" + model)
    if not choice:
        return
    sources = []
    for f in "XY":
        if choice == "example":
            name = f"{model}_{f}.json"
            raw = (EXAMPLES / name).read_bytes()
            st.download_button(name, raw, name, "application/json", on_click="ignore")
        else:
            file = st.file_uploader(f + " · ML", type=["json"], key="eq_sampling_" + model + f)
            if file is None:
                continue
            raw, name = file.getvalue(), file.name
        sources.append((json.loads(raw), name, hashlib.sha256(raw).hexdigest()))
    if len(sources) != 2:
        return
    x, y = [a[0] for a in sources]
    expected = "1PL_fixed" if model == "1PL" else model
    if (
        any(not isinstance(obj, dict) or obj.get("model") != expected for obj in (x, y))
        or x["items"] != y["items"]
    ):
        raise ValueError(L("Model veya madde sırası uyuşmuyor.", "Model or item order mismatch."))
    methods = (["mean (A=1)"] if model in ("1PL", "PCM") else []) + (
        [] if model == "1PL" else ["haebara", "stocking-lord"]
    )
    method = st.selectbox(
        L("Bağlama yöntemi", "Linking method"), methods, format_func=_link, key="eq_sampling_method"
    )
    if model == "PCM" and method != "mean (A=1)":
        st.warning(
            L(
                "Serbest eğri hizalamasında eğimler 1/A olur. Bu dönüşüm PCM'nin birim eğimini korumaz.",
                "Free curve alignment gives slopes 1/A and does not preserve unit PCM slopes.",
            )
        )
    identity = [choice, model, method, *[s[1:] for s in sources]]
    if choice == "example":
        st.caption(
            L("Örnek paketler ayrı katılımcı gruplarına aittir.", "The example packets use separate cohorts.")
        )
    independent = st.checkbox(
        L(
            "Formlar bağımsız katılımcı gruplarında kalibre edildi.",
            "Forms were calibrated in independent cohorts.",
        ),
        key="eq_sampling_independent_" + v._hash(identity),
    )
    info = _summary(
        choice,
        sources,
        **{
            L("Model ve yöntem", "Model and method"): model + " · " + _link(method),
            L("Ortak (Çapa) Maddeler", "Anchor items"): len(x["items"]),
            L("Ölçek", "Scale"): "X → Y · D=1",
        },
    )
    return _run(
        page,
        "eq_sampling_run",
        L("Bağlama ve belirsizliği hesapla", "Calculate linking and uncertainty"),
        info,
        v._hash(identity, independent, fingerprint()),
        lambda: public_call(
            "core.equating_link_uncertainty",
            "link",
            v._numeric_packet(x),
            v._numeric_packet(y),
            method,
            independent_forms_declared=independent,
        ),
        "tcc",
        L("Test Bağlama · ML", "Test Linking · ML"),
        [
            L(
                "A ve B için standart hatalar tam madde kovaryansına dayanır. Bunlar puan dönüşüm hataları değildir.",
                "A and B standard errors use full item covariance. They describe link uncertainty, not score conversion error.",
            )
        ],
    )


def _description(choice, sources, model, forms, method, scale, edges):
    return _summary(
        choice,
        sources,
        **{
            L("Model", "Model"): _label(model) + " · D=" + ("1" if model == "NRM" else "1.7"),
            L("Form ve madde sayısı", "Items per form"): " · ".join(
                f"{f} ({len(items)})" for f, items in forms.items()
            ),
            L("Ortak (Çapa) Maddeler", "Anchor items"): " · ".join(f"{x}/{y} ({n})" for x, y, n in edges),
            L("Ölçek yönü", "Scale direction"): scale,
            L("Yöntem", "Method"): method,
        },
    )


def _network(page, model, choice):
    source = _source(
        choice, L("Form parametreleri", "Form parameters") + " (CSV)", "eq_net_up_" + model, "irt_multi.csv", model
    )
    if not source:
        return
    df = source[0]
    names, forms = v._multi_forms(df, model)
    if len(names) < 3:
        raise ValueError(L("En az üç form gerekir.", "At least three forms required."))
    edges = [(x, y, data._common(forms, x, y)) for x, y in combinations(names, 2)]
    key = (choice, source[1:], model)
    if (
        st.radio(
            L("Bağlama türü", "Link type"),
            ["pair", "all"],
            format_func=lambda k: L("İkili ağ, zincir ve bisektör", "Pairwise network, chain and bisector")
            if k == "pair"
            else L("Eşzamanlı çoklu form", "Simultaneous linking"),
            key="eq_net_kind",
            horizontal=True,
        )
        == "all"
    ):
        method = st.selectbox(
            L("Eşzamanlı yöntem", "Simultaneous method"),
            list(v.SIM_TR),
            format_func=lambda k: L(v.SIM_TR[k], k.upper()),
            key="eq_sim_method",
        )
        base = st.selectbox(L("Referans form", "Reference form"), names, key="eq_sim_base")
        desc = _description(
            choice, [source], model, forms, L(v.SIM_TR[method], method.upper()), "→ " + base, edges
        )
        return _run(
            page,
            "eq_sim_run",
            L("Eşzamanlı bağlamayı çalıştır", "Run simultaneous linking"),
            desc,
            v._hash(key, "all", method, base),
            lambda: v.simultaneous_compute(df, model, method, base),
            "network",
            L("Eşzamanlı Test Bağlama", "Simultaneous Test Linking"),
            [
                L(
                    "Tüm formlar birlikte kestirildi. θ(temel) = A·θ(form) + B. Standart hata verilmez.",
                    "All forms are aligned jointly. θ(base) = A·θ(form) + B. Standard errors unavailable.",
                )
            ],
        )
    method = st.selectbox(
        L("Bağlama yöntemi", "Linking method"), data._methods(model), format_func=_link, key="eq_net_method"
    )
    start = st.selectbox(L("Başlangıç formu", "Starting form"), names, key="eq_net_start")
    end = st.selectbox(L("Hedef form", "Target form"), [x for x in names if x != start], index=1, key="eq_net_end")
    via = st.selectbox(
        L("Ara form", "Intermediate form"),
        [""] + [x for x in names if x not in (start, end)],
        index=1,
        key="eq_net_via",
        format_func=lambda x: x or L("Doğrudan", "Direct"),
    )
    desc = _description(
        choice, [source], model, forms, _link(method), " → ".join(filter(None, [start, via, end])), edges
    )
    return _run(
        page,
        "eq_net_run",
        L("Ağı hesapla", "Calculate network"),
        desc,
        v._hash(key, "pair", method, start, end, via),
        lambda: v.network_compute(df, model, method, start, end, via or None),
        "network",
        L("Test Bağlama · Ağ", "Test Linking · Network"),
        [
            L(
                "Zincir boyunca hata birikir. Ters yönde ayrı kestirim matematiksel tersten farklı olabilir. Bisektör ağırlıksızdır. Standart hata verilmez.",
                "Error accumulates along links. Reverse estimates can differ from algebraic inverses. Unweighted bisector only. No standard errors.",
            )
        ],
    )


def _irt(page):
    equate = page == SCORE
    title = L("Test Eşitleme · MTK", "Test Equating · IRT") if equate else L("Test Bağlama", "Test Linking")
    st.subheader(title)
    model = _family(equate)
    if (
        not equate
        and model in ("1PL", "2PL", "3PL", "GRM", "GPCM", "PCM")
        and st.checkbox(
            L("ML paketleriyle bağlama belirsizliği", "Linking uncertainty from ML packets"),
            key="eq_sampling_" + model,
        )
    ):
        return _sampling(page + " (ML belirsizliği)", model)
    choice = _choice("irt_" + str(equate))
    if not choice:
        return
    network = (
        not equate
        and model in ("1PL", "2PL", "3PL")
        and st.checkbox(
            L("Çoklu form ağı (en az üç form)", "Multiple-form network (three or more forms)"),
            key="eq_irt_network",
        )
    )
    chain = (
        equate
        and model in ("GRM", "GPCM")
        and st.checkbox(L("Üç formda zincir eşitleme", "Three-form chain equating"), key="eq_irt_chain")
    )
    st.caption(
        L(
            "Kalibre edilmiş madde parametreleri kullanın. Aynı kimlikler aynı maddeyi ve kategori sırasını göstermelidir.",
            "Use calibrated item parameters. Matching IDs must denote identical items with the same category order.",
        )
    )
    if network:
        st.caption("form, item, a, b, c · D = 1.7")
        return _network(page, model, choice)
    if model == "4PL":
        st.caption(
            L(
                "c ve d alt ve üst asimptotlardır. b güçlük parametresidir.",
                "c and d are lower and upper asymptotes. b denotes difficulty.",
            )
        )
    if model == "RSM":
        st.caption(
            L(
                "Her formda tüm maddeler aynı adım vektörünü paylaşır. İlk adım sıfırdır.",
                "Items share one step vector within each form. The first step is zero.",
            )
        )
    if model == "MIXED":
        st.caption(
            L(
                "Her iki dosya aynı X ve Y ölçeklerini kullanmalıdır. Madde kimlikleri model içinde eşleştirilir.",
                "Both files must use the same X and Y scales. Item IDs are matched within model.",
            )
        )
    sources = []
    for part in ("3PL", "GPCM") if model == "MIXED" else (model,):
        schema = {
            "1PL": "b (a=1, c=0)",
            "2PL": "a, b (c=0)",
            "3PL": "a, b, c",
            "4PL": "a, b, c, d (0 ≤ c < d ≤ 1)",
            "NRM": "a1…aK, c1…cK",
            "RSM": "ncat, b, tau1…tau(K−1) (tau1=0)",
            "PCM": "ncat, b1…b(K−1) (a=1)",
        }
        fields = schema.get(part, "ncat, a, b1…b(K−1)")
        st.caption(part + " · form (" + ("X/Y/Z" if chain else "X/Y") + "), item, " + fields)
        name = (
            f"irt_{part.lower()}3.csv"
            if chain
            else f"{part}.csv"
            if part in ("4PL", "RSM")
            else "irt_dich.csv"
            if part in data.BINARY
            else "act_nrm_xy.csv"
            if part == "NRM"
            else "irt_poly.csv"
        )
        src = _source(choice, part + " (CSV)", f"eq_up_{equate}_{model}_{part}_{chain}", name, part)
        if src:
            sources.append(src)
    if len(sources) != (2 if model == "MIXED" else 1):
        return
    frames = tuple(s[0] for s in sources)
    forms = (
        v._mixed_forms(*frames) if model == "MIXED" else data._forms(frames[0], model, "XYZ" if chain else "XY")
    )
    edges = [(x, y, data._common(forms, x, y)) for x, y in (["XY", "YZ"] if chain else ["XY"])]
    if min(t[2] for t in edges) < 2:
        raise ValueError(L("En az iki ortak madde gerekir.", "At least two anchors required."))
    identity = (page, choice, model, [s[1:] for s in sources])
    if chain:
        desc = _description(choice, sources, model, forms, "Stocking–Lord (Q1)", "Z → Y → X", edges)
        return _run(
            page,
            "eq_chain_run",
            L("Zincir eşitlemeyi çalıştır", "Run chain equating"),
            desc,
            v._hash(identity, "chain"),
            lambda: v.poly_chain_compute(frames[0], model),
            "equating",
            title,
            [
                L(
                    "Y ve Z, X ölçeğine taşınır. Tablo X puanlarını Y ve Z puanlarına dönüştürür. Standart hata verilmez.",
                    "Y and Z are aligned to X. The table converts X scores to Y and Z scores. No standard errors.",
                )
            ],
        )
    method = st.selectbox(
        L("Bağlama yöntemi", "Linking method"),
        data._methods(model),
        format_func=_link,
        key=f"eq_irt_method_{equate}_{model}",
    )
    curve = method.startswith(("stocking", "haebara"))
    symmetric = curve and st.checkbox(
        L("Simetrik ölçüt (Q1 + Q2)", "Symmetric criterion (Q1 + Q2)"), key=f"eq_irt_sym_{equate}"
    )
    desc = _description(
        choice,
        sources,
        model,
        forms,
        _link(method) + ((" · Q1 + Q2" if symmetric else " · Q1") if curve else ""),
        "X → Y",
        edges,
    )
    conversion = "both"
    if equate:
        choices = {
            "both": L("Gerçek ve gözlenen puan", "True and observed scores"),
            "true": L("Gerçek puan", "True score"),
            "observed": L("Gözlenen puan", "Observed score"),
        }
        conversion = st.radio(
            L("Puan türü", "Score type"), list(choices), format_func=choices.get, key="eq_conversion"
        )
        desc[L("Eşitleme", "Equating")] = choices[conversion]
    notes = [
        L(
            "Ortak maddelerin değişmezliği varsayılır. En büyük mutlak olasılık farkı, dönüşüm sonrasında −4 ile 4 arasındaki 41 noktada hesaplanır. Sabit parametrelerden örnekleme hatası hesaplanmaz.",
            "Anchor invariance is assumed. Maximum absolute probability differences use 41 points from −4 to 4 after transformation. Fixed parameters provide no sampling errors.",
        )
    ]
    if model != "NRM":
        notes.append(
            L(
                "Test karakteristik eğrisi, her yetenek düzeyinde beklenen toplam puanı gösterir.",
                "A test characteristic curve shows the expected total score at each ability level.",
            )
        )
    if model == "NRM":
        notes.append(
            L(
                "Sırasız kategorilerde puan eşitlemesi yapılmaz. Bağımsız karşılaştırma yalnız bir veri setini kapsar.",
                "Unordered categories preclude score equating. Independent comparison covers only one dataset.",
            )
        )
    if model in ("4PL", "RSM"):
        notes.append(
            L(
                "Sabit parametrelerle sayısal karşılaştırma yapılmıştır. Örnekleme çıkarımı kapsam dışıdır.",
                "Numerical comparison covers fixed parameters only. Sampling inference is unavailable.",
            )
        )
    if equate and conversion in ("observed", "both"):
        notes.append(
            L(
                "Gözlenen puan hesabı yerel bağımsızlık ve Y ölçeğinde −4 ile 4 arasında 41 noktalı standart normal ağırlıklar varsayar.",
                "Observed scores assume local independence and 41 standard normal weights from −4 to 4 on Y.",
            )
        )
    if equate:
        notes.append(
            L(
                "X puanı Y puanına çevrilir. Formlar aynı yapıyı ölçmeli ve benzer güvenirlikte olmalıdır.",
                "X scores convert to Y scores. Forms must measure the same construct with similar reliability.",
            )
        )
    return _run(
        page,
        f"eq_irt_run_{equate}",
        L("Analizi çalıştır", "Run analysis"),
        desc,
        v._hash(identity, method, symmetric, conversion),
        lambda: v.direct_compute(frames, model, equate, method, symmetric, conversion),
        "equating" if equate else "nrm" if model == "NRM" else "tcc",
        title,
        notes,
    )


def render_page(page):
    done = None
    try:
        done = _ctt() if page == CTT else _irt(page)
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        RuntimeError,
        ArithmeticError,
        csv.Error,
        np.linalg.LinAlgError,
    ) as exc:
        st.error(
            L("Analiz reddedildi", "Analysis refused")
            + " · "
            + translate(str(exc).replace("bağlantılama", "bağlama").replace("Bağlantılama", "Bağlama"))
        )
    finally:
        if done is None:
            st.session_state.pop(v.KEY, None)
        else:
            st.session_state[v.KEY] = {done: st.session_state[v.KEY][done]}
