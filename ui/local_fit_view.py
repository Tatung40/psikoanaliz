# SPDX-License-Identifier: GPL-3.0-or-later
"""Local Independence and Item Fit page: responses, model, two separate sections of diagnostics, and exports.

Binary responses use core.local_fit with its unchanged numbers. Ordered and nominal responses use core.local_fit_polytomous.
Nothing is dichotomized, and nothing is calculated before the button is pressed.
"""
import io
import json
import re
import unicodedata
from importlib.metadata import version

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import local_fit as binary
from core import local_fit_polytomous as poly
from core.python_mirt_dif import fingerprint
from core.reproducible import displayed
from ui.dimensionality_localfit_view import PAGE_LOCAL, _safe, _xlsx, _zip
from ui.i18n import export_bytes, matplotlib_text, translate
from ui.p_display import apa_p_frame
from ui.presentation import essential

BINARY, ORDERED, NOMINAL = "binary", "ordered", "nominal"
SCORED, ORIGINAL = "Puanlanmış yanıtlar", "Özgün yanıtlar"
NAMES = {"GRM": "Aşamalı tepki modeli (GRM)", "PCM": "Kısmi puan modeli (PCM)", "GPCM": "Genelleştirilmiş kısmi puan modeli (GPCM)",
         "RSM": "Dereceleme ölçeği modeli (RSM)", "NRM": "Sınıflamalı tepki modeli (NRM)"}
Q3_NOTE = "Q3 için evrensel bir kesme değeri yoktur. Pozitif düzeltilmiş Q3, iki maddenin modelin açıkladığından daha çok birlikte değiştiğini gösterir."
LD_NOTE = ("Cramér V etki büyüklüğüdür; p değeri örneklem büyüklüğüne de bağlıdır. LD-X² ve LD-G² için ki-kare dağılımı yaklaşıktır.")
SX2_NOTE = "S-X² için ki-kare dağılımı yaklaşıktır. RMSEA uyumsuzluğun büyüklüğünü, p değeri yalnız istatistiksel anlamlılığı gösterir."
SX2_NOTE_RASCH = ("p (model), modelin bütün maddeler için geçerli olduğu varsayımını sınar. Küçük bir değer, uyumsuz olanın o madde olduğunu göstermez: "
                  "uyumsuz bir madde diğer maddelerin değerlerini de küçültür. Beklenen S-X², model geçerliyken istatistiğin ortalamasıdır. "
                  "Serbestlik derecesi ve RMSEA verilmez; dağılımın tam sayılı bir serbestlik derecesi yoktur.")
SX2_NOTE_SINGLE = ("p (madde), bu maddenin ve en çok biri dışında bütün diğer maddelerin modele birlikte uyduğu varsayımını sınar. "
                   "Değerler madde sayısı için düzeltilmemiştir. Büyük bir değer, maddenin modele uyduğunu göstermez. "
                   "p (madde çıkarılınca model), o madde olmadan kalan testin modele uyduğu varsayımını sınar.")
CLOSED = "3PL ve 4PL modellerinde ve yakınsamayan kestirimlerde p değeri sunulmaz; ki-kare yaklaşımı bu koşullarda doğrulanmamıştır."
OBSERVED = "Kestirim, Q3 ve LD hesapları gözlenen yanıtlarla yapılır; eksiklik için rastgele kayıp (MAR) varsayılır."
METHODS = {
    "Q3": "Q3: gözlenen ve beklenen puan farklarının iki madde arasındaki korelasyonu; iki maddeyi de yanıtlayan bireyler. "
          "Düzeltilmiş Q3 = Q3 − bütün çiftlerin ortalaması.",
    "LD": "LD-X² ve LD-G²: iki maddenin gözlenen çapraz tablosu ile modelin beklediği tablonun karşılaştırması; sd = (K1 − 1)(K2 − 1).",
    "p": "LD p değeri, beklenen sıklıkların hiçbiri 1'in altında değilse ve en çok %20'si 5'in altındaysa verilir (Cochran, 1954).",
    "SX2": "S-X²: aynı toplam puanı alan bireylerde gözlenen ve beklenen kategori sıklıkları; beklenen sıklığı 1'in altında kalan "
           "komşu hücreler birleştirilir; sd = hücre sayısı − puan grubu sayısı − madde parametresi sayısı.",
    "SX2_RASCH": "S-X²: aynı toplam puanı alan bireylerde gözlenen ve beklenen kategori sıklıkları; beklenen sıklığı 1'in altında kalan "
                 "komşu hücreler birleştirilir. Beklenen S-X²: model geçerliyken büyük örneklemdeki ortalama; parametrelerin birlikte kestirilmesi "
                 "hesaba katılır.",
    "SX2_TEST": "p (model): toplam puanları ve kategori sıklıkları aynı olan 4000 yanıt tablosu (10 maddeden kısa testte 10 000; gözlenen tablo dahil) içinde "
                "S-X² değeri gözlenenden küçük olmayanların oranı; Markov zinciri, Besag–Clifford yöntemi. Büyük örneklem ya da normal dağılım varsayılmaz. "
                "Ortak p, maddelerin en büyük S-X² değerini aynı tablolarla karşılaştırır; madde sayısı için düzeltme gerektirmez.",
    "SX2_SINGLE": "p (madde): maddenin bütün testteki ve diğer maddelerin her biri çıkarıldığındaki p değerlerinin en büyüğü. Diğer maddelerden "
                  "en çok biri uyumsuzsa her değer tek başına geçerlidir. Birkaç madde için birlikte karar verilecekse değerler madde sayısıyla çarpılmalıdır "
                  "(Bonferroni). Her kısa test yeniden kestirilir ve 1000 tabloyla sınanır.",
    "limits": "p değerleri yaklaşık ki-kare dağılımına dayanır; kesme değeri ve karar verilmez.",
    "limits_test": "LD p değerleri yaklaşık ki-kare dağılımına dayanır; kesme değeri ve karar verilmez.",
    "ML": "Madde parametreleri marjinal en çok olabilirlik ile kestirilir; eksik yanıtlar olabilirliğe katılmaz.",
}
REFERENCES = {
    "Q3": ("Yen, W. M. (1984). Effects of local item dependence on the fit and equating performance of the three-parameter logistic model. "
           "*Applied Psychological Measurement, 8*(2), 125–145.",
           "Christensen, K. B., Makransky, G. ve Horton, M. (2017). Critical values for Yen's Q3. *Applied Psychological Measurement, 41*(3), 178–194."),
    "LD": ("Chen, W.-H. ve Thissen, D. (1997). Local dependence indexes for item pairs using item response theory. "
           "*Journal of Educational and Behavioral Statistics, 22*(3), 265–289.",),
    "SX2": ("Orlando, M. ve Thissen, D. (2000). Likelihood-based item-fit indices for dichotomous item response theory models. "
            "*Applied Psychological Measurement, 24*(1), 50–64.",
            "Kang, T. ve Chen, T. T. (2008). Performance of the generalized S-X² item fit index for polytomous IRT models. "
            "*Journal of Educational Measurement, 45*(4), 391–406.",
            "Kang, T. ve Chen, T. T. (2011). Performance of the generalized S-X² item fit index for the graded response model. "
            "*Asia Pacific Education Review, 12*(1), 89–96.",
            "Chalmers, R. P. (2012). mirt: A multidimensional item response theory package for the R environment. "
            "*Journal of Statistical Software, 48*(6), 1–29."),
}
REFERENCES["SX2_RASCH"] = REFERENCES["SX2"] + (
    "Chernoff, H. ve Lehmann, E. L. (1954). The use of maximum likelihood estimates in χ² tests for goodness of fit. "
    "*The Annals of Mathematical Statistics, 25*(3), 579–586.",)
REFERENCES["SX2_TEST"] = (
    "Besag, J. ve Clifford, P. (1989). Generalized Monte Carlo significance tests. *Biometrika, 76*(4), 633–642.",
    "Ponocny, I. (2001). Nonparametric goodness-of-fit tests for the Rasch model. *Psychometrika, 66*(3), 437–459.",
    "Verhelst, N. D. (2008). An efficient MCMC algorithm to sample binary matrices with fixed marginals. *Psychometrika, 73*(4), 705–728.")
# diverging: blue - neutral gray - red; sequential: one hue from the neutral gray
DIVERGING = [[0, "#184f95"], [.25, "#6da7ec"], [.5, "#efefef"], [.75, "#ec835a"], [1, "#b3321f"]]
SEQUENTIAL = [[0, "#efefef"], [.5, "#6da7ec"], [1, "#184f95"]]


# ------------------------------------------------------------------ responses
def kind(frame):
    """binary (0/1), ordered (whole numbers) or nominal (letters or other labels)."""
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    if (numeric.isna() & frame.notna()).any(axis=None):
        return NOMINAL
    values = np.unique(numeric.to_numpy(float)[np.isfinite(numeric.to_numpy(float))])
    return BINARY if set(values) <= {0., 1.} else ORDERED


def _responses(data, items):
    """The scored responses. When scoring changed the kind of data, for example letters to 0/1, the user can take the original ones."""
    frame, raw = data[items], st.session_state.get("raw_df")
    if raw is None or not set(items) <= set(raw.columns) or len(raw) != len(frame) or kind(raw[items]) in (BINARY, kind(frame)):
        return frame
    choice = st.radio("Çözümlenecek yanıtlar", [SCORED, ORIGINAL], horizontal=True, key="lf_source")
    return raw[items] if choice == ORIGINAL else frame


def _describe(frame, sort):
    counts = frame.nunique()
    lo, hi = int(counts.min()), int(counts.max())
    text = f"{len(frame)} birey ve {frame.shape[1]} madde. Madde başına {lo if lo == hi else f'{lo}–{hi}'} kategori."
    missing = 100 * frame.isna().to_numpy().mean()
    if missing:
        text += f"\nEksik yanıt oranı %{missing:.1f}."
    _note(text)
    if missing and sort != BINARY:
        _note(OBSERVED)


# ------------------------------------------------------------------ display
def _note(text):
    st.markdown(essential(text))


def _table(title, frame, digits=4):
    shown = apa_p_frame(frame)
    shown.attrs["title"] = title
    config = {c: st.column_config.NumberColumn(format=f"%.{digits}f") for c in shown.columns if pd.api.types.is_float_dtype(shown[c])}
    config.update({c: st.column_config.TextColumn(alignment="right") for c in frame.columns
                   if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_numeric_dtype(shown[c])})
    with st.expander(title):
        st.dataframe(shown, hide_index=True, column_config=config or None, placeholder="–")


def _scale(values, signed):
    """Symmetric limits around zero, so that the neutral colour always means no residual dependence."""
    top = np.nanmax(np.abs(values)) if np.isfinite(values).any() else 0.
    top = max(.2, np.ceil(top * 10) / 10)
    return (-top if signed else 0.), top


def _lower(matrix):
    """Each pair once: the lower triangle, without the empty first row and last column."""
    values = matrix.to_numpy(float).copy()
    values[np.triu_indices(len(values))] = np.nan
    return pd.DataFrame(values, matrix.index, matrix.columns).iloc[1:, :-1]


def _heatmap(title, matrix, signed=True):
    part = _lower(matrix)
    lo, hi = _scale(part.to_numpy(), signed)
    fig = go.Figure(go.Heatmap(z=part.to_numpy(), x=list(part.columns), y=list(part.index), zmin=lo, zmax=hi, xgap=2, ygap=2,
                               colorscale=DIVERGING if signed else SEQUENTIAL, hoverongaps=False,
                               hovertemplate="%{y} × %{x}<br>%{z:.3f}<extra></extra>",
                               text=part.map(lambda v: "" if np.isnan(v) else f"{v:.2f}").to_numpy() if len(matrix) <= 12 else None,
                               texttemplate="%{text}" if len(matrix) <= 12 else None))
    fig.update_layout(title=title, height=int(np.clip(140 + 34 * len(part), 340, 900)), plot_bgcolor="#ffffff")
    fig.update_xaxes(showgrid=False, type="category")
    fig.update_yaxes(showgrid=False, type="category", autorange="reversed")
    with st.expander(title):
        st.plotly_chart(fig)


def _heatmap_png(title, matrix, signed=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    part = _lower(matrix)
    lo, hi = _scale(part.to_numpy(), signed)
    size = float(np.clip(1.8 + .5 * len(part), 4.5, 14))
    fig, ax = plt.subplots(figsize=(size + 1, size))
    image = ax.imshow(part.to_numpy(), cmap=LinearSegmentedColormap.from_list("local", DIVERGING if signed else SEQUENTIAL), vmin=lo, vmax=hi)
    ax.set_xticks(range(part.shape[1]), part.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(part.shape[0]), part.index, fontsize=8)
    ax.spines[:].set_visible(False)
    if len(matrix) <= 12:
        for (r, c), v in np.ndenumerate(part.to_numpy()):
            if np.isfinite(v):
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > .75 * hi else "#1f1f1f")
    ax.set_title(title, fontsize=11)
    fig.colorbar(image, ax=ax, shrink=.8)
    return _png(fig)


def _means_png(title, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(table["x"], table["Beklenen"], color="#5f6368", lw=2, label="Beklenen")
    ax.scatter(table["x"], table["Gözlenen"], color="#2a78d6", s=36, zorder=3, label="Gözlenen")
    ax.set(xlabel="Toplam puan", ylabel=table.attrs["y"])
    ax.set_title(title, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e8e8e8", lw=.8)
    ax.legend(frameon=False)
    return _png(fig)


def _png(fig):
    import matplotlib.pyplot as plt
    out = io.BytesIO()
    with matplotlib_text(fig):
        fig.tight_layout()
        fig.savefig(out, format="png", dpi=200, facecolor="white")
    plt.close(fig)
    return out.getvalue()


def _means(title, table):
    fig = go.Figure()
    fig.add_scatter(x=table["x"], y=table["Beklenen"], mode="lines", name="Beklenen", line=dict(color="#5f6368", width=2))
    fig.add_scatter(x=table["x"], y=table["Gözlenen"], mode="markers", name="Gözlenen", marker=dict(color="#2a78d6", size=9), customdata=table["n"],
                    hovertemplate="%{x}: %{y:.3f}<br>n = %{customdata}<extra></extra>")
    fig.update_layout(title=title, height=400, plot_bgcolor="#ffffff", xaxis_title="Toplam puan", yaxis_title=table.attrs["y"])
    with st.expander(title):
        st.plotly_chart(fig)


# ------------------------------------------------------------------ sections
def _dependence(frame, view, tables, pictures):
    st.subheader("Yerel Bağımsızlık")
    q3, ld = view["q3"], view["ld"]
    cells = st.columns(4)
    if q3:
        values = q3["adjusted"].to_numpy()[np.triu_indices(len(q3["adjusted"]), 1)]
        cells[0].metric("Ortalama Q3", f"{q3['mean']:.3f}")
        cells[1].metric("Beklenen ortalama Q3", f"{q3['expected']:.3f}")
        cells[2].metric("En büyük düzeltilmiş Q3", f"{np.nanmax(values):.3f}")
    v = ld["V"].to_numpy()
    cells[3 if q3 else 0].metric("En büyük |Cramér V|", f"{np.nanmax(np.abs(v)):.3f}" if np.isfinite(v).any() else "—")
    if q3:
        boot = q3["bootstrap"]
        if boot and boot["used"]:
            _note(f"Bootstrap: en büyük düzeltilmiş Q3'ün %95'lik değeri {boot['critical']:.3f}, p = {boot['p']:.3f} ({boot['used']} tekrar).")
        if boot and boot["failed"]:
            _note(f"{boot['failed']} bootstrap tekrarı kestirilemediği için hesaba katılmadı.")
        if q3["unscored"]:
            _note(f"{q3['unscored']} bireyin yetenek kestirimi tek bir sonlu değer vermediği için bu bireyler Q3 hesabına katılmadı.")
        _table("Q3 artık korelasyonları", q3["pairs"])
        _heatmap("Düzeltilmiş Q3 ısı haritası", q3["adjusted"])
        tables["Q3 çiftleri"], tables["Q3 matrisi"], tables["Düzeltilmiş Q3 matrisi"] = q3["pairs"], q3["q3"], q3["adjusted"]
        pictures["Düzeltilmiş Q3 ısı haritası"] = lambda: _heatmap_png("Düzeltilmiş Q3 ısı haritası", q3["adjusted"])
        _note(Q3_NOTE)
    elif view["reasons"].get("q3"):
        _note(view["reasons"]["q3"])
    _table("LD-X² ve LD-G²", ld["pairs"])
    title = "Cramér V ısı haritası"
    _heatmap(title, ld["V"], ld["ordered"])
    tables["LD çiftleri"], tables["Cramér V matrisi"] = ld["pairs"], ld["V"]
    pictures[title] = lambda: _heatmap_png(title, ld["V"], ld["ordered"])
    _note(LD_NOTE)
    if view["closed"]:
        _note(CLOSED)
    elif ld["withheld"]:
        _note(f"Beklenen sıklıkları küçük olan {ld['withheld']} madde çiftinde LD p değeri verilmedi.")
    if view.get("residuals") is not None:
        _heatmap("Tek faktör artık korelasyonları", view["residuals"])
        tables["Tek faktör artıkları"] = view["residuals"]
    pairs = list(zip(ld["pairs"]["Madde 1"], ld["pairs"]["Madde 2"]))
    one, two = st.selectbox("Madde çifti", pairs, format_func=lambda p: f"{p[0]} × {p[1]}", key="lf_pair")
    detail = poly.pair_cells(frame, one, two, **view["source"])
    _table(f"Gözlenen ve beklenen sıklıklar: {one} × {two}", detail)
    tables["Seçilen çift"] = detail


def _rasch(view):
    """S-X2 of the PCM and the RSM: mean under the model in place of df and RMSEA."""
    return bool(view["sx2"]) and "Beklenen S-X²" in view["sx2"]["items"]


def _item_fit(view, tables, pictures):
    st.subheader("Madde Uyumu")
    if view["sx2"] is None:
        _note(view["reasons"]["sx2"])
        return
    fit = view["sx2"]
    _table("S-X² madde uyumu", fit["items"].dropna(axis=1, how="all"))
    tables["S-X²"] = fit["items"]
    if "tests" in fit:
        _table("S-X² ile model sınaması", fit["tests"])
        tables["S-X² model sınaması"] = fit["tests"]
    for name, reason in fit["reasons"].items():
        _note(f"- {name}: {reason}")
    if view["closed"]:
        _note(CLOSED)
    if not _rasch(view):
        _note(SX2_NOTE)
    elif fit["withheld"]:
        _note(fit["withheld"])
    else:
        _note(SX2_NOTE_RASCH)
        if fit["single"]:
            _note(fit["single"])
        elif "p (madde)" in fit["items"]:
            _note(SX2_NOTE_SINGLE)
    if fit["n"] < view["n"]:
        _note(f"S-X² yalnız bütün maddeleri yanıtlayan {fit['n']} bireyle hesaplandı. Bu sonuç, eksik yanıtların tümüyle rastgele olduğu varsayımına dayanır.")
    name = st.selectbox("Madde", list(fit["scores"]), key="lf_item")
    title = f"Toplam puana göre gözlenen ve beklenen değerler: {name}"
    means = fit["means"](name)
    _means(title, means)
    pictures["Gözlenen ve beklenen değerler"] = lambda: _means_png(title, means)
    if name in fit["cells"]:
        _table(f"S-X² hücreleri: {name}", fit["cells"][name])
    if fit["cells"]:
        tables["S-X² hücreleri"] = pd.concat({k: v for k, v in fit["cells"].items()}, names=["Madde", None]).reset_index(level=0).reset_index(drop=True)


def _poly_view(result):
    sx2 = result["sx2"]
    if sx2:
        def means(name):
            table = sx2["scores"][name].rename(columns={"Toplam puan": "x", "Gözlenen ortalama": "Gözlenen", "Beklenen ortalama": "Beklenen"})
            table.attrs["y"] = "Ortalama madde puanı"
            return table
        sx2 = dict(sx2, means=means)
    return dict(n=result["n"], q3=result["q3"], ld=result["ld"], sx2=sx2, reasons=result["reasons"], closed=False, source=dict(result=result))


def _binary_view(result, ld, n):
    """The unchanged binary results, without the verbal decision and certificate columns."""
    q3 = result["local"]["q3"]
    boot = q3.get("bootstrap")
    if boot:
        boot = dict(critical=boot["max_quantile_95"], p=boot["p_max"], used=boot["used"], failed=boot["failed"])
    closed = result["model"] not in binary.ASYMPTOTIC_SX2 or not result["fit"]["converged"]
    if closed:
        pairs = ld["pairs"].drop(columns=[c for c in ld["pairs"] if c.startswith("p (")])
        ld = dict(ld, pairs=pairs)
    view = dict(n=n, ld=ld, sx2=None, closed=closed, residuals=result["local"]["residuals"], reasons=dict(sx2=result["note"]), source=dict(items=result["items"]),
                q3=dict(pairs=result["local"]["pairs"].drop(columns="Bootstrap kritik değerini aşar", errors="ignore"), q3=q3["q3"], adjusted=q3["adjusted"],
                        mean=q3["mean_q3"], expected=q3["expected_under_li"], bootstrap=boot, unscored=0))
    if result["itemfit"] is not None:
        groups = result["obs_exp"]

        def means(name):
            table = groups[name].rename(columns={"Grup": "x", "Gözlenen oran": "Gözlenen", "Beklenen oran": "Beklenen"})
            table.attrs["y"] = "Doğru yanıt oranı"
            return table
        view["sx2"] = dict(items=result["itemfit"].drop(columns=["Karar", "Sertifika", "Puan grubu"]).rename(columns={"RMSEA.S-X²": "RMSEA", "sd": "Serbestlik derecesi"})
                           [["Madde", "S-X²", "Serbestlik derecesi", "p", "p (BH-FDR)", "RMSEA"]], cells=groups, scores=groups, n=n, reasons={}, means=means)
    return view


# ------------------------------------------------------------------ exports
def _file(name):
    plain = unicodedata.normalize("NFKD", name.replace("ı", "i")).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9.-]+", "_", plain).strip("_")


def _software(fit, sort):
    """Engine, versions and state of the estimation for the exports."""
    packages = {name: version(name) for name in ("numpy", "scipy") + (("mirt",) if sort == BINARY else ())}
    if sort == BINARY:
        return dict(engine=fit["engine"], engine_status=fit["engine_status"], converged=fit["converged"], packages=packages)
    return dict(engine="core.local_fit_models", nodes=fit["nodes"], loglik=fit["loglik"], parameters=fit["parameters"], packages=packages)


def _method(view, model, software):
    test = _rasch(view) and "tests" in view["sx2"]
    used = [k for k, on in (("ML", True), ("Q3", view["q3"]), ("LD", True), ("p", not view["closed"]), ("SX2_RASCH" if _rasch(view) else "SX2", view["sx2"]), ("SX2_TEST", test),
                              ("SX2_SINGLE", test and "p (madde)" in view["sx2"]["items"]), ("limits_test" if test else "limits", not view["closed"])) if on]
    packages = ", ".join(f"{name} {number}" for name, number in software["packages"].items())
    lines = [f"Model: {NAMES.get(model, model)}", f"Yazılım: {software['engine']}; {packages}"] + [METHODS[k] for k in used]
    if test:
        lines.append(f"S-X² sınamasının rastgele sayı tohumu: {view['sx2']['seed']}. Tohum her çözümlemede yeniden çekilir; aynı tohum aynı sonucu verir. p değerine bakıp yeni tohum çekmek sınamayı geçersiz kılar.")
    return lines, [r for k in used for r in REFERENCES.get(k, ())]


def _exports(view, model, settings, tables, pictures):
    st.subheader("Raporlar")
    lines, references = _method(view, model, settings)
    with st.expander("Yöntem ve kaynaklar"):
        for line in lines + references:
            _note("- " + line)
    base = "yerel_bagimsizlik_madde_uyumu"
    index = lambda frame: not isinstance(frame.index, pd.RangeIndex)
    tables = {name: frame.rename_axis("Madde") if index(frame) else frame for name, frame in tables.items()}
    csv = {name: _safe(frame).to_csv(index=index(frame)).encode("utf-8-sig") for name, frame in tables.items()}
    png = {name: draw() for name, draw in pictures.items()}
    book = _xlsx({_file(name): frame for name, frame in tables.items()})
    text = "\n".join(translate(line) for line in lines + references).replace("*", "")
    files = {_file(translate(k)) + ".csv": export_bytes(v, k + ".csv") for k, v in csv.items()}
    files.update({_file(translate(k)) + ".png": v for k, v in png.items()})
    files.update({base + ".xlsx": export_bytes(book, base + ".xlsx"), "YONTEM.txt": text.encode("utf-8"),
                  "settings.json": json.dumps(settings, ensure_ascii=False, indent=2, default=str).encode("utf-8")})
    if model in binary.SUPPORTED:
        from ui.dimensionality_localfit_view import LOCAL_METHOD
        files["METHOD.txt"] = translate(LOCAL_METHOD).encode("utf-8")
    left, right = st.columns(2)
    left.download_button("Excel (bütün tablolar)", book, base + ".xlsx", key="lf_xlsx", on_click="ignore")
    right.download_button("ZIP (tablolar, grafikler, ayarlar)", _zip(files), base + ".zip", key="lf_zip", on_click="ignore")
    chosen = left.selectbox("CSV tablosu", list(csv), key="lf_csv_table")
    left.download_button("Tabloyu CSV olarak indir", csv[chosen], _file(translate(chosen)) + ".csv", "text/csv", key="lf_csv", on_click="ignore")
    picture = right.selectbox("Grafik", list(png), key="lf_png_name")
    right.download_button("Grafiği PNG olarak indir", png[picture], _file(translate(picture)) + ".png", "image/png", key="lf_png", on_click="ignore")


# ------------------------------------------------------------------ page
def _model(sort):
    if sort == BINARY:
        return st.selectbox("Model", list(binary.SUPPORTED), index=1, key="lf_model")
    options = [m for m in poly.MODELS if sort == ORDERED or m not in poly.ORDERED]
    example = (st.session_state.get("_example_metadata") or {}).get("model")
    return st.selectbox("Model", options, index=options.index(example) if example in options else 0, format_func=NAMES.__getitem__, key="lf_model_" + sort)


def _conditional(model, settings):
    """Arguments of the conditional S-X2 test: a new seed for every analysis. It is recorded, so the script repeats the analysis."""
    return dict(sx2_seed=poly.conditional.new_seed(), sx2_single=settings.get("sx2_single", False)) if model in poly.RASCH else {}


def render(data, item_cols):
    st.header(PAGE_LOCAL)
    items = [c for c in item_cols if c in data.columns]
    if len(items) < 3:
        st.warning("En az üç madde gerekir.")
        return
    frame = _responses(data, items)
    sort = kind(frame)
    if sort == BINARY:
        frame = frame.apply(pd.to_numeric, errors="coerce")
    _describe(frame, sort)
    cells = st.columns([2, 1, 1])
    with cells[0]:
        model = _model(sort)
    scored = sort == BINARY or model in poly.ORDERED
    person = cells[1].selectbox("Kişi kestirimi (Q3)", ["WLE", "EAP"], key="lf_person") if scored else "EAP"
    boot = int(cells[2].number_input("Q3 bootstrap (0 = kapalı)", 0, 200, 0, key="lf_boot")) if scored else 0
    whole = frame.notna().all(axis=1)
    complete = False
    if sort == ORDERED and scored and not whole.all():
        complete = st.checkbox(f"S-X² için yalnız bütün maddeleri yanıtlayan {int(whole.sum())} bireyi kullan", key="lf_complete")
    settings = dict(items=items, responses=sort, model=model, person_method=person, bootstrap=boot, seed=2026, complete_cases=complete)
    if model in poly.RASCH and poly.conditional.outside_own(len(frame), len(items)) is None:
        settings["sx2_single"] = st.checkbox("S-X² ile uyumsuz maddeyi ayırt et (test her madde olmadan yeniden sınanır; daha uzun sürer)", key="lf_single")
    key = fingerprint(frame, tuple(map(str, settings.values())))
    if st.session_state.get("lf_key") != key:
        st.session_state.pop("lf_result", None)
        st.session_state["lf_key"] = key
    if st.button("Analizi çalıştır", key="lf_run", type="primary"):
        st.session_state.pop("lf_result", None)
        try:
            with st.spinner("Kestirim ve tanılar hesaplanıyor..."):
                if sort == BINARY:
                    result = binary.run(frame, model, person_method=person, bootstrap=boot)
                    st.session_state["lf_result"] = result, poly.binary_ld(frame, result["items"])
                else:
                    st.session_state["lf_result"] = (poly.run(frame, model, person, boot, complete_cases=complete, **_conditional(model, settings)),)
        except (ValueError, np.linalg.LinAlgError) as error:
            st.error(str(error))
            return
    stored = st.session_state.get("lf_result")
    if stored is None:
        return
    displayed(*stored)
    result = stored[0]
    if sort == BINARY and not result["fit"]["converged"]:
        st.warning("MTK kestirimi yakınsamadı; tanılar yorumlanırken dikkat edin.")
    view = _binary_view(result, stored[1], len(frame)) if sort == BINARY else _poly_view(result)
    tables, pictures = {}, {}
    _dependence(frame, view, tables, pictures)
    _item_fit(view, tables, pictures)
    st.subheader("Madde Parametreleri")
    if result.get("latent_sd"):
        _note(f"Eğim 1'dir; örtük değişkenin standart sapması {result['latent_sd']:.3f} olarak kestirildi.")
    _table("Madde Parametreleri", result["items"])
    tables["Madde Parametreleri"] = result["items"]
    seed = {"sx2_seed": result["sx2"]["seed"]} if sort != BINARY and "seed" in (result["sx2"] or {}) else {}
    _exports(view, model, settings | seed | _software(result["fit"], sort), tables, pictures)
