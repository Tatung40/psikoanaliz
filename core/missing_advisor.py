"""Central deterministic missing-data advisor (no LLM/API). Recommends only methods the platform supports, never
diagnoses MCAR/MAR/MNAR, never imputes or deletes by itself, and never offers multiple imputation (no pooling).
"""
import pandas as pd

# Engine support per analysis route (prefix match on the page name). native=True: the estimator uses the observed
# responses directly (no imputation needed); False: the engine requires a complete matrix (verified refusal);
# None: not verified for this route. approval=True: the engine's own rule changes the score or the analysed sample, so
# the analysis waits for the user's explicit approval of that rule (ui.missing_advisor_view.global_panel).
_MIRT = dict(native=False, estimator="Python mirt marjinal ML (EM)", data="binary/polytomous",
             note="Python mirt adaptörü eksik yanıtı reddeder (doğrulanmış eksik veri politikası yok).")
_TOTAL = dict(native=False, estimator="KTK toplam puan motoru (core.scoring.calculate_total_scores)", data="any",
              note="Motorun kendi kuralı (doğrulandı): maddelerin en az %80'i yanıtlanmışsa yanıtlanan maddelerin toplamı alınır "
                   "(eksik yanıt toplamda 0 gibi etki eder), daha az yanıtta toplam puan hesaplanmaz.", approval=True)
_REL = dict(native=False, estimator="Güvenirlik motoru (core.reliability.compute_reliability_indices)", data="any",
            note="Motorun kendi kuralı (doğrulandı): eksik yanıtı olan satırları dışlar (tam kayıt); kullanılan N raporlanır.", approval=True)
_REFUSE = "Motor eksik yanıtı reddeder (doğrulandı); otomatik atama/silme yapılmaz."
ENGINES = tuple((p, _TOTAL) for p in ("4. Test İstatistikleri", "5. Madde Analizi", "6. Çeldirici Analizi",
                                      "8. Grup Bazlı Analizler", "9. Bilimsel Grafikler", "10. Raporlama")) + \
    (("7. Güvenirlik", _REL),) + tuple((p, _MIRT) for p in ("MTK: 1PL", "MTK: 2PL", "MTK: 3PL", "MTK: 4PL", "MTK: Karşılaştırma", "MTK: Python mirt")) + (
    ("MTK: RaschPy MFRM", dict(native=True, estimator="RaschPy RCL (ikili koşullu olabilirlik)", data="long",
                               note="Eksik puan satırları gözlenen puanlarla kestirilir ve raporlanır; atama gerekmez.")),
    ("MTK: Çok Yüzeyli Rasch", dict(native=True, estimator="R/TAM marjinal ML", data="long",
                                    note="Olabilirlik yalnız gözlenen puanlarla kurulur; eksik satırlar raporlanır.")),
    # Verified by targeted probes (tests/test_missing_advisor.py::test_registered_engine_probes).
    ("MTK: RSM", dict(native=True, estimator="RSM marjinal ML (core.irt_rsm)", data="ordinal",
                      note="Olabilirlik yalnız gözlenen yanıtlarla kurulur (MAR varsayımı); tamamen boş satırlar çıkarılır.")),
    ("MTK: GRM Formel DIF", dict(native=True, estimator="GRM DIF marjinal ML (core.grm_dif)", data="ordinal",
                                 note="Olabilirlik yalnız gözlenen yanıtlarla kurulur; eksiklik için MAR varsayılır.")),
    ("MTK: Çok Kategorili Formel DIF", dict(native=True, estimator="Çok kategorili DIF marjinal ML (core.polytomous_dif)",
                                            data="ordinal", note="Olabilirlik yalnız gözlenen yanıtlarla kurulur; eksiklik için MAR varsayılır.")),
    ("Boyutluluk ve Faktör Analizi", dict(native=False, estimator="Boyutluluk motoru (core.dimensionality)", data="any",
                                          note="Motorun kendi kuralı (doğrulandı): korelasyonlar ikili (pairwise) tam gözlemlerle "
                                               "hesaplanır; her madde çiftinin N'i farklı olabilir ve raporlanır.", approval=True)),
    ("Yerel Bağımsızlık ve Madde Uyumu", dict(native=False, estimator="Yerel uyum motoru (Python mirt + S-X²)", data="binary",
                                              note=_REFUSE)),
    ("MTK: Gözlenen Puan DIF", dict(native=False, estimator="Gözlenen puan DIF (core.dif_classical)", data="any", note=_REFUSE)),
    ("Çok Boyutlu MTK (MIRT)", dict(native=None, estimator="Çok boyutlu MTK (seçilen profile bağlı)", data="binary/polytomous",
                                    note="Eksik yanıt desteği seçilen native profilin arşivlenmiş kanıt kapısına bağlıdır; "
                                         "bütün MIRT modellerine genellenmez. SciPy M3PL/M4PL ve eksiksiz veri gerektiren "
                                         "diğer yolların ret kuralları korunur.")),
    ("Puanlayıcı Güvenirliği ve Uyum", dict(native=False, estimator="Puanlayıcı güvenirliği (core.rater_reliability)", data="any",
                                            note="Krippendorff alfa dışındaki tahminciler eksik puanı reddeder (doğrulandı).")),
)
# The local fit page takes 0/1 data to the binary engine above and all other data to core.local_fit_polytomous. That engine uses
# the observed responses; only S-X², which is built on the total score, needs complete responses.
_LOCAL_FIT = "Yerel Bağımsızlık ve Madde Uyumu"
_LOCAL_ORDERED = dict(native=True, estimator="Çok kategorili yerel uyum motoru (core.local_fit_polytomous)", data="ordinal",
                      note="Model kestirimi, Q3 ve LD yalnız gözlenen yanıtlarla hesaplanır (MAR varsayımı). S-X² ise eksiksiz yanıt "
                           "gerektirir: eksik yanıt varken verilmez; yalnız bu sayfadaki tam kayıt seçeneği açılırsa bütün maddeleri "
                           "yanıtlayan kişilerle hesaplanır (MCAR varsayımı).")
_LOCAL_NOMINAL = dict(native=True, estimator="Çok kategorili yerel uyum motoru (core.local_fit_polytomous)", data="nominal",
                      note="Sırasız kategorilerde NRM kestirimi ve LD yalnız gözlenen yanıtlarla hesaplanır (MAR varsayımı). Q3 ve S-X² "
                           "sıralı puan gerektirdiği için eksiklikten bağımsız olarak verilmez.")
REFERENCES = ("Little & Rubin (2019), Statistical Analysis with Missing Data (3rd ed.).",
              "Enders (2010), Applied Missing Data Analysis.",
              "Schafer & Graham (2002), Psychological Methods, 7(2), 147-177.")
HIGH_ITEM_RATE = .30
LISTWISE = ("Tam kayıt analizi (eksik satırları çıkar): MCAR yansızlık için yeterli bir koşuldur ama her durumda gerekli değildir; "
            "ör. regresyonda eksiklik yalnız tam gözlenen yordayıcılara bağlıysa tam kayıt kestirimleri yansız kalabilir. Bunun "
            "dışındaki MAR/MNAR durumlarında yanlı olabilir; her durumda örneklemi küçültür ve güç kaybettirir.")


def engine(page):
    for prefix, rec in ENGINES:
        if str(page).startswith(prefix):
            return rec
    return dict(native=None, estimator="doğrulanmadı", data="any",
                note="Bu analiz motorunun eksik veri desteği platformda doğrulanmamıştır.")


def data_type(x):
    """Classify observed values without turning labels/invalid tokens into missingness."""
    vals = pd.unique(x.stack().dropna())
    if not len(vals):
        return "unknown"
    numeric = pd.to_numeric(pd.Series(vals), errors="coerce")
    if numeric.isna().any():
        return "nominal"
    if set(numeric) <= {0, 1}:
        return "binary"
    if all(float(v).is_integer() for v in numeric) and len(vals) <= 7:
        return "ordinal"
    return "continuous"


def _engine_for(page, dtype):
    """The engine record of a page; the local fit page has one engine for 0/1 data and one for more than two categories."""
    if str(page).startswith(_LOCAL_FIT):
        return {"nominal": _LOCAL_NOMINAL, "ordinal": _LOCAL_ORDERED, "continuous": _LOCAL_ORDERED}.get(dtype, engine(page))
    return engine(page)


def _nominal_route(page):
    # Only explicit model routes establish nominal semantics for numeric codes.
    # A generic polytomous/MIRT/DIF page name does not identify its chosen model.
    return str(page) in ("MTK: Python mirt NRM", "MTK: NRM")


def advise(frame, columns, page):
    """Deterministic recommendation. Returns status, recommended method (a key of core.missing_imputation.METHODS or
    None), allowed methods with reasons, excluded methods with reasons, a pattern summary and references."""
    if not columns:
        raise ValueError("Madde sütunu seçilmedi.")
    # Missingness is a property of ORIGINAL values, never of numeric parsing.
    x = frame.loc[:, list(columns)]
    miss = x.isna(); n, k = x.shape; cells = int(miss.to_numpy().sum())
    dtype = "nominal" if _nominal_route(page) else data_type(x); eng = _engine_for(page, dtype)
    rows_any = int(miss.any(axis=1).sum()); rates = miss.mean()
    pattern = dict(n=n, k=k, missing_cells=cells, missing_pct=100 * cells / (n * k) if n * k else 0., rows_with_missing=rows_any,
                   row_loss_pct=100 * rows_any / n if n else 0., complete_rows=n - rows_any,
                   high_missing_items=[str(c) for c in rates[rates > HIGH_ITEM_RATE].index],
                   all_missing_items=[str(c) for c in rates[rates == 1].index], data_type=dtype)
    out = dict(page=page, columns=list(map(str, columns)), engine=eng, pattern=pattern, references=list(REFERENCES),
               value_type_note=("Nominal kategoriler sıralı başarı puanı değildir. Sayısal olmayan veya karışık değerler "
                                "etiket olarak korunur; yazım hatası, sayısal kodlama veya kayıp değer olduğu otomatik "
                                "varsayılmaz. Şema/kodlama araştırmacı tarafından doğrulanmalıdır."
                                if dtype == "nominal" else "Sayısal değerler kayıp mekanizmasını veya atama geçerliliğini belirlemez."),
               mechanism_note="Kayıp mekanizması (MCAR/MAR/MNAR) gözlenen veriden kesin olarak belirlenemez; öneri "
                              "mekanizma varsayımına duyarlıdır ve duyarlılık analizi önerilir.",
               multiple_imputation="Çoklu atama sunulmaz: bu analizde atanmış veri setlerinin sonuçlarını birleştirme "
                                   "(Rubin kuralları) desteği yoktur.")
    if cells == 0:
        return dict(out, status="none", recommended=None, allowed={}, excluded={},
                    reason="Seçilen sütunlarda kayıp veri yok; işlem gerekmez.")
    if eng["native"] is True and (dtype != "nominal" or eng["data"] == "nominal"):
        return dict(out, status="native", recommended="keep", allowed={"keep": eng["note"]}, excluded={},
                    reason=f"{eng['estimator']} eksik gözlemleri doğrudan işler; atamaya zorlanmaz. {eng['note']}")
    allowed, excluded = {}, {}
    sens = "Duyarlılık analizi seçeneği — potansiyel olarak yanlı (tek atama): "
    allowed["listwise"] = LISTWISE + f" Bu veride kayıp satır %{pattern['row_loss_pct']:.1f}; düşük kayıp oranı tek başına gerekçe değildir."
    if dtype == "nominal":
        allowed["mode"] = sens + ("en sık kategori; etiketleri korur, sıralama/mesafe varsaymaz; "
                                 "dağılımı tek kategoriye yığabilir ve belirsizliği küçültür.")
        excluded["median"] = "Nominal etiketlerde medyan için savunulabilir doğal sıralama yoktur."
        excluded["knn"] = "Nominal etiketlerde sayısal uzaklık veya kod ortalaması varsayılmaz; KNN desteklenmez."
    elif dtype in ("binary", "ordinal"):
        allowed["mode"] = sens + "en sık kategori; kategori yapısını korur ama dağılımı tek kategoriye yığar, ilişkileri zayıflatır ve standart hataları küçültür."
        allowed["knn"] = sens + ("KNN; ikili maddelerde 0,5 eşiğiyle yuvarlama onayı gerekir; " if dtype == "binary" else "KNN; ") + \
            "belirsizliği küçük gösterir."
        excluded["median"] = "Medyan sıralı/ikili kategorilerde kesirli değer üretebilir; kategori yapısını korumaz."
        if dtype == "ordinal":
            excluded["knn"] = "KNN sıralı kategorilerde kesirli değer üretebilir ve yuvarlama yalnız ikili maddede desteklenir."
            allowed.pop("knn")
    else:
        allowed["median"] = sens + "medyan; varyansı ve ilişkileri küçültür."
        allowed["knn"] = sens + "KNN; belirsizliği küçük gösterir."
        excluded["mode"] = "En sık değer sürekli puanlar için uygun değildir."
    if dtype == "binary":
        allowed["zero"] = ("0 puan: YALNIZ puanlama kuralınız atlanan yanıtı yanlış sayıyorsa (araştırmacı kararı). Bu bir "
                           "istatistiksel atama değil puanlama kararıdır; otomatik önerilmez.")
    else:
        excluded["zero"] = ("Nominal kategorilerde 0 yanlış yanıt veya boş değer değildir; 0 puan ataması desteklenmez."
                            if dtype == "nominal" else "0 ile doldurma yalnız ikili başarı testlerinde puanlama kuralı olarak savunulabilir.")
    if not eng.get("approval"):
        excluded["keep"] = f"{eng['estimator']} eksik yanıtla doğrudan (olabilirlik temelli) çalışmaz." if eng["native"] is False else \
            "Bu motorun eksik veri desteği doğrulanmadı; kayıpları koruyarak çalıştırma önerilmez."
    if dtype == "nominal" and eng["native"] is True:
        excluded["keep"] = "Bu motorun nominal etiketleri kayıp veriyle doğrudan işlemesi doğrulanmadı."
    if pattern["all_missing_items"]:
        excluded.update({m: "Tamamen boş madde(ler) var; önce bu maddeleri analizden çıkarın: " +
                         ", ".join(pattern["all_missing_items"]) for m in ("mode", "knn", "median") if m in allowed})
        for m in ("mode", "knn", "median"): allowed.pop(m, None)
    reason = (f"{eng['estimator']}: {eng['note']} " if eng["native"] is False else "Bu motorun eksik veri desteği doğrulanmadı. ") + \
             ("Bu analiz için platformda bilimsel olarak savunulabilir birincil yöntem (olabilirlik temelli/FIML veya birleştirmeli "
              "çoklu atama) desteklenmiyor; bu nedenle önerilen birincil yöntem yoktur. Aşağıdaki seçenekler varsayımlarıyla "
              "birlikte sunulur; atama seçenekleri yalnız duyarlılık analizi içindir.")
    if dtype == "nominal" and eng["native"] is True:
        reason = ("Motorun sayısal puanlardaki kayıp veri desteği nominal etiketlere taşınamaz. "
                  "Nominal şema doğrulanmalı; izin verilen işlemler yalnız tam kayıt ve en sık kategori duyarlılık analizidir. " + reason)
    if eng.get("approval"):
        reason += (" Motorun kendi kuralı puanlamayı veya örneklemi değiştirdiği için analiz, bu kuralı açıkça onaylamanızı "
                   "ya da Kayıp Veri İşlemleri'nde bir yöntem seçmenizi bekler.")
    if pattern["high_missing_items"]:
        reason += f" %{100 * HIGH_ITEM_RATE:.0f}'dan fazla kayıp: {', '.join(pattern['high_missing_items'])} (madde düzeyinde inceleyin)."
    return dict(out, status="action", recommended=None, approval=bool(eng.get("approval")), allowed=allowed, excluded=excluded, reason=reason)


def method_label(method):
    return {"keep": "Kayıpları koru (motor doğrudan işler)", "listwise": "Tam kayıt analizi (eksik satırları çıkar)",
            "zero": "0 puan (puanlama kuralı)", "mode": "En sık kategori ile tek atama", "median": "Medyan ile tek atama",
            "knn": "KNN ile tek atama", "regression": "Regresyon ataması", "em": "EM koşullu ortalama ataması"}.get(method, str(method))
