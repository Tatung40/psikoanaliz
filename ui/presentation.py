"""Global presentation layer: clean user-facing screens and ordinary result exports.

Installed once per script run (app.py). Wraps st.info / st.success / st.warning / st.caption / st.markdown,
st.expander and st.dataframe / st.table at the presentation boundary only:
- sentences that carry certification narratives, validation paths, engine/solver/tolerance internals, withholding
  explanations or provenance are not rendered (the full text is listed in docs/UI_TECHNICAL_NOTES.md, generated
  from the sources by tools/ui_technical_notes.py);
- actual errors, nonconvergence and indispensable result-specific limitations are kept; generic success narratives are hidden; st.error is never touched;
- certification and developer-state labels are not public result content; scientific gates still determine whether
  a result exists, while actual failures keep one natural actionable notice;
- headings are shortened (engine names, θ suffixes);
- status, engine, convergence and other developer columns are dropped; a repeated method or model column is dropped only
  when it is constant and therefore carries no row-level result information;
- an explanation that repeats on every row is written once under the table; values that vary, comparison tables and
  reasons for missing results stay in the table.
Statistical engines, gates, raw data and reproducibility records are unchanged; a refused output is still never produced.
"""
import re
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import pandas as pd
import streamlit as st

UNCERTIFIED_LABEL = "Bu sonuç betimsel olarak yorumlanmalıdır; çıkarımsal karar için kullanılmamalıdır."
LABEL = re.compile(r"NOT CERTIFIED|EXPERIMENTAL|LIMITED EVIDENCE|PARTIAL\b|UNVERIFIED|\bDeneysel\b|keşifsel|doğrulanmamış")
TECH = re.compile(
    r"(?i:sertifik|certif|withheld|generated|unverified|unsupported|not executed|kanıt durumu|kanıt denetim|eşdeğerlik|"
    r"iddia(sı)? (edilmez|yok)|sayısal kanıt|doğrulanmadı|kanıta dayanır|\bKanıt:|protokol|simülasyon|bilimsel kullanım sınır|PDF bu oturumda|RaschPy|doğrulama (kapısı|durumu|kapsamı)|doğrulanmış api|bağımsız (bilimsel )?(doğrula|referans|eşleştirme)|"
    r"doğrulama:|doğrulaması|sayısal (uyum|uygulama doğrulaması|olarak başarısız)|monte carlo|geri kazanım|kapsama kanıtı|fikstür|fixture|"
    r"validation/|github|\bcommit\b|\.py\b|\.json\b|\.md\b|Dockerfile|packages\.txt|requirements-repro|\bPR ?#?\d|\b[0-9a-f]{12,40}\b|"
    r"R mirt|(?-i:\bR TAM\b|\bTAM\b|FACETS)|FACETS|equateMultiple|kequate|\bplink\b|lavaan|GeneralizIT|Pingouin|Plotly|fit_mirt|public .*API|"
    r"\bAPI\b|kütüphane|\bmotor(u|lar|ları)?\b|\bv\d+(\.\d+)+|\b\d+\.\d+\.\d+\b|sonuç ekranı sürümü|nine-model|"
    r"\btol\b|tol=|tolerans|max_iter|n_quadpts|düğüm|quadrature|gauss.hermite|\bGH\d+|çözücü|nlminb|BFGS|"
    r"\bP\d-C\d\b|\bN\d{3,}/J\d+|\bB\d{1,2}\b|yerel R|derlenecek|"
    r"(verilmez|sunulmaz|gösterilmez|üretilmez|eklenmez|kapalı(dır)?)\s*[.;]?\s*$)")
KEEP = re.compile(
    r"(?i:yükle|seçin|seçilmemiş|sütun|eksik|kayıp|katılımcı|yakınsa(ma(d|yan|ölçüt| ölçüt|yı)|madı|mıyor)|değişti|yeniden (hesapla|başlat|çalıştır)|"
    r"başarısız|üretilemedi|hesaplanamadı|hesaplanmadı|alınamadı|yapılamadı|oluşturulamadı|gösterilemiyor|hazırlanamadı|seyrek|sınırında|"
    r"sınır dışı|tamamlandı|uygulandı|geçersiz|tekil|negatif|pozitif tanımlı|bulunamadı|gerekli|dışarıda|dışlan|redded|"
    r"rapor hatası|hata nedeniyle|kesin sonuç olarak|döndürmedi|hesaplayamadı|kontrol ediliyor|onaylanan|gizlilik)")
INTERNAL = re.compile(r"(\b(?:core|ui|reports)\.\w+|\b[A-Z]\w*(?:Result|Error|Exception)\b|\bpython_mirt\b|"
                      r"serializ|no faithful public|@attr|Traceback|\bspec_model\b|Teknik ayrıntı)")
STRONG = re.compile(r"(?i:sertifik|not validated|sayısal kanıt|iddiası? yok|doğrulama kanıtı|bağımsız bilimsel doğrulama|kanıt yalnız incelenen koşullar|not certified|certif|withheld|not executed|generated|unverified|validation/|github|requirements-repro|eşdeğerlik)")
FAIL = re.compile(r"(?i:yakınsamadı|yakınsamayan|yakınsamamış|yakınsama ölçütünü sağlamadı|başarısız|üretilemedi|oluşturulamadı|(?<!standart )\bhata)")
# Person scores: the check of the numerical integration, shown whole. Without its first half it read like a data warning.
PERSON_NOTE = "Yetenek değerleri kanıtlanmış hata sınırlı integralle denetlenir, 1e-6’dan fazla sapan değer değiştirilir."
PRE = [(re.compile(p), r) for p, r in (
    (r"(?:mirt\.fscores GH61 değerleri|GH241 koşullu posterior), kanıtlanmış hata sınırlı integralle denetlenir; "
     r"1e-6’dan fazla sapan değer değiştirilir\.", PERSON_NOTE),
    (r"^Bilimsel kullanım sınırı:\s*", ""), (r"\s*\(mirt varsayılan önselleri\)", ""),
    (r"\s*Kanıt:.*?\)\.(?=\s|$)", ""), (r"\s*Normal olmayan θ dağılımında hata belirgin biçimde artar\.", ""),
    (r"\s*—\s*gerçek araştırma verisi veya bilimsel sertifika değildir", " — gerçek araştırma verisi değildir"),
    (r"Kütüphane bu model için madde uyum tablosu döndürmedi", "Bu model için madde uyum tablosu alınamadı"),
    (r"Kütüphane madde uyumu hesaplayamadı", "Madde uyumu hesaplanamadı"),
    (r"\s*bu sürümde desteklenmiyor:\s*dört yüzeyli doğrulama[^.]*\.", " desteklenmiyor."),
    (r"\bRaschPy yalnız\b", "Bu analiz yalnız"), (r"Sınırlı SLSQP yalnız yerel optimumdur", "Bulunan tasarım yerel optimumdur"),
    (r"\bR profil-olabilirlik\b", "profil-olabilirlik"), (r"\|\s*Motor:[^|\n]*\|\s*", "| "), (r"\s*\|\s*Motor:[^|\n]*$", ""), (r"\bMotorun\s+", ""))]
SCRUB = [(re.compile(p), r) for p, r in (
    (r"\b(UNSUPPORTED|NOT CERTIFIED|EXPERIMENTAL|LIMITED EVIDENCE|GENERATED / UNVERIFIED)\s*[—:-]\s*", ""),
    (r"\bPython mirt\s+analizi\b", "Analiz"), (r"\bPython mirt\s+(Wright Map|kestirimi?)\b", r"\1"), (r"(?i)\bkütüphane(si)?\s+", ""),
    (r"\bPython mirt katsayılarından", "model katsayılarından"), (r"\bPython mirt itemfit:\s*", ""), (r"\s*\((Python mirt )?fscores\)", ""),
    (r"(?i)\bkütüphanenin\s+", ""), (r"\bmotor kuralı", "kural"),
    (r"\s*\((Python mirt|Plotly|Pingouin)\)", ""), (r"\bPython mirt\s*[—-]?\s*", ""), (r"^\s*:\s*", ""))]
HEADINGS = [(re.compile(p), r) for p, r in (
    (r"\s*\((θ|Python mirt|Plotly|Pingouin|R mirt[^)]*|politomöz|dikotomöz)\)", ""),
    (r"Python mirt Kütüphanesi\s*[—-]\s*(.+?)\s*$", r"\1 Modeli"), (r"\bPython model\b", "Model"),
    (r"Akademik MTK:\s*Python mirt\s+(\S+)\s+Raporu", r"Akademik Rapor (\1)"), (r"Madde uyumu\s*[—-]\s*Python mirt itemfit", "Madde Uyumu"),
    (r"\s*[—-]\s*Python mirt\b[^#\n]*$", ""), (r"\bPython mirt( Kütüphanesi)?\s*[—-]?\s*", ""), (r"\bB1[0-9]\s+", ""),
(r":\s*Çift Motor ve ", ": "), (r"\s+Motoru\b", ""))]
STATUS_COLS = ("Bilimsel durum", "Kanıt durumu", "Kanıt", "Sertifika", "Sertifika durumu", "Doğrulama", "Doğrulama durumu",
               "Bilimsel sertifika (kapsamlı)", "Kullanım durumu", "Usage status")
TECHNICAL_RESULT_COLS = ("Motor", "Engine", "Engine version", "Motor sürümü", "Runtime", "Çalışma zamanı",
                         "Yakınsama", "Converged", "Iterasyon", "İterasyon", "Iterations", "Yineleme",
                         "Source SHA", "Source SHA256", "source_sha256", "Hash", "Sürüm")
REPEATED_METHOD_COLS = ("Yöntem", "Method", "Kestirim", "Estimation", "Kestirim yöntemi", "Estimation method")


def _base_field(value):
    """Canonical presentation label only; never inspect or rewrite cell values."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", str(value or "")).strip().casefold()


_ALWAYS_DROP = frozenset(_base_field(x) for x in STATUS_COLS + TECHNICAL_RESULT_COLS)
_METHOD_FIELDS = frozenset(_base_field(x) for x in REPEATED_METHOD_COLS)


def _constant_public_column(values):
    seen = {str(v).strip() for v in values if v is not None and str(v).strip() and str(v).strip().casefold() != "nan"}
    return len(seen) <= 1


def _repeated_method(field, values):
    # "Kestirim" also labels the actual numeric estimate, including in
    # one-row tables and in Word/CSV where the values are already text.
    values = list(values)
    if not _generalizability_page() and _base_field(field) in _fields("Kestirim", "Estimation"):
        return bool(values) and all(re.fullmatch(r"(?:ML|MML|MAP|EM|MLE|WLE|EAP|REML)", str(v).strip())
                                    for v in values) and _constant_public_column(values)
    return _constant_public_column(values)


def _export_method(header, field):
    if field in ("Kestirim", "Estimation") and ("Klasik ML model seçimi" in header or "Model" in header):
        return True
    # The selected scoring rule belongs to each exported ability estimate.
    return (field in ("Yöntem", "Method") and
            ({"Birey", "Yetenek (θ)"} <= set(header) or
             {"Person", "Ability (θ)"} <= set(header)))


# Descriptive columns covered by the same rule. Names are canonical (Turkish) and exported (English).
_fields = lambda *names: frozenset(_base_field(x) for x in names)
_MODEL_FIELD = _fields("Model")
_ROW_FIELDS = _fields("Birey", "Person", "Madde", "Item", "Çapa", "Anchor")      # one row per person, item or anchor
_MODEL_SUBJECT = _fields("LogLik", "AIC", "BIC", "AICc", "SABIC", "p")          # fit or test under a model: it identifies the result
_STATE_FIELDS = _fields("Durum", "Status", "İşlem durumu", "Execution status", "Hesaplama durumu", "Calculation status")
_RESULT_FIELDS = _ROW_FIELDS | _fields("İstatistik", "Statistic", "Katsayı", "Coefficient", "Puan", "Score",
                                       "Değişken", "Variable", "Parametre", "Parameter", "Yöntem", "Method",
                                       "Puanlayıcı", "Rater", "Grup", "Group")
_CODE_FIELDS = _fields("Tanı kodu", "Diagnostic code")
_LIMIT_FIELDS = _fields("Sınırlılık", "Limitation")
_REPEATED_SUMMARY = _fields("Birey kestirimi", "Global · Kestirim", "Global · Model")
_NOTE_FIELDS = _fields("Belirsizlik türü", "SH yöntemi", "Sınırlılık")
_DEVELOPER_STATE = re.compile(r"(?:IMPLEMENTED|LIBRARY TESTED|(?:NOT )?CERTIFIED|EXPERIMENTAL|UNVERIFIED)"
                              r"(?:\s*/\s*(?:IMPLEMENTED|LIBRARY TESTED|(?:NOT )?CERTIFIED|EXPERIMENTAL|UNVERIFIED))*")
_COMPUTED = re.compile(r"(?:Hesaplandı|Computed)\b")
# Routine execution metadata, never substantive categories or statistical decisions.
_ROUTINE_STATE = re.compile(r"(?i)^(?:hesaplandı|computed|çalıştı|başarılı|success(?:ful)?|completed|tamamlandı|analiz edildi)"
                            r"(?:\s*[;—-]?\s*(?:madde kestirimlerine koşullu|maddelere koşullu|gözlenen form toplamına koşullu|conditional on item estimates|conditional on items|conditional on the observed form total)"
                            r"(?:\s*\((?:kesin olabilirlikle|exact likelihood)\))?)?$")
_CONDITIONAL_STATE = re.compile(r"(?i)madde kestirimlerine koşullu|maddelere koşullu|conditional on item estimates|conditional on items")
_FORM_STATE = re.compile(r"(?i)gözlenen form toplamına koşullu|conditional on the observed form total")


def _generalizability_page():
    # Preserve the existing presentation rules for this independently maintained module.
    try:
        return st.session_state.get("nav_page") == "Genellenebilirlik Kuramı (G ve D Çalışmaları)"
    except (AttributeError, RuntimeError):
        return False


def _routine_state(values):
    values = [str(v).strip() for v in values]
    return bool(values) and all(_ROUTINE_STATE.fullmatch(v) or _CONDITIONAL_STATE.fullmatch(v)
                                or _FORM_STATE.fullmatch(v) for v in values)


def _status_note(values):
    # Keep the scientific conditioning statement, without a repeated execution-status column.
    notes = []
    values = list(values)
    if any(_CONDITIONAL_STATE.search(str(v)) for v in values):
        notes.append("Birey puanı belirsizliği madde kestirimlerine koşulludur.")
    if any(_FORM_STATE.search(str(v)) for v in values):
        notes.append("Gözlenen form toplamına koşullu puanlar hesaplandı.")
    return " ".join(notes) or None


def _repeated_text(values):
    """The one text shared by every row of a table with several rows; otherwise None."""
    values = [str(v).strip() if v is not None else "" for v in values]
    return values[0] if len(values) > 1 and values[0] and values[0].casefold() != "nan" and len(set(values)) == 1 else None


def _descriptive_indices(header, column, *, export=False, word=False):
    """Repeated descriptive columns. ``column(i)`` returns the values of one column.

    Standalone person-score files keep the model and scoring rule. A failure or
    row-specific qualification is never inferred from a success prefix."""
    names = [_base_field(x) for x in header]
    present, drop = set(names), []
    rows = bool(present & _ROW_FIELDS)      # never judge a user's own table by the names of its columns
    for i, key in enumerate(names):
        if key in _CODE_FIELDS:
            hide = bool(present & _LIMIT_FIELDS)
        elif key in _STATE_FIELDS:
            values = [str(v).strip() for v in column(i)]
            old_state = rows and key in _fields("Durum", "Status")
            hide = old_state and bool(values) and all(_DEVELOPER_STATE.fullmatch(v) for v in values)
            if _generalizability_page():
                hide = hide or (old_state and not export and bool(_COMPUTED.match(_repeated_text(values) or "")))
            elif present & _RESULT_FIELDS:
                if not export and present & _NOTE_FIELDS and _repeated_text(values) in (
                        "Hesaplandı; koşullu", "Computed; conditional"):
                    hide = True
                # CSV has no cell comments. Standalone CSV and XLSX must keep
                # identical conditioning metadata alongside uncertainty values.
                if _routine_state(values):
                    note = _status_note(values)
                    standalone = export and not word and bool(present & {"sh", "se", "ss", "sd"})
                    hide = not note or (not standalone and
                                        len({bool(_CONDITIONAL_STATE.search(v)) for v in values}) == 1 and
                                        len({bool(_FORM_STATE.search(v)) for v in values}) == 1)
        elif key in _MODEL_FIELD:
            hide = ((word or not export) and rows and not present & _MODEL_SUBJECT
                    and _repeated_text(column(i)) is not None)
            if not _generalizability_page() and rows and not present & _MODEL_SUBJECT:
                if not any(f in ("Yöntem", "Method") and _export_method(header, f) for f in header):
                    hide = hide or _repeated_text(column(i)) is not None
        else:
            hide = not export and key in _REPEATED_SUMMARY and _constant_public_column(column(i))
        if hide:
            drop.append(i)
    return drop


_CONVERGENCE = _fields("Yakınsama", "Converged")
_POSITIVE = {"true", "evet", "yes", "yakınsadı", "converged"}


def _retain_diagnostic(field, values, *, export):
    if _base_field(field) not in _CONVERGENCE or _generalizability_page():
        return False
    states = {str(value).strip().casefold() for value in values}
    # A uniform failure is a single note on screen. Standalone files must
    # carry the flag. Unknown diagnostics (including numeric codes) stay intact.
    return bool(states - _POSITIVE) and (export or states != {"false"})


def _drop_indices(header, rows=(), *, export=False, word=False):
    """Columns hidden in ordinary results. Varying scientific methods remain visible."""
    drop = _descriptive_indices(header, lambda i: [row[i] for row in rows if i < len(row)], export=export, word=word)
    for i, field in enumerate(header):
        key = _base_field(field)
        if key in _ALWAYS_DROP:
            if _retain_diagnostic(field, (row[i] for row in rows if i < len(row)), export=export):
                continue
            drop.append(i)
        elif key in _METHOD_FIELDS and not (export and _export_method(header, field)) and _repeated_method(field, (row[i] for row in rows if i < len(row))):
            drop.append(i)
    return sorted(set(drop))


TECH_EXPANDERS = re.compile(r"(?i)(bilimsel kapsam|doğrulama kapsamı|kanıt durumu|destek matrisi|teknik ayrıntı|kestirim özeti|quadrature|"
                            r"gerçek destek|nasıl hazırlamalı|ne demek|gerekçesi|"
                            r"üretici parametreler|veri sözlüğü)")
# Presentation narratives (model definitions, parameterization, output menus, generic comparison instructions,
# verification/engine provenance). Dropped sentence-wise on screens and in academic DOCX; never applied to errors,
# blocking/convergence messages or policy-protected notices. General method text lives in the user guide.
NARRATIVE = re.compile(
    r"(?i:^\s*(?:Rasch|1PL|2PL|3PL|4PL)\s*:\s|\ba\s*=\s*1\s*;|θ\s*~\s*N\(0,\s*1\)\.?$|serbest-σ Rasch|aynı ölçek değildir|"
    r"^\s*Çıktılar\s*:|^\s*Varsayılan(:| seçimler)|Seçimler (yalnızca|hesaplamayı)|Bu kutucuklar yalnızca|^\s*ICC/IIF/TIF:|^\s*Kaynak:\s*v|"
    r"^\s*\d+ yöntem\.$|Yalnızca bu oturumda aynı madde verisi|Karşılaştırma için aynı veriyle en az|AIC/BIC karşılaştırması .MTK: Karşılaştırma|"
    r"Dört modeli aynı veriyle kestirmek|klasik ML AIC/BIC karşılaştırmasına dahil edilmez|^\s*Tek boyutlu ikili MTK \||marjinal (ML|maksimum olabilirlik) \(EM\)|"
    r"^\s*Andrich \(1978\) RSM:|^\s*a: ayırt edicilik; b:|^\s*Wald: mevcut eşzamanlı|^\s*ML: marjinal logLik|^\s*Sıralı kategoriler: GRM|"
    r"sıkı referans|bağımsız bilimsel geçerli|doğrulanmış bulgu|bağımsız özdeşlik denetim|doğrulanmış ortak çok gruplu|dört yüzeyli doğrulama|"
    r"doğrulama tamamlandı|bağımsız bilimsel geçerliği|bağımsız bilimsel doğrulama|kanıt yalnız incelenen koşullar|θ\s*~\s*N\(0,\s*1\)|^\s*Bu eğriler doğrudan kestirilen modelin olasılık|^\s*Her istatistiğin sınıfı|"
    r"^\s*İkili ve çok kategorili MTK analizleri öncesinde bilimsel ön kontrol|sayfanın üstündeki ortak Örnek Veri Setleri bölümündedir|formel DIF veya parametre GA üretmez|^\s*Düşük AIC/BIC göreli uyum|ortak-serbest-a 1PL desteklenmiyor|^\s*Ortak serbest a 1PL değildir)")
NARRATIVE_FORCE = re.compile(   # provenance/parameterization notes even when they mention convergence
    r"(?i:^\s*Veri \*\*uzun biçimde\*\* olmalıdır|\bR mirt\b|sıkı referans|Varsayılan D4 ayarları|^\s*1PL Lord: ayrı Rasch|^\s*2PL Lord: ML \+ Oakes|^\s*NRM yalnız Oakes SH|"
    r"^\s*MAP: logposterior değişimi|Küçük grid önerilmez|^\s*Bu sayfa PCM değildir|PCM yalnızca iç içe model karşılaştırmasında alternatif|"
    r"belgelenmiş eşitlik kısıtı|sekmesinde a=1 sabittir|^\s*\*\*Kestirim:\*\* RaschPy|^\s*\*\*Desteklenmeyen özellikler\*\*)")
NARRATIVE_KEEP = re.compile(r"(?i:yakınsama(dı|yan|mış| ölçütünü sağlamadı)|yakınsamadı|başarısız|\bhata|üretilemedi|oluşturulamadı|"
                            r"hesaplanamadı|geçersiz|reddedil)")
# Generic success and method definitions do not belong below analysis results.
SUCCESS_NARRATIVE = re.compile(
    r"(?i:^\s*(?:[#*✅\s]*)(?:Kestirim|Analiz|İşlem|Model)(?: başarıyla)? yakınsa(?:dı|mıştır)[.;!]?|"
    r"^\s*(?:Kestirim|Analiz)(?: başarıyla)? tamamlandı[.;!]?|^\s*Rapor hazır[.!]?$|"
    r"^\s*Yakınsama (?:sağlandı|başarılı)[.!]?$|^\s*(?:Rasch|Python mirt|[1-4]PL)?\s*analizi tamamlandı.*$)")
OWNER_NARRATIVE = re.compile(
    r"(?i:^\s*[abcd]\s*:\s*(?:ayırt|ayır|güçlük|tahmin|alt asimptot|üst asimptot)|"
    r"^\s*EAP\b.*(?:posterior ortalama|posterior mean|beklenen sonsal)|^\s*N\(0,\s*1\) EAP\b|"
    r"^\s*Belirsizlik ölçüsüdür[.!]?$|"
    r"^\s*(?:Posterior (?:SD|SS)|SH\(θ\)).*(?:standart sapma|belirsizlik ölçüsü|posterior SS)|"
    r"^\s*SEM\(θ\)\s*=|^\s*(?:AIC/BIC|ML karşılaştırması).*(?:karşılaştır|küçük|düşük|aynı veri)|"
    r"^\s*(?:GRM|PCM|GPCM|RSM|NRM)\s*:\s|^\s*Çıktılar ayrı kaydedildi|"
    r"^\s*(?:Motor|Çözücü|Quadrature)\s*:|^\s*Python mirt\s+\d+\.\d)")
_FLAG = "__presentation__"


_PROTECTED = None


def protected():
    """Policy-mandated notices (string constants of core/*policy*.py) are scientific gates: always shown verbatim."""
    global _PROTECTED
    if _PROTECTED is None:
        import importlib
        from pathlib import Path
        found = set()
        for f in (Path(__file__).resolve().parents[1] / "core").glob("*policy*.py"):
            try:
                mod = importlib.import_module(f"core.{f.stem}")
            except Exception:
                continue
            found |= {v for k, v in vars(mod).items() if k.isupper() and isinstance(v, str) and len(v) > 30}
        _PROTECTED = frozenset(found)
    return _PROTECTED


def short_status(value):
    s = str(value)
    if re.search(r"WITHHELD|KAPSAM DIŞI|OUT OF SCOPE", s):
        return "Sunulmaz"
    if re.search(r"EXPERIMENTAL|Deneysel", s):
        return "Deneysel"
    if re.search(r"LIMITED", s):
        return "Sınırlı kanıt"
    if re.search(r"NOT CERTIFIED|PARTIAL|UNVERIFIED|GENERATED|NOT EXECUTED|doğrulanmamış", s, re.I):
        return "Doğrulanmamış"
    return ""


def _sentences(text):
    return [p for p in re.split(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9*•⛔✅'\"%\[])|(?<=;)\s+", text) if p.strip()]


def clean(text, kind="info"):
    """Return (rendered text or None, needs_uncertified_label)."""
    s = str(text)
    if SUCCESS_NARRATIVE.fullmatch(s.strip().strip("*_# ")) and not NARRATIVE_KEEP.search(s):
        return None, False
    if s.strip() in protected():
        return s, False
    if kind == "markdown":
        if s.lstrip().startswith("#"):
            return heading(s), False
        for pat, rep in PRE:
            s = pat.sub(rep, s)
        strong = re.search(r"(?i)sertifik|certif|withheld|eşdeğerlik kanıtı|validation/|NOT EXECUTED|UNVERIFIED", s)
        if strong and not KEEP.search(s):
            return None, bool(LABEL.search(s))
        if not (strong or INTERNAL.search(s) or NARRATIVE.search(s) or NARRATIVE_FORCE.search(s) or OWNER_NARRATIVE.search(s)):
            return s, False
        lines, label = [], False
        for line in s.split("\n"):
            if STRONG.search(line) or INTERNAL.search(line) or LABEL.search(line) or NARRATIVE.search(line) or NARRATIVE_FORCE.search(line) or OWNER_NARRATIVE.search(line) or SUCCESS_NARRATIVE.search(line):
                kept, lab = clean(line, "line")
                label = label or lab
                if kept is None:
                    continue
                line = re.match(r"\s*", line).group(0) + kept
            lines.append(line)
        out = "\n".join(lines)
        return (out if out.strip() else None), label
    if " | " in s:   # metadata strips: filter each segment
        parts = [clean(p, kind) for p in s.split(" | ")]
        out = " | ".join(p for p, _ in parts if p)
        return (out or None), any(l for _, l in parts)
    for pat, rep in PRE:
        s = pat.sub(rep, s)
    label, kept, dropped_first = False, [], False
    for i, sent in enumerate(_sentences(s)):
        if SUCCESS_NARRATIVE.search(sent) or OWNER_NARRATIVE.search(sent) and not NARRATIVE_KEEP.search(sent):
            dropped_first = dropped_first or not kept
            continue
        if LABEL.search(sent):
            label = True
        if INTERNAL.search(sent) and KEEP.search(sent):   # essential data rule with an internal identifier: scrub it
            sent = re.sub(r"\s*\([^()]*\b(?:core|ui|reports)\.\w+[^()]*\)|\s*\(doğrulandı\)", "", sent)
            sent = re.sub(r"\b(\w+ )?motoru(?=[:\s])", lambda m: (m.group(1) or "").rstrip(), sent)
        if NARRATIVE_FORCE.search(sent) or NARRATIVE.search(sent) and not NARRATIVE_KEEP.search(sent):
            dropped_first = dropped_first or not kept
            continue
        if INTERNAL.search(sent) or TECH.search(sent) and (not KEEP.search(sent) or (STRONG.search(sent) and not FAIL.search(sent))):
            dropped_first = dropped_first or not kept
            continue
        for pat, rep in SCRUB:
            sent = pat.sub(rep, sent)
        sent = _inline_status(sent) or ""
        if sent.strip(" .;:—-"):
            kept.append(sent)
    out = re.sub(r";$", ".", " ".join(kept).strip())
    if (dropped_first or out[:1] != s.lstrip()[:1]) and out[:1].islower():
        out = out[0].upper() + out[1:]
    out = re.sub(r"([.!?]\s+)([a-zçğıöşü])", lambda m: m.group(1) + m.group(2).upper(), out) if out != s.strip() else out
    if kind in ("caption", "info") and len(out) > 320 and not KEEP.search(out):
        out = ""   # long methodological paragraph -> documentation
    return (out or None), label


STATUS_INLINE = re.compile(r"[🟢🟡🔴⚪]?\s*\b(?:NUMERICALLY |SCOPED )?(?:NOT CERTIFIED|CERTIFIED|UNVERIFIED|PARTIAL|APPROVED|"
                           r"GENERATED / UNVERIFIED|EXPLORATORY)\b(?:\s*/\s*SCOPED\b)?")
R_PROVENANCE = re.compile(r"\s*;?\s*\bR [A-Za-z][\w.]* \d[\w.]*")


def _inline_status(sent):
    if not STATUS_INLINE.search(sent):
        return sent
    out = STATUS_INLINE.sub(lambda m: _short(m.group(0).strip("🟢🟡🔴⚪ ").replace(" / SCOPED", "")), sent)
    out = R_PROVENANCE.sub("", out)
    out = re.sub(r"(:)\s*(?:—\s*)?", r"\1 ", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return None if re.fullmatch(r"[\W\s]*(?:Bilimsel durum|Durum|Kapsam|DIF|DRF)?[\s:;.—-]*", out) else out


def results_only(markdown):
    """Generated narrative reports: keep headings, tables and data-specific sentences; drop generic method text."""
    out = []
    for line in str(markdown).split("\n"):
        raw = line.strip()
        if not raw or raw.startswith(("#", "|")):
            out.append(line); continue
        prefix = re.match(r"\s*(?:[-*]\s+|\d+\.\s+)?", line).group(0)
        kept = [x for x in _sentences(raw[len(prefix.strip()):].strip() if prefix.strip() else raw)
                if (keep(x) or (RESULT_NUMBER.search(x) and len(x) <= 220)) and not THEORY.search(x)
                and clean(x, "caption")[0] is not None]
        if kept:
            out.append(prefix + " ".join(kept))
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(out))
    # Headings left without content are dropped.
    blocks = re.split(r"(?m)^(?=#)", text)
    return "".join(b for b in blocks if not b.lstrip().startswith("#") or b.strip().count("\n") > 0).strip()


def heading(text):
    s = str(text)
    if not _generalizability_page():
        # Match complete labels only. Composite titles have their own
        # translations and may contain a parameter, method or scale.
        labels = {"politomöz": "Çok kategorili", "dikotomöz": "İki kategorili",
                  "bağlantılama": "Test Bağlama", "standart hata": "Standart Hata (SH)",
                  "güven aralığı": "Güven Aralığı (GA)"}
        label = s.lstrip("# ").strip()
        if label.casefold() in labels:
            s = s.replace(label, labels[label.casefold()], 1)
    for pat, rep in HEADINGS:
        s = pat.sub(rep, s)
    return re.sub(r"^(\s*#*\s*(?:[^\w\s]\s*)?)([a-zçğıöşü])", lambda m: m.group(1) + m.group(2).upper(), s)


# Box policy (post-analysis screens show results, tables, charts, interpretations and downloads only):
# - BLOCKING (non-convergence, failed/refused analysis, missing input) -> one actionable st.warning;
# - other kept info/warning text is a result limitation or data state -> plain-text caption, no coloured box;
# - st.success -> plain caption only for convergence/data-operation state, otherwise not rendered;
# - st.error is never touched.
BLOCKING = re.compile(
    r"(?i:yakınsa(ma(dı|yan|mış| ölçütünü sağlamadı)|madı|mıyor)|başarısız|(?<!standart )\bhata(sı|lar)\b|hata nedeniyle|hata oluştu|üretilemedi|hesaplanamadı|"
    r"hesaplanmadı|alınamadı|yapılamadı|oluşturulamadı|hazırlanamadı|bulunamadı|geçersiz|redded|tekil|yükleyin|seçin|seçilmemiş|"
    r"gerekli|en az|değişti|yeniden (hesapla|başlat|çalıştır)|kullanılamıyor|durduruldu|çalıştırılamadı|kesin sonuç olarak sunulmaz)")
STATE = re.compile(r"(?i:tamamlandı|uygulandı|kaydedildi|yüklendi)")
# Generic method statements that merely contain a blocking-looking word ("seçin", "geçersiz", "hata") are theory, not blocks.
THEORY = re.compile(r"(?i:\bdeğildir\b|varsayıl(?:ır|maz)\b|test eder\b|sıklıkla|olduğunda|şişebilir|kestirilir\b|\bI\. Tip\b|"
                    r"belirgin biçimde|anlamına gelir|\bmodeller\b|DIF'i değil|^\s*Amaç/model:|doğrulamaz\b|yansıtır\b|evrensel eşik)")
_ORIG = {}

# Zero-theory policy: a non-blocking box/caption survives only when it is (a) a withholding/validity statement
# about the shown result, (b) a data-specific statement carrying actual result numbers, or (c) app chrome.
WITHHOLD = re.compile(r"(?i:raporlanma(?:maktadır|z|dı)|raporlanmaz|yorumlanmamalı|gösterilmez|sunulmaz|üretilmez|üretilmedi|hesaplanmaz|kapalı(dır)?\b|withheld|yorumlanmalıdır|"
                      r"kullanılmamalıdır|karar için kullanıl|dışlandı|dışarıda bırakıldı|atlandı|kaldırıldı)")
RESULT_NUMBER = re.compile(r"(?<![\w(,.])[-−]?\d+[.,]\d+(?![\w)])|(?<![\w%])%\s?\d+[.,]\d+|\b\d+\s+(?:kişi|birey|madde|gözlem|katılımcı|satır|puanlayıcı|grup|kategori|hücre)\w*")
GENERIC = re.compile(r"[=√∑~≈]|(?i:\bdeğildir\b|\btanım|\bformül|\byorumlanır\b|\banlamına gelir|\bölçer\b|\bvarsayar\b|"
                     r"\bkullanılır\b|örnek seç|örnek veri|\bnasıl\b|ipucu|rehber|kılavuz)")
CHROME = re.compile(r"^\s*📍 Etkin sayfa:")
_MESSAGE_STATE = ContextVar("presentation_message_state", default=None)


def _message_state():
    """Deduplicate within this execution context, never across independent sessions."""
    state = _MESSAGE_STATE.get()
    if state is None:
        state = (set(), set())  # shown notices, essential notices
        _MESSAGE_STATE.set(state)
    return state


def essential(text):
    """Mark an indispensable, data-specific notice (actionable data state) so the zero-theory gate keeps it."""
    _message_state()[1].add(str(text))
    return text


def keep(text):
    """Zero-theory gate for non-blocking messages (captions, info, non-blocking warnings)."""
    t = text.strip()
    if CHROME.match(t) or t == UNCERTIFIED_LABEL:
        return True
    if THEORY.search(t):
        return False
    if len(t) <= 220 and WITHHOLD.search(t) and not re.search(r"(?i)\bnasıl\b|örnek", t):
        return True
    return bool(len(t) <= 220 and RESULT_NUMBER.search(t) and not GENERIC.search(t))


def route(kind, text):
    """'warning' | 'caption' | None: how a cleaned message is shown (zero-theory policy)."""
    if text.strip() == PERSON_NOTE:
        return "caption"
    if kind == "success":
        return "warning" if BLOCKING.search(text) and not SUCCESS_NARRATIVE.search(text) else None
    if kind in ("info", "warning", "caption"):
        if (FAIL.search(text) or BLOCKING.search(text)) and not THEORY.search(text):
            return "warning"
        if text.strip() in protected() and (WITHHOLD.search(text) or re.search(r"\bTARAMA\b", text)):
            return "caption"     # policy-mandated withholding/screening risk; not generic theory
        if kind == "warning" and len(text) <= 220 and KEEP.search(text) and not GENERIC.search(text) and not THEORY.search(text):
            return "caption"     # result-state warning (boundary, sparse, excluded cases) stays, as plain text
        return "caption" if keep(text) else None
    return kind


def _wrap_message(fn, kind):
    @wraps(fn)
    def call(self, body="", *args, **kwargs):
        shown, essential_notices = _message_state()
        if not isinstance(body, str):
            return fn(self, body, *args, **kwargs)
        if body in essential_notices:
            target = kind if kind in ("warning", "caption") else "caption"
            if (target, body) in shown:
                return None
            shown.add((target, body))
            return fn(self, body, *args, **kwargs) if target == kind else _ORIG[target](self, body)
        out, _label = clean(body, kind)
        if out is None:
            return None
        target = route(kind, out)
        if target is None or (target, out) in shown:
            return None              # zero-theory drop, or the same notice already shown in this run
        shown.add((target, out))
        if target == kind:
            return fn(self, out, *args, **kwargs)
        return _ORIG[target](self, out)
    setattr(call, _FLAG, True)
    return call


def _wrap_heading(fn):
    @wraps(fn)
    def call(self, body="", *args, **kwargs):
        return fn(self, heading(body) if isinstance(body, str) else body, *args, **kwargs)
    setattr(call, _FLAG, True)
    return call


def frame_note(data):
    """Internal status detector retained for tests/audits; it never creates a public badge."""
    if not isinstance(data, pd.DataFrame):
        return False
    cols = [c for c in data.columns if str(c) in STATUS_COLS]
    vals = data[cols].astype(str).agg(" ".join, axis=1) if cols else pd.Series(dtype=str)
    if data.shape[1] == 2 and data.iloc[:, 0].astype(str).isin(STATUS_COLS).any():
        vals = pd.concat([vals, data.loc[data.iloc[:, 0].astype(str).isin(STATUS_COLS)].iloc[:, 1].astype(str)])
    return bool(vals.map(short_status).ne("").any())


def clean_frame(data):
    """Return a presentation copy; canonical results are never mutated."""
    if not isinstance(data, pd.DataFrame):
        return data
    from reports.itemfit_presentation import itemfit_frame
    data = itemfit_frame(data)
    drop = _drop_indices(list(data.columns), list(data.itertuples(index=False, name=None)))
    notes = [(str(c), text) for i, c in enumerate(data.columns) if i not in drop and _base_field(c) in _NOTE_FIELDS
             for text in [_repeated_text(data.iloc[:, i])] if text and len(text) > 40]
    if not _generalizability_page():
        for i in drop:
            if _base_field(data.columns[i]) in _CONVERGENCE and not data.empty:
                if str(data.iloc[0, i]).strip().casefold() == "false":
                    notes.append(("", "Tablodaki kestirimler yakınsamadı."))
            if _base_field(data.columns[i]) in _STATE_FIELDS:
                note = _status_note(data.iloc[:, i])
                if note and not any(note == text or (_CONDITIONAL_STATE.search(text) and
                                                      _CONDITIONAL_STATE.search(note)) for _, text in notes):
                    notes.append(("", note))
    keep = [i for i, c in enumerate(data.columns) if i not in drop and str(c) not in dict(notes)]
    df = data.iloc[:, keep]
    if notes:
        df.attrs["presentation_notes"] = notes
    for c in df.columns:
        if str(c) in ("Yöntem", "Method") and (pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])):
            df = df.assign(**{c: df[c].map(_method_text)})
    return df


STATUS_WORDS = re.compile(r"\s*(?:—|-|:|\()?\s*\b(?:NUMERICALLY |SCOPED )?(?:NOT CERTIFIED|CERTIFIED|UNVERIFIED|APPROVED|"
                          r"PARTIAL|EXPERIMENTAL|LIMITED EVIDENCE|WITHHELD|GENERATED / UNVERIFIED|NOT EXECUTED|UNSUPPORTED)\b\)?")


def _method_text(value):
    if not isinstance(value, str) or not re.match(r"^(?:EAP|EAPsum|MAP|MLE|ML|MML|WLE|EM)\b", value):
        return value
    return re.sub(r"\s*(?:—\s*|\()(?:(?:NOT )?CERTIFIED|PARTIAL|EXPERIMENTAL|UNVERIFIED)\)?$", "", value).strip()


def _strip_status(v):
    out = STATUS_WORDS.sub("", v)
    return v if out == v else out.strip(" —-:;")


def _user_data(data):
    """Previews of the loaded responses are the user's own columns, whatever their names are."""
    if not isinstance(data, pd.DataFrame):
        return False
    return any(isinstance(raw, pd.DataFrame) and len(data.columns) and set(data.columns) <= set(raw.columns)
               for raw in (st.session_state.get(k) for k in ("raw_df", "scored_df")))


def _wrap_frame(fn):
    @wraps(fn)
    def call(self, data=None, *args, **kwargs):
        shown = data if _user_data(data) else clean_frame(data)
        out = fn(self, shown, *args, **kwargs)
        if isinstance(shown, pd.DataFrame):
            from ui.i18n import translate
            for name, text in shown.attrs.get("presentation_notes", ()):
                _ORIG["caption"](self, f"{translate(name)}: {translate(text)}" if name else translate(text))
        if isinstance(shown, pd.DataFrame) and shown.attrs.get("itemfit_presentation_note"):
            _ORIG["caption"](self, shown.attrs["itemfit_presentation_note"])
        return out
    setattr(call, _FLAG, True)
    return call


@contextmanager
def _discard(dg):
    holder = dg.empty()
    with holder.container():
        yield None
    holder.empty()


def _wrap_expander(fn):
    @wraps(fn)
    def call(self, label, *args, **kwargs):
        if isinstance(label, str) and TECH_EXPANDERS.search(label):
            return _discard(self)
        return fn(self, heading(label) if isinstance(label, str) else label, *args, **kwargs)
    setattr(call, _FLAG, True)
    return call


EXPORT_LABEL = re.compile(r"\b(?:NUMERICALLY |SCOPED )?(?:GENERATED / UNVERIFIED|EXPLORATORY|NOT CERTIFIED|CERTIFIED|UNVERIFIED|APPROVED|PARTIAL|"
                          r"EXPERIMENTAL|LIMITED EVIDENCE|WITHHELD|NOT EXECUTED)\b")


_SHORT = {"EXPLORATORY": "Keşifsel", "SCOPED": ""}


def _short(token):
    t = token.strip()
    return _SHORT.get(t) or short_status(t) if EXPORT_LABEL.fullmatch(t) or t in _SHORT else t


def _export_text(v):
    """Only cells that ARE status labels (optionally 'LABEL — note') change; arbitrary text is left as is.
    'LABEL — engine/validation note' keeps the status and drops the note; engine versions are never touched."""
    s = v.strip()
    head, sep, note = s.partition(" — ")
    parts = [p for p in re.split(r"\s*/\s*", head) if p]
    if parts and all(EXPORT_LABEL.fullmatch(p) or p in _SHORT or p in ("Doğrulanmamış", "Deneysel", "Sunulmaz", "Sınırlı kanıt") for p in parts):
        status = " / ".join(dict.fromkeys(x for x in (_short(p) for p in parts) if x))
        note = "; ".join(x for x in (seg.strip() for seg in note.split(";")) if x and not R_PROVENANCE.fullmatch(" " + x)) if sep else ""
        if note and not re.search(r"R mirt|Python mirt|eşlendi|doğrula|referans|fixture|fikstür", note):
            return f"{status} — {note}" if status else note
        return status
    if re.search(r"\(Python mirt [^()0-9]*\)", s):
        return re.sub(r"\s*\(Python mirt [^()0-9]*\)", "", v)
    return v


EXPORT_STATUS_FIELDS = frozenset(STATUS_COLS)
EXPORT_METHOD_FIELDS = frozenset(("Yöntem", "Method"))

def _export_record(row, header):
    out = list(row)
    for i, field in enumerate(header):
        if i < len(out) and field in EXPORT_STATUS_FIELDS:
            out[i] = _export_text(out[i])
        elif i < len(out) and field in EXPORT_METHOD_FIELDS:
            out[i] = _method_text(_export_text(out[i]))
    # Explicit key/value metadata, never arbitrary cells or user category text.
    if len(out) == 2 and out[0] in EXPORT_STATUS_FIELDS:
        out[1] = _export_text(out[1])
    return out


def _clean_csv(data):
    import csv
    import io
    binary = isinstance(data, bytes)
    text = data.decode("utf-8") if binary else data
    bom = text.startswith("\ufeff")
    raw = text[1:] if bom else text
    rows = list(csv.reader(io.StringIO(raw, newline=""), strict=True))
    if not rows:
        return data
    header, body = rows[0], rows[1:]
    drop = _drop_indices(header, body, export=True)
    cleaned = [_export_record(row, header) for row in body]
    if not drop and cleaned == body:
        return data
    keep = [i for i in range(len(header)) if i not in drop]
    rendered = [[row[i] if i < len(row) else "" for i in keep] for row in [header] + cleaned]
    ending = "\r\n" if "\r\n" in raw else "\n"
    out = io.StringIO(newline="")
    csv.writer(out, lineterminator=ending).writerows(rendered)
    result = ("\ufeff" if bom else "") + out.getvalue()
    if raw and not raw.endswith(("\n", "\r")):
        result = result.rstrip("\r\n")
    return result.encode("utf-8") if binary else result


def clean_export(data, mime):
    """Ordinary human-readable results only; raw data and reproducibility records stay intact."""
    try:
        if mime == "text/csv" and isinstance(data, (bytes, str)):
            return _clean_csv(data)
        if mime in ("text/markdown", "text/plain") and isinstance(data, (bytes, str)):
            return _clean_text_export(data)
        if mime and "wordprocessingml" in mime and isinstance(data, bytes):
            return _clean_docx(data)
        if mime and "zip" in mime and isinstance(data, bytes):
            return _clean_zip_results(data)
        if mime and "spreadsheetml" in mime and isinstance(data, bytes):
            import io
            from openpyxl import load_workbook
            wb = load_workbook(io.BytesIO(data))
            # Cross-sheet references also depend on the layout of plain sheets.
            if not _generalizability_page() and any(
                    sheet._charts or sheet.tables or any(c.data_type == "f" for c in sheet._cells.values())
                    for sheet in wb.worksheets):
                return data
            changed = False
            for ws in wb.worksheets:
                # Only plain result matrices are projected. Formula/chart/table/merged-cell
                # workbooks are preserved because shifting their cells can corrupt references.
                complex_sheet = bool(ws.merged_cells.ranges or ws._charts or ws._images or ws.tables)
                if not complex_sheet:
                    # Loaded cells are sufficient; iter_rows() can materialize a large sparse rectangle.
                    complex_sheet = any(cell.data_type == "f" for cell in ws._cells.values())
                if complex_sheet or ws.max_row < 1:
                    continue
                header = [ws.cell(1, ci).value for ci in range(1, ws.max_column + 1)]
                drop = _descriptive_indices(header, lambda i: [ws.cell(ri, i + 1).value for ri in range(2, ws.max_row + 1)],
                                            export=True)
                for i, field in enumerate(header):
                    key = _base_field(field)
                    if key in _ALWAYS_DROP:
                        if _retain_diagnostic(field, (ws.cell(ri, i + 1).value for ri in range(2, ws.max_row + 1)), export=True):
                            continue
                        drop.append(i)
                    elif key in _METHOD_FIELDS and not _export_method(header, field):
                        values = (ws.cell(ri, i + 1).value for ri in range(2, ws.max_row + 1))
                        if _repeated_method(field, values):
                            drop.append(i)
                # Delete adjacent columns as one block, right-to-left, to avoid repeatedly
                # shifting every populated cell in large result workbooks.
                groups = []
                for i in sorted(set(drop), reverse=True):
                    if groups and i == groups[-1][0] - 1:
                        groups[-1][0] = i
                    else:
                        groups.append([i, i])
                status_notes = [_status_note(ws.cell(ri, i + 1).value for ri in range(2, ws.max_row + 1))
                                for i in set(drop) if _base_field(header[i]) in _STATE_FIELDS
                                and not _generalizability_page()]
                for start, end in groups:
                    ws.delete_cols(start + 1, end - start + 1)
                    changed = True
                if any(status_notes):
                    from openpyxl.comments import Comment
                    from ui.i18n import translate
                    cell = ws.cell(1, 1)
                    note = translate(" ".join(dict.fromkeys(n for n in status_notes if n)))
                    if cell.comment:
                        note = cell.comment.text + "\n" + note
                    cell.comment = Comment(note, "EserPsychometrics")
                current_header = [ws.cell(1, ci).value for ci in range(1, ws.max_column + 1)]
                for i, field in enumerate(current_header, start=1):
                    if _base_field(field) not in _METHOD_FIELDS:
                        continue
                    for ri in range(2, ws.max_row + 1):
                        cell = ws.cell(ri, i)
                        if isinstance(cell.value, str):
                            value = _method_text(_export_text(cell.value))
                            if value != cell.value:
                                cell.value = value
                                changed = True
            if not changed:
                return data
            out = io.BytesIO(); wb.save(out); return out.getvalue()
    except Exception:
        return data
    return data


HTML_NOTE = re.compile(r"<\s*(?:div|b|br|p|span|em|h\d)\b|^\s*>\s*\[!|\$\\")
KEY_VALUE = re.compile(r"^[^:.;]{1,60}:\s*\S")
REFERENCE = re.compile(r"\(\d{4}[a-z]?\)\.")
NUMBERED = re.compile(r"^\d+(?:\.\d+)*\.?\s+[A-ZÇĞİÖŞÜ][^.]{0,78}$")
FUNCTIONAL_NOTE = re.compile(r"^Not\.\s*\d+ satır|^Ekranda raporlanan\b|^Tablo \d+|^Şekil \d+")


def docx_zero_theory(doc):
    """Academic Word: same zero-theory rule as the screens. Body sentences survive only when they are results
    (key: value lines, data-specific numbers), functional notes, blocking/failure or withholding statements.
    Headings left without content are removed. Tables, figures and their captions are untouched."""
    body = doc._element.body
    paragraphs = [p for p in doc.paragraphs if p._p.getparent() is body]
    removed, front = 0, True
    for i, par in enumerate(paragraphs):
        text, style = par.text.strip(), (par.style.name if par.style is not None else "")
        if style.startswith("Heading"):
            front = False
        if not text or style.startswith(("Heading", "Title", "Caption")) or par._p.xpath(".//w:drawing"):
            continue
        if front and len(text) <= 200 and not HTML_NOTE.search(text):
            continue                                   # title block / byline before the first section
        prev = paragraphs[i - 1] if i else None
        if prev is not None and prev.style is not None and prev.style.name == "Caption":
            continue                                   # table/figure title under "Tablo n"/"Şekil n"
        bare = re.sub(r"^Not\.\s*", "", text)
        if HTML_NOTE.search(text) or re.fullmatch(r"(?i)(?:Örneklem kapsamı ve dışlamalar|Kaynak analizdeki sınırlılıklar|Ekranda hesaplanmayan|"
                                                  r"Not\. Ekranda gösterilen aynı|Sayısal çıktı uydurulmadı)[^\n]*", text):
            drop = True
        elif (i == 0 or FUNCTIONAL_NOTE.match(text) or REFERENCE.search(text) or NUMBERED.match(text)
              or (len(text) <= 70 and not re.search(r"[.;!?]\s*$", text))
              or (re.search(r"\d", bare) and re.search(r"[:=|]", bare) and len(text) <= 200 and clean(text, "caption")[0] is not None)
              or (KEY_VALUE.match(bare) and len(bare) <= 160 and clean(bare, "caption")[0] is not None)):
            drop = False
        else:
            cleaned, _ = clean(text, "caption")
            drop = cleaned is None or (route("info", cleaned) is None)
        if drop:
            body.remove(par._p); removed += 1
    # Drop headings whose section became empty (next body element is another heading of same/higher level or end).
    children = list(body.iterchildren())
    def heading_level(el):
        if not el.tag.endswith("}p"):
            return None
        style = el.xpath("./w:pPr/w:pStyle/@w:val")
        m = re.match(r"(?i)heading\s*(\d)|başlık\s*(\d)", style[0]) if style else None
        return int(m.group(1) or m.group(2)) if m else None
    for i, el in enumerate(children):
        level = heading_level(el)
        if level is None:
            continue
        nxt = next((c for c in children[i + 1:] if not (c.tag.endswith("}p") and not "".join(c.itertext()).strip()
                                                         and not c.xpath(".//w:drawing"))), None)
        nlevel = heading_level(nxt) if nxt is not None else 0
        if nxt is None or nxt.tag.endswith("}sectPr") or (nlevel is not None and nlevel <= level):
            body.remove(el); removed += 1
    return removed


def _clean_docx(data):
    """Ordinary Word result: remove developer metadata while preserving values, figures and layout."""
    import io
    from docx import Document
    from docx.oxml.ns import qn
    doc = Document(io.BytesIO(data))
    theory_removed = docx_zero_theory(doc)
    changed = bool(theory_removed)
    body = doc._element.body
    for par in list(doc.paragraphs):
        label = par.text.split(":", 1)[0] if ":" in par.text else ""
        if (par._p.getparent() is body and _base_field(label) in _ALWAYS_DROP and
                not _retain_diagnostic(label, [par.text.partition(":")[2]], export=True)):
            body.remove(par._p); changed = True
    for table in doc.tables:
        if not table.rows:
            continue
        header = [c.text.strip() for c in table.rows[0].cells]
        rows = [[c.text for c in row.cells] for row in table.rows[1:]]
        drop = _drop_indices(header, rows, export=True, word=True)
        # Physical cell removal is safe only for a rectangular, unmerged result table.
        merged = bool(table._tbl.xpath(".//w:gridSpan | .//w:vMerge"))
        if drop and not merged:
            if not _generalizability_page():
                notes = [_status_note(row[i] for row in rows if i < len(row))
                         for i in drop if _base_field(header[i]) in _STATE_FIELDS]
                if any(notes):
                    from ui.i18n import translate
                    paragraph = doc.add_paragraph(translate(" ".join(dict.fromkeys(n for n in notes if n))))
                    table._tbl.addnext(paragraph._p)
            for row in table.rows:
                cells = row._tr.findall(qn("w:tc"))
                for i in sorted(drop, reverse=True):
                    if i < len(cells):
                        row._tr.remove(cells[i])
            grid = table._tbl.tblGrid
            if grid is not None:
                cols = grid.findall(qn("w:gridCol"))
                for i in sorted(drop, reverse=True):
                    if i < len(cols):
                        grid.remove(cols[i])
            changed = True
    selected = []
    for par in doc.paragraphs:
        if re.match(r"^\s*(?:Bilimsel durum|Sertifika durumu|Durum|Kapsam|DIF|DRF)\s*:", par.text):
            selected.append(par)
    for table in doc.tables:
        if not table.rows or table._tbl.xpath(".//w:gridSpan | .//w:vMerge"):
            continue
        headers = [c.text for c in table.rows[0].cells]
        for row in table.rows[1:]:
            for i, cell in enumerate(row.cells):
                if i < len(headers) and headers[i] in EXPORT_STATUS_FIELDS:
                    selected.extend(cell.paragraphs)
            if len(row.cells) == 2 and row.cells[0].text in EXPORT_STATUS_FIELDS:
                selected.extend(row.cells[1].paragraphs)
    for par in selected:
        text = par.text
        matches = list(STATUS_INLINE.finditer(text))
        if not matches:
            continue
        # Replace spans across runs without changing unrelated values or formatting.
        for match in reversed(matches):
            replacement = ""
            offset, inserted = 0, False
            for run in par.runs:
                end = offset + len(run.text)
                if end > match.start() and offset < match.end():
                    lo = max(0, match.start()-offset); hi = min(len(run.text), match.end()-offset)
                    run.text = run.text[:lo] + (replacement if not inserted else "") + run.text[hi:]
                    inserted = True
                offset = end
        prefix = re.match(r"^\s*(?:Bilimsel durum|Sertifika durumu|Durum|Kapsam|DIF|DRF)\s*:\s*[.;—-]*\s*", par.text)
        if prefix:
            end, offset = prefix.end(), 0
            for run in par.runs:
                run_end = offset + len(run.text)
                if offset < end:
                    run.text = run.text[max(0, end - offset):]
                offset = run_end
        changed = True
        if par._p.getparent() is doc._element.body and not par.text.strip(" .;:—-"):
            par._p.getparent().remove(par._p)
    if not changed and not theory_removed:
        return data
    out = io.BytesIO(); doc.save(out); return out.getvalue()


def _clean_text_export(data):
    """Markdown/plain reports: drop explicit developer metadata lines; keep result prose and numbers."""
    binary = isinstance(data, bytes)
    text = data.decode("utf-8") if binary else data
    lines = text.splitlines(keepends=True)
    out = []
    for line in lines:
        bare = line.strip()
        label = bare.lstrip("#*- ").split(":", 1)[0] if ":" in bare else ""
        if _base_field(label) in _ALWAYS_DROP and not _retain_diagnostic(label, [bare.partition(":")[2]], export=True):
            continue
        cleaned = STATUS_INLINE.sub("", line)
        cleaned = re.sub(r"(?i)^([#*\s-]*)(?:Bilimsel durum|Sertifika durumu|Kullanım durumu|Usage status)\s*:\s*[.;—/-]*\s*", r"\1", cleaned)
        if cleaned.strip(" #*|:.;—-/\r\n"):
            out.append(cleaned)
    result = "".join(out)
    return result.encode("utf-8") if binary else result


_OPAQUE_ZIP_MEMBER = re.compile(r"(?i)(?:^|/)(?:reproducible|reproduction|scripts?|source|raw|data|input|responses?|manifest|protocol|evidence|settings?)(?:/|\.|_|$)")


def _clean_zip_results(data):
    """Clean ordinary report members; preserve explicitly separated reproducibility records byte-for-byte."""
    import io, zipfile
    with zipfile.ZipFile(io.BytesIO(data)) as src:
        names = src.namelist()
        if not any(n.lower().endswith((".docx", ".xlsx", ".csv", ".md", ".txt")) and not _OPAQUE_ZIP_MEMBER.search(n) for n in names):
            return data
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
            for info in src.infolist():
                body = src.read(info.filename)
                low = info.filename.lower()
                if _OPAQUE_ZIP_MEMBER.search(info.filename):
                    pass
                elif low.endswith(".docx"):
                    body = _clean_docx(body)
                elif low.endswith(".xlsx"):
                    body = clean_export(body, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
                elif low.endswith(".csv"):
                    body = _clean_csv(body)
                elif low.endswith((".md", ".txt")):
                    body = _clean_text_export(body)
                dst.writestr(info, body)
    return out.getvalue()


def _wrap_download(fn):
    @wraps(fn)
    def call(self, label, data=None, *args, **kwargs):
        mime = kwargs.get("mime") if "mime" in kwargs else (args[1] if len(args) > 1 else None)
        name = str(kwargs.get("file_name") or (args[0] if args else "")).lower()
        if not mime and name.endswith(".docx"):
            mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        if not mime:
            mime = ("text/csv" if name.endswith(".csv") else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    if name.endswith(".xlsx") else "application/zip" if name.endswith(".zip") else None)
        key = str(kwargs.get("key") or "")
        base = name.rsplit("/", 1)[-1]
        raw = (name == "psikoanaliz_kayip_veri_islenmis.csv" or
               re.match(r"^(?:data|input|responses?)(?:[._-]|$)", base) or
               key.startswith(("repro_", "raw_", "examples_")))
        return fn(self, label, data if raw else clean_export(data, mime), *args, **kwargs)
    setattr(call, _FLAG, True)
    return call


# Engine-named calculation buttons are shown as the neutral "Hesapla" (keys and behaviour unchanged; source files,
# some of which are frozen by certificates, are not edited).
ENGINE_BUTTONS = re.compile(r"^(?:▶️\s*)?(?:Python mirt ile (?:hesapla|analiz|B14 pilot analizi)|Python mirt DIF çalıştır|"
                            r"RaschPy MFRM kestirimini çalıştır)$")


def _wrap_button(fn):
    @wraps(fn)
    def call(self, label, *args, **kwargs):
        # Public sessions cannot initiate a server-side package installation.
        if kwargs.get("key") == "mfrm_install_tam":
            return False
        if isinstance(label, str) and ENGINE_BUTTONS.match(label.strip()):
            label = "Hesapla"
        return fn(self, label, *args, **kwargs)
    setattr(call, _FLAG, True)
    return call


WRAPPERS = dict(button=_wrap_button, download_button=_wrap_download, info=_wrap_message, success=_wrap_message, warning=_wrap_message, caption=_wrap_message, markdown=_wrap_message,
                title=_wrap_heading, header=_wrap_heading, subheader=_wrap_heading, dataframe=_wrap_frame, table=_wrap_frame,
                expander=_wrap_expander)


def install():
    """Idempotent; patches DeltaGenerator (columns, containers, sidebar) and the st.* shortcuts.
    Called at the top of every script run, which also starts a fresh duplicate-notice scope."""
    _MESSAGE_STATE.set((set(), set()))
    from ui.i18n import install as _install_i18n
    _install_i18n()  # innermost display localization; this layer keeps seeing canonical text
    from streamlit.delta_generator import DeltaGenerator
    for name in ("caption", "warning"):
        _ORIG.setdefault(name, getattr(getattr(DeltaGenerator, name), "__wrapped__", getattr(DeltaGenerator, name)))
    for name, wrap in WRAPPERS.items():
        orig = getattr(DeltaGenerator, name)
        if not getattr(orig, _FLAG, False):
            setattr(DeltaGenerator, name, wrap(orig, name) if wrap is _wrap_message else wrap(orig))
        shortcut = getattr(st, name, None)
        # Streamlit shortcuts are bound to _main. Preserve application/test wrappers
        # rather than replacing an installed download/interception hook on reruns.
        if (getattr(shortcut, "__self__", None) is st._main and
                getattr(shortcut, "__func__", None) in (orig, getattr(DeltaGenerator, name))):
            setattr(st, name, getattr(st._main, name))
