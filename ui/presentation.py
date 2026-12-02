"""Global presentation layer: clean user-facing screens, technical content kept in documentation and exports.

Installed once per script run (app.py). Wraps st.info / st.success / st.warning / st.caption / st.markdown,
st.expander and st.dataframe / st.table at the presentation boundary only:
- sentences that carry certification narratives, validation paths, engine/solver/tolerance internals, withholding
  explanations or provenance are not rendered (the full text is listed in docs/UI_TECHNICAL_NOTES.md, generated
  from the sources by tools/ui_technical_notes.py);
- data, state and convergence messages are always kept; st.error is never touched;
- a result that is not certified keeps one short label (UNCERTIFIED_LABEL), so uncertified inference is never shown
  as validated;
- headings are shortened (engine names, θ suffixes);
- status/certification columns are dropped; an uncertified row adds one substantive note below the table.
Statistical engines, gates, withholding and exports are unchanged; a withheld output is still never produced.
"""
import re
import sys
from contextlib import contextmanager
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
    r"(?i:yükle|seçin|seçilmemiş|sütun|eksik|kayıp|katılımcı|yakınsa(ma(d|yan|ölçüt| ölçüt|yı)|madı|mıyor|dı)|değişti|yeniden (hesapla|başlat|çalıştır)|"
    r"başarısız|üretilemedi|hesaplanamadı|hesaplanmadı|alınamadı|yapılamadı|oluşturulamadı|gösterilemiyor|hazırlanamadı|seyrek|sınırında|"
    r"sınır dışı|tamamlandı|uygulandı|geçersiz|tekil|negatif|pozitif tanımlı|bulunamadı|gerekli|dışarıda|dışlan|redded|"
    r"rapor hatası|hata nedeniyle|kesin sonuç olarak|döndürmedi|hesaplayamadı|kontrol ediliyor|onaylanan|gizlilik)")
INTERNAL = re.compile(r"(\b(?:core|ui|reports)\.\w+|\b[A-Z]\w*(?:Result|Error|Exception)\b|\bpython_mirt\b|"
                      r"serializ|no faithful public|@attr|Traceback|\bspec_model\b|Teknik ayrıntı)")
STRONG = re.compile(r"(?i:sertifik|not validated|sayısal kanıt|iddiası? yok|doğrulama kanıtı|bağımsız bilimsel doğrulama|kanıt yalnız incelenen koşullar|not certified|certif|withheld|not executed|generated|unverified|validation/|github|requirements-repro|eşdeğerlik)")
FAIL = re.compile(r"(?i:yakınsa|başarısız|üretilemedi|oluşturulamadı|hata)")
PRE = [(re.compile(p), r) for p, r in (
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
    (r"\s*\((θ|Python mirt|Plotly|Pingouin|R mirt[^)]*)\)", ""),
    (r"Python mirt Kütüphanesi\s*[—-]\s*(.+?)\s*$", r"\1 Modeli"), (r"\bPython model\b", "Model"),
    (r"Akademik MTK:\s*Python mirt\s+(\S+)\s+Raporu", r"Akademik Rapor (\1)"), (r"Madde uyumu\s*[—-]\s*Python mirt itemfit", "Madde Uyumu"),
    (r"\s*[—-]\s*Python mirt\b[^#\n]*$", ""), (r"\bPython mirt( Kütüphanesi)?\s*[—-]?\s*", ""), (r"\bB1[0-9]\s+", ""),
(r":\s*Çift Motor ve ", ": "), (r"\s+Motoru\b", ""))]
STATUS_COLS = ("Bilimsel durum", "Kanıt durumu", "Kanıt", "Sertifika", "Sertifika durumu", "Doğrulama", "Doğrulama durumu",
               "Bilimsel sertifika (kapsamlı)")
TECH_EXPANDERS = re.compile(r"(?i)(bilimsel kapsam|doğrulama kapsamı|kanıt durumu|destek matrisi|teknik ayrıntı|kestirim özeti|quadrature|"
                            r"gerçek destek)")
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
    r"(?i:\bR mirt\b|sıkı referans|Varsayılan D4 ayarları|^\s*1PL Lord: ayrı Rasch|^\s*2PL Lord: ML \+ Oakes|^\s*NRM yalnız Oakes SH|"
    r"^\s*MAP: logposterior değişimi|Küçük grid önerilmez|^\s*Bu sayfa PCM değildir|PCM yalnızca iç içe model karşılaştırmasında alternatif|"
    r"belgelenmiş eşitlik kısıtı|sekmesinde a=1 sabittir|^\s*\*\*Kestirim:\*\* RaschPy|^\s*\*\*Desteklenmeyen özellikler\*\*)")
NARRATIVE_KEEP = re.compile(r"(?i:yakınsama(dı|yan|mış| ölçütünü sağlamadı)|yakınsamadı|başarısız|\bhata|üretilemedi|oluşturulamadı|"
                            r"hesaplanamadı|geçersiz|reddedil)")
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
    return [p for p in re.split(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9*•⛔✅'\"])|(?<=;)\s+", text) if p.strip()]


def clean(text, kind="info"):
    """Return (rendered text or None, needs_uncertified_label)."""
    s = str(text)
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
        if not (strong or INTERNAL.search(s) or NARRATIVE.search(s) or NARRATIVE_FORCE.search(s)):
            return s, False
        lines, label = [], False
        for line in s.split("\n"):
            if STRONG.search(line) or INTERNAL.search(line) or LABEL.search(line) or NARRATIVE.search(line) or NARRATIVE_FORCE.search(line):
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


def heading(text):
    s = str(text)
    for pat, rep in HEADINGS:
        s = pat.sub(rep, s)
    return re.sub(r"^(\s*#*\s*(?:[^\w\s]\s*)?)([a-zçğıöşü])", lambda m: m.group(1) + m.group(2).upper(), s)


# Box policy (post-analysis screens show results, tables, charts, interpretations and downloads only):
# - BLOCKING (non-convergence, failed/refused analysis, missing input) -> one actionable st.warning;
# - other kept info/warning text is a result limitation or data state -> plain-text caption, no coloured box;
# - st.success -> plain caption only for convergence/data-operation state, otherwise not rendered;
# - st.error is never touched.
BLOCKING = re.compile(
    r"(?i:yakınsa(ma(dı|yan|mış| ölçütünü sağlamadı)|madı|mıyor)|başarısız|(?<!standart )\bhata(sı|lar)?\b|üretilemedi|hesaplanamadı|"
    r"hesaplanmadı|alınamadı|yapılamadı|oluşturulamadı|hazırlanamadı|bulunamadı|geçersiz|redded|tekil|yükleyin|seçin|seçilmemiş|"
    r"gerekli|en az|değişti|yeniden (hesapla|başlat|çalıştır)|kullanılamıyor|durduruldu|çalıştırılamadı|kesin sonuç olarak sunulmaz)")
STATE = re.compile(r"(?i:yakınsadı|tamamlandı|uygulandı|kaydedildi|yüklendi)")
_ORIG = {}


def route(kind, text):
    """'warning' | 'caption' | None: how a cleaned message is shown."""
    if kind == "success":
        return "caption" if STATE.search(text) and not BLOCKING.search(text) else None
    if kind in ("info", "warning"):
        if text.strip() in protected():
            return "caption"            # policy-mandated limitation: verbatim, plain text below the result
        return "warning" if BLOCKING.search(text) else "caption"
    return kind


def _wrap_message(fn, kind):
    @wraps(fn)
    def call(self, body="", *args, **kwargs):
        if not isinstance(body, str):
            return fn(self, body, *args, **kwargs)
        out, label = clean(body, kind)
        if out is None:
            return _ORIG["caption"](self, UNCERTIFIED_LABEL) if label else None
        if label and UNCERTIFIED_LABEL not in out:
            out = f"{out} {UNCERTIFIED_LABEL}"
        target = route(kind, out)
        if target is None:
            return None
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
    """True when a status column marks any displayed row as not certified (note rendered below the table)."""
    if not isinstance(data, pd.DataFrame):
        return False
    cols = [c for c in data.columns if str(c) in STATUS_COLS]
    vals = data[cols].astype(str).agg(" ".join, axis=1) if cols else pd.Series(dtype=str)
    if data.shape[1] == 2 and data.iloc[:, 0].astype(str).isin(STATUS_COLS).any():
        vals = pd.concat([vals, data.loc[data.iloc[:, 0].astype(str).isin(STATUS_COLS)].iloc[:, 1].astype(str)])
    return bool(vals.map(short_status).ne("").any())


def clean_frame(data):
    """Internal status/certification columns (and key/value status rows) are not displayed; nothing replaces them."""
    if not isinstance(data, pd.DataFrame):
        return data
    from reports.itemfit_presentation import itemfit_frame
    data = itemfit_frame(data)
    df = data.drop(columns=[c for c in data.columns if str(c) in STATUS_COLS])
    if df.shape[1] == 2 and df.iloc[:, 0].astype(str).isin(STATUS_COLS).any():
        df = df.loc[~df.iloc[:, 0].astype(str).isin(STATUS_COLS)]
    for c in df.columns:                                  # status words inside other cells
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]):
            df = df.assign(**{c: df[c].map(lambda v: _strip_status(v) if isinstance(v, str) else v)})
            if data[c].astype(str).str.strip().ne("").any() and df[c].astype(str).str.strip().eq("").all():
                df = df.drop(columns=[c])                 # column held only internal status labels
    return df


STATUS_WORDS = re.compile(r"\s*(?:—|-|:|\()?\s*\b(?:NUMERICALLY |SCOPED )?(?:NOT CERTIFIED|CERTIFIED|UNVERIFIED|APPROVED|"
                          r"PARTIAL|EXPERIMENTAL|LIMITED EVIDENCE|WITHHELD|GENERATED / UNVERIFIED|NOT EXECUTED|UNSUPPORTED)\b\)?")


def _strip_status(v):
    out = STATUS_WORDS.sub("", v)
    return v if out == v else out.strip(" —-:;")


def _wrap_frame(fn):
    @wraps(fn)
    def call(self, data=None, *args, **kwargs):
        shown = clean_frame(data)
        out = fn(self, shown, *args, **kwargs)
        if isinstance(shown, pd.DataFrame) and shown.attrs.get("itemfit_presentation_note"):
            _ORIG["caption"](self, shown.attrs["itemfit_presentation_note"])
        if frame_note(data):
            _ORIG["caption"](self, UNCERTIFIED_LABEL)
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


def clean_export(data, mime):
    """Presentation-oriented CSV/XLSX downloads: values, columns and numbers are unchanged byte-for-byte except status label
    text; ZIP/DOCX/PNG and other payloads (reproducibility packages) are returned untouched."""
    try:
        if mime == "text/csv" and isinstance(data, (bytes, str)):
            raw = data.decode("utf-8-sig") if isinstance(data, bytes) else data
            if not (EXPORT_LABEL.search(raw) or "Python mirt" in raw):
                return data
            bom = isinstance(data, bytes) and data.startswith(b"\xef\xbb\xbf")
            out = "\n".join(_export_line(line) for line in raw.split("\n"))
            return (("\ufeff" if bom else "") + out).encode("utf-8") if isinstance(data, bytes) else out
        if mime and "wordprocessingml" in mime and isinstance(data, bytes):
            return _clean_docx(data)
        if mime and "spreadsheetml" in mime and isinstance(data, bytes):
            import io as _io
            from openpyxl import load_workbook
            wb = load_workbook(_io.BytesIO(data))
            if any(getattr(ws, "_images", None) or getattr(ws, "_charts", None) for ws in wb.worksheets):
                return data
            changed = False
            for ws in wb.worksheets:
                for row in ws.iter_rows():
                    for cell in row:
                        if isinstance(cell.value, str) and (EXPORT_LABEL.search(cell.value) or "Python mirt" in cell.value):
                            cell.value = _export_text(cell.value);changed = True
            if not changed:
                return data
            buf = _io.BytesIO();wb.save(buf);return buf.getvalue()
    except Exception:
        return data
    return data


def _clean_docx(data):
    """Page-built Word downloads: internal status tokens in runs -> short Turkish status; a paragraph left with only a
    status caption is removed. Tables, numbers, figures and all other text are untouched."""
    import io as _io
    from docx import Document
    doc = Document(_io.BytesIO(data));changed = False
    cells = [c for t in doc.tables for r in t.rows for c in r.cells]
    for c in cells:   # internal English certification-basis notes (whole cell), never user text or numbers
        if re.fullmatch(r"(?i)[a-z ,/-]*\bcertified\b[a-z ,/-]*", c.text.strip()) and not STATUS_INLINE.fullmatch(c.text.strip()):
            for par in c.paragraphs:
                for run in par.runs:
                    run.text = ""
            changed = True
    for par in list(doc.paragraphs) + [p for c in cells for p in c.paragraphs]:
        if not STATUS_INLINE.search(par.text):
            continue
        for run in par.runs:
            if STATUS_INLINE.search(run.text):
                run.text = STATUS_INLINE.sub(lambda m: _short(m.group(0).strip("🟢🟡🔴⚪ ").replace(" / SCOPED", "")), run.text);changed = True
        if re.fullmatch(r"[\W\s]*(?:Bilimsel durum|Durum|Kapsam)?[\s:;.—-]*", par.text) and par._p.getparent() is not None \
                and par not in [p for c in cells for p in c.paragraphs]:
            par._p.getparent().remove(par._p)
    if not changed:
        return data
    buf = _io.BytesIO();doc.save(buf);return buf.getvalue()


def _export_line(line):
    if not (EXPORT_LABEL.search(line) or "Python mirt" in line):
        return line
    import csv as _csv, io as _io
    rows = list(_csv.reader([line]))
    if len(rows) != 1:
        return line
    buf = _io.StringIO();_csv.writer(buf, lineterminator="").writerow([_export_text(c) for c in rows[0]])
    return buf.getvalue()


def _wrap_download(fn):
    @wraps(fn)
    def call(self, label, data=None, *args, **kwargs):
        mime = kwargs.get("mime") if "mime" in kwargs else (args[1] if len(args) > 1 else None)
        name = str(kwargs.get("file_name") or (args[0] if args else "")).lower()
        if not mime and name.endswith(".docx"):
            mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        if not mime:
            mime = "text/csv" if name.endswith(".csv") else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" if name.endswith(".xlsx") else None
        return fn(self, label, clean_export(data, mime), *args, **kwargs)
    setattr(call, _FLAG, True)
    return call


WRAPPERS = dict(download_button=_wrap_download, info=_wrap_message, success=_wrap_message, warning=_wrap_message, caption=_wrap_message, markdown=_wrap_message,
                title=_wrap_heading, header=_wrap_heading, subheader=_wrap_heading, dataframe=_wrap_frame, table=_wrap_frame,
                expander=_wrap_expander)


def install():
    """Idempotent; patches DeltaGenerator (columns, containers, sidebar) and the st.* shortcuts."""
    from streamlit.delta_generator import DeltaGenerator
    for name in ("caption", "warning"):
        _ORIG.setdefault(name, getattr(getattr(DeltaGenerator, name), "__wrapped__", getattr(DeltaGenerator, name)))
    for name, wrap in WRAPPERS.items():
        orig = getattr(DeltaGenerator, name)
        if not getattr(orig, _FLAG, False):
            setattr(DeltaGenerator, name, wrap(orig, name) if wrap is _wrap_message else wrap(orig))
        setattr(st, name, getattr(st._main, name))
