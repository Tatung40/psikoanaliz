"""Shared data-format selection and answer-key entry (Veri Yükleme and Puanlama pages).

Root cause fixed here: the format radio on the upload page had no key and its `index` was recomputed from mutable
state (answer key / is_dichotomous), so the widget identity changed on reruns and the user's choice was replaced by the
detected default; its value was also never used, so the answer-key input only existed on another page. The format is
now kept in session state (`data_format`), initialised from detection only when the dataset or item set changes, and
the answer-key input renders in the same run whenever raw multiple-choice responses are selected.
"""
import hashlib

import pandas as pd
import streamlit as st

from core.answer_keys import read_key, validate_key
from core.scoring import score_dichotomous

MC = "Çoktan Seçmeli Ham Yanıtlar (Cevap anahtarı ile puanlanacak)"
BIN = "Önceden Puanlanmış İkili Veri (0 ve 1)"
POLY = "Çok Kategorili Derecelendirme (Likert 1-5, Rubrik vb.)"
FORMATS = [MC, BIN, POLY]
VALID = list("ABCDE")
INVALID_POLICY = {"missing": "Eksik yanıt say", "wrong": "Yanlış (0) say"}


def fingerprint(df, items):
    h = hashlib.sha256(pd.util.hash_pandas_object(df[items] if items else df, index=True).values.tobytes())
    h.update(repr(list(items)).encode())
    return h.hexdigest()


def detect(df, items):
    if not items:
        return BIN
    vals = pd.Series(df[items].to_numpy().ravel()).dropna()
    if vals.empty:
        return BIN
    text = vals.astype(str).str.strip().str.upper()
    if text.isin(VALID + ["H"]).mean() > .5 or text.str.fullmatch(r"[A-Z]").mean() > .5:
        return MC
    num = pd.to_numeric(vals, errors="coerce")
    if num.notna().all() and set(num.unique()) <= {0, 1}:
        return BIN
    return POLY


def sync_state(df, items):
    """Dataset/items changed -> re-detect the format and drop a key that belongs to another dataset or item order."""
    s = st.session_state
    fp = fingerprint(df, items)
    if s.get("_format_for") != fp:
        s["_format_for"] = fp
        s["data_format"] = MC if s.get("answer_key") and set(s["answer_key"]) == set(items) else detect(df, items)
    owner = s.get("_answer_key_for")
    if s.get("answer_key") and owner not in (None, fp):
        s["answer_key"] = {}
        for k in [k for k in s if str(k).startswith("key_")]:
            del s[k]
    if s.get("answer_key") and owner is None:
        s["_answer_key_for"] = fp
    return fp


def invalid_codes(df, items):
    raw = df[items].astype("string").apply(lambda c: c.str.strip().str.upper())
    bad = ~(raw.isin(VALID) | raw.isna() | raw.eq(""))
    return raw[bad].stack().value_counts().to_dict()


def prepare(df, items, policy):
    """Explicit, reported treatment of codes outside A–E; never silent."""
    raw = df[items].astype("string").apply(lambda c: c.str.strip().str.upper())
    bad = ~(raw.isin(VALID) | raw.isna() | raw.eq(""))
    if not bad.any().any():
        return df
    if policy not in INVALID_POLICY:
        raise ValueError("Ham yanıtlarda A–E dışında kod var; nasıl işleneceğini seçin.")
    out = df.copy()
    for c in items:
        out[c] = raw[c].mask(bad[c], pd.NA if policy == "missing" else "_GECERSIZ_").astype(object)
    return out


def parse_batch(text, items):
    text = (text or "").strip().upper()
    tokens = [t.strip() for t in text.replace(";", ",").split(",") if t.strip()] if "," in text or ";" in text else list(text.replace(" ", ""))
    if len(tokens) != len(items):
        raise ValueError(f"Anahtar uzunluğu ({len(tokens)}) madde sayısına ({len(items)}) eşit değil.")
    bad = [t for t in tokens if t not in VALID]
    if bad:
        raise ValueError(f"Anahtar yalnız A/B/C/D/E içerebilir; geçersiz: {sorted(set(bad))}.")
    return dict(zip(items, tokens))


def _apply(key, fp):
    from ui.example_datasets_view import discard_results
    discard_results(st.session_state)
    st.session_state.answer_key = key
    st.session_state["_answer_key_for"] = fp
    for item, value in key.items():
        st.session_state["key_" + item] = value


def render_answer_key(df, items, prefix="ak"):
    """Compact key entry: batch string (EBDAB… or A,B,…), optional key file, per-item fields, scoring."""
    if not items:
        st.warning("Önce madde sütunlarını seçin.")
        return
    fp = sync_state(df, items)
    s = st.session_state
    for item in items:                       # widgets read only session state (no value= / state conflict)
        s.setdefault("key_" + item, str(s.answer_key.get(item, "")))
    c1, c2 = st.columns([3, 1])
    # Applied in a callback (before the rerun): Enter/blur or the button both work, with no race between reruns.
    c1.text_input(f"Cevap anahtarı ({len(items)} madde; örn. EBDAB… veya E,B,D,…)", key=f"{prefix}_batch",
                  on_change=_apply_batch, args=(prefix, items, fp))
    c2.button("Anahtarı uygula", key=f"{prefix}_apply", use_container_width=True, on_click=_apply_batch, args=(prefix, items, fp))
    if s.get(f"{prefix}_batch_error"):
        st.error(s[f"{prefix}_batch_error"])
    key_file = st.file_uploader("veya anahtar dosyası (CSV/XLSX: madde, dogru_cevap)", type=["csv", "xlsx"], key=f"{prefix}_file")
    if key_file is not None and st.button("Anahtar dosyasını uygula", key=f"{prefix}_file_apply"):
        try:
            _apply(read_key(key_file.getvalue(), key_file.name.rsplit(".", 1)[-1].lower(), items), fp)
        except (ValueError, TypeError) as exc:
            st.error(str(exc))
    cols = st.columns(min(8, len(items)))
    for i, item in enumerate(items):
        with cols[i % len(cols)]:
            st.text_input(item, key="key_" + item, max_chars=1, on_change=_item_changed, args=(fp,))
    s.answer_key = {item: str(s.get("key_" + item, "")).strip().upper() for item in items}
    bad = invalid_codes(df, items)
    policy = None
    if bad:
        if st.session_state.get("_presentation_locale") == "en":
            st.text("Response codes outside A–E: " + ", ".join(f"{k} ({v} cells)" for k, v in bad.items()))
        else:
            st.text("A–E dışındaki yanıt kodları: " + ", ".join(f"{k} ({v} hücre)" for k, v in bad.items()))
        policy = st.radio("Bu kodlar nasıl işlensin?", list(INVALID_POLICY), format_func=INVALID_POLICY.get, index=None,
                          key=f"{prefix}_invalid", horizontal=True)
    missing_zero = st.checkbox("Boş bırakılan maddeleri 0 olarak puanla", value=True, key=f"{prefix}_missing_zero")
    if st.button("🎯 Veriyi Cevap Anahtarına Göre Puanla", type="primary", key=f"{prefix}_score"):
        try:
            data = prepare(df, items, policy)
            key = validate_key(s.answer_key, items, data[items].replace("_GECERSIZ_", pd.NA))
        except ValueError as exc:
            st.error(str(exc))
            return
        result, _ = score_dichotomous(data, item_columns=items, answer_key=key, missing_as_zero=missing_zero,
                                      id_column=s.get("id_col"))
        scored = result.copy()
        s["_scored_by_key"] = (result, scored)  # unchanged call output: keeps the analysis script on later reruns
        if s.get("group_col") in df.columns:
            scored[s.group_col] = df[s.group_col]
        s.scored_df = scored
        s.is_dichotomous = True
        s["_scoring_record"] = dict(fingerprint=fp, key="".join(key[i] for i in items), invalid=bad,
                                    invalid_policy=policy, missing_as_zero=missing_zero)
        st.caption(f"Puanlama tamamlandı: {len(scored)} kişi × {len(items)} madde.")


def _apply_batch(prefix, items, fp):
    s = st.session_state
    s[f"{prefix}_batch_error"] = None
    text = s.get(f"{prefix}_batch")
    if not text:
        return
    try:
        _apply(validate_key(parse_batch(text, items), items), fp)
    except ValueError as exc:
        s[f"{prefix}_batch_error"] = str(exc)


def _item_changed(fp):
    from ui.example_datasets_view import discard_results
    discard_results(st.session_state)
    st.session_state["_answer_key_for"] = fp


def declare_scale(df, items):
    """Persist explicit bounds separately from ephemeral widget state."""
    state = st.session_state
    fp = fingerprint(df, items)
    fmt = state.data_format
    if state.get("_ctt_format") is not None and state["_ctt_format"] != fmt:
        state.scored_df = None
    state["_ctt_format"] = fmt
    state["_ctt_scale"] = None
    if fmt != POLY or not items:
        return
    st.text("Kuramsal sınırları tüm maddeler için tek değer veya madde sırasıyla "
               "noktalı virgülle ayrılmış değerler olarak girin. Boşsa p, D ve sınır etkileri hesaplanmaz.")
    st.caption(" · ".join(map(str, items)))
    a, b = st.columns(2)
    previous = state.get("_scale_text", ())
    lo, hi = previous[1:] if previous and previous[0] == fp else ("", "")
    low = a.text_input("Madde alt sınırı", lo, key="low_"+fp)
    high = b.text_input("Madde üst sınırı", hi, key="high_"+fp)
    state["_scale_text"] = (fp, low, high)
    if not low and not high:
        return
    def values(text):
        v = [float(x.replace(",", ".")) for x in text.split(";")]
        if len(v) == 1:
            v *= len(items)
        return dict(zip(items, v, strict=True))
    try:
        lower, upper = values(low), values(high)
        validate_scale(df, items, lower, upper)
    except (ValueError, TypeError):
        st.error("Sınırlar her madde için sonlu ve sıralı olmalı, gözlenen puanları kapsamalıdır.")
        return
    state["_ctt_scale"] = (fp, lower, upper)


def validate_scale(df, items, lower, upper):
    import math
    for c in items:
        a, b = lower[c], upper[c]
        if not (math.isfinite(a) and math.isfinite(b) and a < b
                and pd.to_numeric(df[c].dropna(), errors="raise").between(a, b).all()):
            raise ValueError(f"Kuramsal sınır dışında madde: {c}")


def current_scale(state, frame, items):
    import numpy as np
    data = frame[items].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(data.fillna(0).to_numpy(dtype=float)).all():
        raise ValueError("Geçersiz puan")
    binary = (state.get("_ctt_format") != POLY and data.notna().any().any()
              and (data.isna() | data.isin([0, 1])).all().all())
    if binary:
        return True, 0, 1, (0, len(items))
    stored = state.get("_ctt_scale")
    if stored and stored[0] == fingerprint(state.raw_df, items):
        _, lower, upper = stored
        validate_scale(frame, items, lower, upper)
        return False, lower, upper, (sum(lower.values()), sum(upper.values()))
    return False, None, None, (None, None)
