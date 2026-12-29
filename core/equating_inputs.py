"""Schemas for calibrated test forms. No response calibration or missing-value imputation."""

import csv
import io
import re

import numpy as np
import pandas as pd

from core.equating_irt import Item

BINARY = ("1PL", "2PL", "3PL", "4PL")
ORDINAL = ("GRM", "PCM", "GPCM", "RSM")
FIXED = ("1PL", "PCM", "RSM")


def _csv(raw):
    # Keep identifiers such as 01 and NA. Reject rows pandas would silently
    # truncate, turn into an implicit index, or disambiguate as item.1.
    text = raw.decode("utf-8-sig")
    reader = csv.reader(io.StringIO(text), strict=True)
    columns = next(reader, [])
    if (
        not columns
        or len(columns) != len(set(columns))
        or any(not k.strip() or k.strip() != k for k in columns)
        or "\x00" in text
        or any(len(row) != len(columns) for row in reader)
    ):
        raise ValueError("CSV dosyasının başlık satırı veya satır uzunlukları geçersiz.")
    return pd.read_csv(io.StringIO(text), dtype={"item": str, "form": str}, keep_default_na=False, na_values=[""])


def _groups(df, col, expected=None):
    if df.empty or not df.columns.is_unique or col not in df or df[col].isna().any():
        raise ValueError(f"“{col}” sütunu eksik ya da yinelenmiş, veya boş değer içeriyor.")
    groups = df[col].astype(str)
    if any(not v or v != v.strip() for v in groups):
        raise ValueError(f"“{col}” sütununda boş ya da başında veya sonunda boşluk olan bir değer var.")
    if expected and set(groups) != set(expected):
        raise ValueError(f"“{col}” sütunu tam olarak şu değerleri içermelidir: {', '.join(expected)}")
    return groups


def _scores(df, design):
    fields = {
        "EG": ("form", "score"),
        "NEAT": ("group", "total", "anchor"),
        "SG": ("x", "y"),
        "CB": ("group", "x", "y"),
    }
    if design not in fields or not set(fields[design]) <= set(df) or not df.columns.is_unique:
        if design == "SG":
            raise ValueError("SG verisi aynı kişilere ait 'x' ve 'y' sütunları gerektirir")
        raise ValueError(f"{design} deseni için gerekli sütunlar: {', '.join(fields.get(design, ()))}")
    cols = fields[design]
    if design != "SG":
        _groups(df, cols[0], {"EG": "XY", "CB": "12", "NEAT": "PQ"}[design])
        cols = cols[1:]
    if any(pd.api.types.is_bool_dtype(df[col]) for col in cols):
        raise ValueError("Puanlar sayısal olmalıdır.")
    v = df[list(cols)].to_numpy(float)
    if not len(v) or not np.isfinite(v).all() or np.any((v < 0) | (v != np.floor(v)) | (v > 500)):
        raise ValueError("Puanlar 0 ile 500 arasında tam sayı olmalıdır.")


def _methods(model):
    if model in FIXED:
        return ["mean (A=1)", "haebara (A=1)", "stocking-lord (A=1)"]
    if model == "NRM":
        return ["haebara"]
    return ["stocking-lord", "haebara", "mean/sigma", "mean/mean"] + (
        ["mean/gmean"] if model in ("2PL", "3PL") else []
    )


def _series(row, prefix, first=1):
    values = sorted(
        (int(k[len(prefix) :]), float(v))
        for k, v in row.items()
        if re.fullmatch(prefix + r"[0-9]+", k) and pd.notna(v)
    )
    if not values or [j for j, _ in values] != list(range(first, first + len(values))):
        raise ValueError(f"“{prefix}” sütunlarının numaraları kesintisiz ve yinelenmesiz olmalıdır.")
    return [v for _, v in values]


def _item_spec(row, model):
    def num(key):
        if key not in row or isinstance(row[key], bool) or pd.isna(row[key]) or not np.isfinite(float(row[key])):
            raise ValueError(f"{model} modeli için “{key}” sütunu eksik, boş veya sayısal değil.")
        return float(row[key])

    if model == "NRM":
        first = 0 if "a0" in row else 1
        a, c = _series(row, "a", first), _series(row, "c", first)
        if len(a) != len(c) or ("ncat" in row and num("ncat") != len(a)):
            raise ValueError("NRM modelinde her kategori için bir a ve bir c değeri gerekir.")
        return "nrm", a + c
    if model in FIXED and "a" in row and num("a") != 1:
        raise ValueError(f"{model} modelinde “a” değeri 1 olmalıdır.")
    a = 1.0 if model in FIXED else num("a")
    if model in BINARY:
        if model != "4PL" and "d" in row and num("d") != 1:
            raise ValueError(f"{model} modelinde “d” değeri 1 olmalıdır.")
        if model in ("1PL", "2PL") and "c" in row and num("c") != 0:
            raise ValueError(f"{model} modelinde “c” değeri 0 olmalıdır.")
        if "ncat" in row and num("ncat") != 2:
            raise ValueError(f"{model} modelinde “ncat” değeri 2 olmalıdır.")
        if model == "4PL":
            return "4pl", [a, num("b"), num("c"), num("d")]
        return "drm", [a, num("b"), num("c") if model == "3PL" else 0.0]
    if model not in ORDINAL:
        raise ValueError(model)
    steps = _series(row, "tau" if model == "RSM" else "b")
    if len(steps) + 1 != num("ncat"):
        raise ValueError(f"{model} modelinde “ncat” değeri, verilen eşik veya adım sayısına uymuyor.")
    if model == "RSM":
        if steps[0] != 0:
            raise ValueError("RSM modelinde ilk adım (tau1) 0 olmalıdır.")
        return "rsm", [1.0, num("b"), *steps[1:]]
    return ("grm" if model == "GRM" else "gpcm"), [a, *steps]


def _forms(df, model, expected="XY", prefix=""):
    ids = _groups(df, "item")
    groups = _groups(df, "form", expected)
    if "model" in df and not df.model.fillna("").eq(model).all():
        raise ValueError(f"Dosyadaki “model” sütunu yalnız {model} içermelidir.")
    forms = {f: [] for f in sorted(groups.unique())}
    if pd.DataFrame({"key": ids, "group": groups}).duplicated().any():
        raise ValueError("Bir formda aynı madde kimliği birden çok kez geçiyor.")
    for form, key, row in zip(groups, ids, df.to_dict("records")):
        kind, values = _item_spec(row, model)
        item = Item(kind, values, prefix + key)
        if kind == "rsm" and forms[form] and not np.array_equal(item.p[2:], forms[form][0].p[2:]):
            raise ValueError("RSM modelinde bir formdaki bütün maddeler aynı adım değerlerini paylaşmalıdır.")
        forms[form].append(item)
    return forms


def _common(forms, first, second):
    x, y = ({i.id: i for i in forms[k]} for k in (first, second))
    common = x.keys() & y.keys()
    if any((x[k].model, x[k].ncat) != (y[k].model, y[k].ncat) for k in common):
        raise ValueError("Ortak maddelerin modeli veya kategori sayısı formlar arasında farklı.")
    return len(common)
