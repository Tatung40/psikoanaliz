"""Missing-data diagnostics and guarded scikit-learn single imputation.

Missingness is measured on the original cells. Nominal labels are never coerced
to missing values or interpreted as distances. No MCAR/MAR/MNAR diagnosis.
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer

METHODS = ("keep", "listwise", "zero", "mode", "median", "knn")


def _selected(frame, columns):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Veri bir DataFrame olmalı.")
    columns = list(columns)
    if not columns or not pd.Index(columns).is_unique or not frame.columns.is_unique:
        raise ValueError("Benzersiz madde sütunlarını açıkça seçin.")
    if not pd.Index(columns).isin(frame.columns).all():
        raise ValueError("Seçilen madde sütunu veride yok.")
    raw = frame.loc[:, columns]
    # NaN/None/pd.NA are missing; +/-inf and complex numbers are invalid values.
    for value in raw.to_numpy(dtype=object).ravel():
        if isinstance(value, (complex, np.complexfloating)):
            raise ValueError("Karmaşık sayılar desteklenmiyor.")
        if isinstance(value, (int, float, np.number)) and not pd.isna(value) and not np.isfinite(value):
            raise ValueError("Sonsuz sayısal değer kayıp veri değildir.")
    try:
        numeric = raw.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError):
        numeric = None
    if numeric is not None:
        values = numeric.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any():
            raise ValueError("Sonsuz sayısal değer kayıp veri değildir.")
        numeric = pd.DataFrame(values,index=raw.index,columns=raw.columns)
    return raw, numeric


def diagnose(frame, columns):
    raw, numeric = _selected(frame, columns)
    n, k = raw.shape
    missing = raw.isna()
    count = int(missing.to_numpy().sum())
    rates = missing.mean().sort_values(ascending=False)
    observed = int(raw.notna().to_numpy().sum())
    binary = numeric is not None and observed > 0 and all(
        set(numeric[c].dropna().unique()).issubset({0, 1}) for c in raw)
    nominal = numeric is None
    rows_missing = int(missing.any(axis=1).sum())
    high = [str(c) for c in rates[rates > .30].index]
    recommendation = "keep" if binary or observed == 0 else "mode" if nominal or (
        count and all(raw[c].dropna().nunique() <= 7 for c in raw)) else "median"
    return dict(n=n, k=k, missing=count, missing_pct=100*count/(n*k) if n*k else 0,
                rows_missing=rows_missing, complete_rows=n-rows_missing,
                per_item=rates.rename_axis("item").rename("missing_rate").reset_index(),
                binary=binary, nominal=nominal, high_missing=high, recommended=recommendation,
                warning=("MTK: Eksik yanıtları gözlenmiş 0 puanla karıştırmayın. "
                         "Platformun mevcut ikili MTK motoru eksiksiz matris ister; "
                         "eksik veriyi model olabilirliğinde ele almak ayrıca geliştirilmelidir."
                         if binary else
                         "Nominal etiketler sayısal uzaklık veya başarı sırası değildir. "
                         "Tek atama varyansı ve belirsizliği olduğundan küçük gösterebilir."
                         if nominal else
                         "Tek atama varyansı ve belirsizliği olduğundan küçük gösterebilir."))


def apply(frame, columns, method, *, neighbors=5, binary_round=False, variable_types=None):
    if method not in METHODS:
        raise ValueError("Desteklenmeyen yöntem")
    raw, numeric = _selected(frame, columns)
    if variable_types is not None:
        if not isinstance(variable_types, dict) or any(
                variable_types.get(c) not in ("continuous", "binary", "ordinal", "nominal") for c in raw):
            raise ValueError("Seçilen her sütunun continuous/binary/ordinal/nominal türünü açıkça tanımlayın.")
        categories = [c for c in raw if variable_types[c] in ("nominal", "ordinal")]
        if categories and method not in ("keep", "listwise", "mode"):
            raise ValueError("Nominal/sıralı kategorilerde yalnız keep/listwise/mode desteklenir; uzaklık/ortalama varsayılmaz.")
        for column in raw:
            if variable_types[column] in ("continuous", "binary") and numeric is None:
                # Other nominal columns must not invalidate a genuinely numeric one.
                try:
                    values = pd.to_numeric(raw[column], errors="raise")
                except (ValueError, TypeError) as exc:
                    raise ValueError("Beyan edilen sayısal sütunda geçersiz etiket var.") from exc
            else:
                values = numeric[column] if numeric is not None else raw[column]
            if variable_types[column] in ("continuous", "binary") and np.isinf(pd.to_numeric(values, errors="raise").to_numpy(dtype=float, na_value=np.nan)).any():
                raise ValueError("Sonsuz sayısal değer kayıp veri değildir.")
            if variable_types[column] == "binary" and not set(values.dropna().unique()) <= {0, 1}:
                raise ValueError("binary sütun 0/1 kodlu olmalı.")
    out = frame.copy()
    if method == "keep":
        return out
    if method == "listwise":
        return out.dropna(subset=list(raw)).copy()
    if method != "mode" and numeric is None:
        raise ValueError("Bu yöntem sayısal veri gerektirir; nominal etiketlerde yalnız keep/listwise/mode desteklenir.")
    if method == "zero":
        filled = numeric.fillna(0)
    else:
        if raw.isna().all(axis=0).any():
            raise ValueError("Tamamı eksik olan maddeye atama yapılamaz.")
        if method == "mode":
            # Per-column object arrays support nominal labels and pd.NA without
            # mixing the types of different columns or inventing categories.
            filled = raw.copy()
            for column in raw:
                values = raw[column].astype(object).where(raw[column].notna(), np.nan)
                try:
                    replacement = SimpleImputer(strategy="most_frequent").fit_transform(
                        values.to_numpy().reshape(-1, 1)).ravel()
                except (TypeError, ValueError) as exc:
                    raise ValueError("Sütun içindeki kategori türleri most_frequent API'siyle uyumlu değil.") from exc
                filled[column] = pd.Series(replacement, index=raw.index)
        elif method == "median":
            filled = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(numeric),
                                  columns=raw.columns, index=raw.index)
        else:
            if isinstance(neighbors, (bool, np.bool_)) or not isinstance(neighbors, (int, np.integer)) or neighbors < 1:
                raise ValueError("Komşu sayısı pozitif bir tamsayı olmalı.")
            filled = pd.DataFrame(KNNImputer(n_neighbors=int(neighbors)).fit_transform(numeric),
                                  columns=raw.columns, index=raw.index)
    binary = numeric is not None and raw.notna().any().any() and all(
        set(numeric[c].dropna().unique()).issubset({0, 1}) for c in raw)
    binary_columns = ([c for c in raw if variable_types[c]=="binary"] if variable_types is not None else list(raw) if binary else [c for c in raw if pd.api.types.is_bool_dtype(raw[c].dtype)])
    if binary_columns and method in ("median", "knn") and not binary_round:
        raise ValueError("İkili maddede kesirli puan üretilebilir. Açık yuvarlama onayı gerekir.")
    if binary_round and method in ("median", "knn"):
        for column in binary_columns:filled[column]=(filled[column]>=.5).astype(int)
    # Restore original observed cells, including string labels and index/IDs.
    for column in raw:
        if pd.api.types.is_bool_dtype(raw[column].dtype):
            if not set(filled[column].dropna().unique()) <= {0,1,False,True}:raise ValueError("Boolean sütuna kesirli değer atanamaz.")
            filled[column]=filled[column].astype(bool)
        try:
            out[column] = raw[column].where(raw[column].notna(), filled[column])
        except (TypeError, ValueError):
            if pd.api.types.is_integer_dtype(raw[column].dtype):
                out[column] = raw[column].astype(float).where(raw[column].notna(), filled[column])
            elif isinstance(raw[column].dtype, pd.StringDtype):
                out[column] = raw[column].astype(object).where(raw[column].notna(), filled[column])
            else:
                raise
    return out
