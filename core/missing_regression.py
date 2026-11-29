"""Deterministic continuous-response OLS single imputation.

Uses statsmodels' public QR fit; no chained equations, residual draws, SE/CI or
Rubin pooling. All models use the original observed data, never prior fills.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from core.missing_imputation import _selected

MAX_CONDITION = 1e8
WARNING = (
    "Deterministik regresyon tek atamadır: artık varyansı eklenmez, varyans ve "
    "ilişkiler bozulabilir. Atanmış veri üzerinden standart hata/güven aralığı "
    "ve p-değeri geçerliliği sağlanmış değildir. Doğrusal koşullu ortalama ve "
    "kayıp veri varsayımları araştırmacı tarafından değerlendirilmelidir."
)


def regression_impute(frame, targets, predictors, *, variable_types):
    """Explicit numeric predictors and continuous targets; preserve every observed cell.

    variable_types declares continuous targets and continuous/binary predictors.
    Training rows with missing predictors are reported/excluded for that model.
    Missing-target rows without complete predictors cause visible refusal.
    """
    targets, predictors = list(targets), list(predictors)
    if not targets or not predictors or set(targets) & set(predictors):
        raise ValueError("Ayrık hedef ve yordayıcı sütunlarını açıkça seçin.")
    raw, numeric = _selected(frame, targets + predictors)
    if numeric is None:
        raise ValueError("Regresyon sayısal kodlanmış yordayıcı ve sürekli hedef gerektirir; otomatik kategori kodlaması yok.")
    if not isinstance(variable_types, dict) or any(variable_types.get(c) != "continuous" for c in targets):
        raise ValueError("Hedefler açıkça continuous olarak tanımlanmalı; nominal/sıralı/ikili hedef desteklenmez.")
    if any(variable_types.get(c) not in ("continuous", "binary") for c in predictors):
        raise ValueError("Yordayıcı türünü continuous/binary olarak açıkça tanımlayın; kategoriler otomatik kodlanmaz.")
    for column in predictors:
        if variable_types[column] == "binary" and not set(numeric[column].dropna().unique()) <= {0, 1}:
            raise ValueError("binary yordayıcı 0/1 kodlu olmalı.")
    for target in targets:
        observed = numeric[target].dropna()
        if len(observed) and set(observed.unique()) <= {0, 1}:
            raise ValueError("İkili hedef için sürekli doğrusal regresyon ataması desteklenmez.")
    out = frame.copy()
    coefficients, diagnostics = [], []
    predictor_complete = numeric[predictors].notna().all(axis=1).to_numpy()
    for target in targets:
        missing = raw[target].isna().to_numpy()
        if not missing.any():
            continue
        if np.any(missing & ~predictor_complete):
            raise ValueError(f"{target}: eksik hedefin yordayıcıları gözlenmiş olmalı; zincirleme/örtük atama yapılmaz.")
        train = numeric[target].notna().to_numpy() & predictor_complete
        n = int(train.sum()); parameters = len(predictors) + 1
        if n <= parameters:
            raise ValueError(f"{target}: pozitif artık serbestlik derecesi için yeterli eğitim satırı yok.")
        x = numeric.loc[train, predictors].to_numpy(dtype=float)
        y = numeric.loc[train, target].to_numpy(dtype=float)
        mean, scale = x.mean(axis=0), x.std(axis=0, ddof=0)
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError(f"{target}: sabit veya geçersiz yordayıcı; otomatik sütun düşürülmez.")
        design = np.column_stack([np.ones(n), (x - mean) / scale])
        rank = int(np.linalg.matrix_rank(design))
        condition = float(np.linalg.cond(design))
        if rank != parameters or not np.isfinite(condition) or condition > MAX_CONDITION:
            raise ValueError(f"{target}: tanımlanamayan/kararsız regresyon tasarımı (rank/condition).")
        fitted = sm.OLS(y, design, missing="raise").fit(method="qr")
        beta = np.asarray(fitted.params, float)
        raw_beta = np.r_[beta[0] - np.sum(beta[1:] * mean / scale), beta[1:] / scale]
        to_fill = numeric.loc[missing, predictors].to_numpy(dtype=float)
        prediction = np.asarray(fitted.predict(np.column_stack(
            [np.ones(int(missing.sum())), (to_fill - mean) / scale])), float)
        if not np.isfinite(raw_beta).all() or not np.isfinite(prediction).all():
            raise ValueError(f"{target}: sonlu olmayan regresyon sonucu.")
        # Only missing cells are assigned; input, ID, group and observed cells stay intact.
        values = raw[target].copy()
        try:
            values.iloc[np.flatnonzero(missing)] = prediction
        except (TypeError, ValueError):
            if pd.api.types.is_integer_dtype(values.dtype):
                values = values.astype(float)
            elif isinstance(values.dtype, pd.StringDtype):
                values = values.astype(object)
            else:
                raise
            values.iloc[np.flatnonzero(missing)] = prediction
        out[target] = values
        for index, (term, value) in enumerate(zip(["Intercept"] + predictors, raw_beta)):
            coefficients.append(dict(Target=target, Term=term, Estimate=float(value),
                                     Role="intercept" if index == 0 else "predictor"))
        residual = y - fitted.predict(design)
        diagnostics.append(dict(Target=target, N_train=n, N_imputed=int(missing.sum()),
                                Training_rows_excluded=int((~train).sum()),
                                Rank=rank, Condition=condition, df_resid=int(fitted.df_resid),
                                RMSE=float(np.sqrt(np.mean(residual**2))),
                                R2=float(fitted.rsquared) if np.var(y) > 0 and np.isfinite(fitted.rsquared) else None))
    return dict(data=out, coefficients=pd.DataFrame(coefficients, columns=["Target","Term","Estimate","Role"]),
                diagnostics=pd.DataFrame(diagnostics),
                status="DESCRIPTIVE / SINGLE IMPUTATION" if diagnostics else "NOT NEEDED",
                inferential_status="WITHHELD", warnings=[WARNING],
                settings=dict(targets=targets, predictors=predictors, variable_types=dict(variable_types),
                              estimator="statsmodels OLS QR", chaining=False, residual_draws=False,
                              condition_limit=MAX_CONDITION))
