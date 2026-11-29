"""Continuous multivariate-normal observed-data ML and Little's MCAR diagnostic.

Established Gaussian EM with exact conditional sufficient statistics. No ridge,
pseudoinverse, multiple imputation, parameter SE or covariance pooling is used.
"""
import hashlib
import json
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2

DEFAULT_TOL = 1e-10
DEFAULT_MAX_ITER = 1000
NORMAL_NOTE = (
    "Sürekli sayısal değişkenler için çok değişkenli normal model açıkça varsayılmıştır; "
    "bu beyan verinin normal olduğunu kanıtlamaz. EM gözlenen-veri ML kestirimidir; "
    "göz ardı edilebilir eksiklik/MAR koşulu uygulamaya özgüdür. "
    "Koşullu ortalamayla tek doldurma, çoklu atama veya Rubin birleştirmesi değildir; "
    "atama belirsizliğini ve parametre standart hatalarını sağlamaz. EM yakınsaması global optimum kanıtı değildir."
)
MCAR_NOTE = (
    "Little testi normal model altında asimptotik ki-kare referansı kullanır. "
    "Anlamsız p değeri MCAR kanıtı değildir; anlamlı sonuç MAR ile MNAR'ı ayırmaz. "
    "Seyrek örüntüler ve normalden sapma referansın geçerliliğini etkileyebilir. "
    "R ile sayısal eşdeğerlik Tip-I hata veya güven aralığı kapsaması sertifikası değildir."
)


def _prepare(frame, columns, variable_types):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Veri pandas DataFrame olmalı.")
    columns = list(columns)
    if not columns or len(set(columns)) != len(columns) or not frame.columns.is_unique:
        raise ValueError("Benzersiz seçili değişken sütunları gerekli.")
    if any(c not in frame.columns for c in columns):
        raise ValueError("Seçilen sütun veride yok.")
    if isinstance(variable_types, Mapping):
        if any(c not in variable_types for c in columns):
            raise ValueError("Her seçili değişken için açık continuous beyanı gerekli.")
        declared = [variable_types[c] for c in columns]
    elif isinstance(variable_types, (list, tuple)):
        declared = list(variable_types)
    else:
        raise ValueError("variable_types ile her değişken continuous olarak açıkça beyan edilmeli.")
    if len(declared) != len(columns) or any(v != "continuous" for v in declared):
        raise ValueError("Yalnız continuous beyanı desteklenir; nominal/ordinal/binary için normal EM/Little sunulmaz.")
    if any(isinstance(v,(complex,np.complexfloating)) for v in frame.loc[:,columns].to_numpy(dtype=object).ravel()):
        raise ValueError("Karmaşık sayılar gerçek normal model için desteklenmez.")
    try:
        x = frame.loc[:, columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float, na_value=np.nan)
    except (ValueError, TypeError) as exc:
        raise ValueError("Sürekli sayısal veri gerekli; metinler kayıp değere çevrilmez.") from exc
    if any(len(values) and set(values)<={0.,1.} for values in (column[~np.isnan(column)] for column in x.T)):
        raise ValueError("İkili veri için sürekli normal EM/Little modeli desteklenmez.")
    if np.isinf(x).any():
        raise ValueError("Sonsuz değerler kayıp değildir; analiz reddedildi.")
    return x, columns, declared


def _signature(frame, columns, declared, assume_normal):
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    h.update(json.dumps([list(map(str, frame.columns)), list(map(str, frame.dtypes)),
                         list(map(str, columns)), declared, assume_normal],
                        ensure_ascii=False, sort_keys=True).encode())
    return h.hexdigest()



def _solution_signature(result):
    """Bind the saved ML solution to its exact inputs; not a certificate."""
    h = hashlib.sha256(result["input_signature"].encode())
    for name in ("mean", "covariance"):
        value = np.asarray(result[name], dtype=float)
        h.update(str(value.shape).encode())
        h.update(value.tobytes())
    h.update(json.dumps({"loglik": float(result["loglik"]), "settings": result["settings"]},
                        sort_keys=True, allow_nan=False).encode())
    return h.hexdigest()


def _groups(x):
    masks, inverse = np.unique(~np.isnan(x), axis=0, return_inverse=True)
    return [(np.flatnonzero(inverse == i), np.flatnonzero(mask), np.flatnonzero(~mask))
            for i, mask in enumerate(masks) if mask.any()]


def _factor(covariance):
    if not np.isfinite(covariance).all():
        raise ValueError("Kovaryans sonlu değil.")
    # Symmetrisation only removes representation roundoff; it is not a PD projection.
    if not np.allclose(covariance, covariance.T, atol=0, rtol=1e-12):
        raise ValueError("Kovaryans simetrik değil.")
    diagonal = np.diag(covariance)
    if (diagonal <= 0).any():
        raise ValueError("Kovaryans pozitif tanımlı değil.")
    scale = np.sqrt(diagonal)
    eigenvalues = np.linalg.eigvalsh(covariance / np.outer(scale, scale))
    rank_tolerance = np.finfo(float).eps * len(diagonal) * max(1., float(eigenvalues.max()))
    if eigenvalues.min() <= rank_tolerance:
        raise ValueError("Kovaryans sayısal olarak rank eksik; ridge/pseudoinverse kullanılmadı.")
    if eigenvalues.max() / eigenvalues.min() > 1e8:
        raise ValueError("Ölçekten bağımsız korelasyon koşul sayısı 1e8 sınırını aşıyor; kovaryans değiştirilmedi.")
    try:
        return cho_factor(covariance, lower=True, check_finite=True)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Kovaryans pozitif tanımlı değil; ridge/pseudoinverse kullanılmadı.") from exc


def _observed_loglik(x, mean, covariance, groups=None):
    groups = _groups(x) if groups is None else groups
    total = 0.
    for rows, observed, _ in groups:
        factor = _factor(covariance[np.ix_(observed, observed)])
        delta = x[np.ix_(rows, observed)] - mean[observed]
        solved = cho_solve(factor, delta.T, check_finite=True)
        logdet = 2 * np.log(np.diag(factor[0])).sum()
        total -= .5 * (len(rows) * (len(observed) * np.log(2 * np.pi) + logdet) +
                       np.einsum("ij,ji->", delta, solved))
    if not np.isfinite(total):
        raise ValueError("Gözlenen olabilirlik sonlu değil.")
    return float(total)


def _observed_score(x, mean, covariance, groups=None):
    """Analytic score of the same observed Gaussian likelihood; no SE inference."""
    groups = _groups(x) if groups is None else groups
    p = x.shape[1]
    mean_score = np.zeros(p)
    covariance_score = np.zeros((p, p))
    for rows, observed, _ in groups:
        factor = _factor(covariance[np.ix_(observed, observed)])
        delta = x[np.ix_(rows, observed)] - mean[observed]
        solved = cho_solve(factor, delta.T, check_finite=True)
        inverse = cho_solve(factor, np.eye(len(observed)), check_finite=True)
        mean_score[observed] += solved.sum(axis=1)
        covariance_score[np.ix_(observed, observed)] += .5 * (solved @ solved.T - len(rows) * inverse)
    return mean_score, covariance_score


def _em_step(x, mean, covariance, groups=None):
    """Exact E[X], E[XX'] by observed-response pattern, then Gaussian ML M-step."""
    groups = _groups(x) if groups is None else groups
    p = x.shape[1]
    n = sum(len(rows) for rows, _, _ in groups)
    if n == 0:
        raise ValueError("Gözlenen değişken içeren satır yok.")
    first = np.zeros(p)
    second = np.zeros((p, p))
    for rows, observed, missing in groups:
        expected = np.zeros((len(rows), p))
        expected[:, observed] = x[np.ix_(rows, observed)]
        conditional = None
        if len(missing):
            factor = _factor(covariance[np.ix_(observed, observed)])
            regression = cho_solve(factor, covariance[np.ix_(observed, missing)], check_finite=True)
            expected[:, missing] = (mean[missing] +
                                    (expected[:, observed] - mean[observed]) @ regression)
            conditional = (covariance[np.ix_(missing, missing)] -
                           covariance[np.ix_(missing, observed)] @ regression)
            conditional = (conditional + conditional.T) / 2
            roundoff = 64 * np.finfo(float).eps * max(1., float(np.abs(covariance).max()))
            if np.linalg.eigvalsh(conditional).min() < -roundoff:
                raise ValueError("Koşullu kovaryans sayısal olarak geçersiz; kırpılmadı.")
        first += expected.sum(axis=0)
        second += expected.T @ expected
        if conditional is not None:
            second[np.ix_(missing, missing)] += len(rows) * conditional
    updated_mean = first / n
    updated_covariance = second / n - np.outer(updated_mean, updated_mean)
    updated_covariance = (updated_covariance + updated_covariance.T) / 2
    return updated_mean, updated_covariance


def _fill(frame, columns, x, mean, covariance, groups):
    out = frame.copy(deep=True)
    filled = 0
    for rows, observed, missing in groups:
        if not len(missing):
            continue
        factor = _factor(covariance[np.ix_(observed, observed)])
        regression = cho_solve(factor, covariance[np.ix_(observed, missing)], check_finite=True)
        predicted = mean[missing] + (x[np.ix_(rows, observed)] - mean[observed]) @ regression
        if not np.isfinite(predicted).all():
            raise ValueError("Koşullu ortalamalar sonlu değil.")
        for i, coordinate in enumerate(missing):
            col = columns[coordinate]
            series = out[col].copy()
            try:
                series.iloc[rows] = predicted[:, i]
            except (TypeError, ValueError):
                # Nullable integer columns may need non-integer fills. An object
                # container preserves every original observed scalar exactly.
                series = out[col].astype(object)
                series.iloc[rows] = predicted[:, i]
            out[col] = series
            filled += len(rows)
    return out, filled


def fit_em(frame, columns, *, variable_types, assume_normal=False,
           max_iter=DEFAULT_MAX_ITER, tol=DEFAULT_TOL):
    """Normal observed-data ML via EM. Failures never provide imputed data or p.

    All-blank rows contribute no likelihood and remain unfilled. Selected
    observed cells, unselected ID/group columns and row indices are preserved.
    variable_types must explicitly declare every selected column "continuous".
    """
    x, columns, declared = _prepare(frame, columns, variable_types)
    if not isinstance(assume_normal, (bool, np.bool_)):
        raise ValueError("assume_normal açık bir bool beyanı olmalı.")
    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, Integral) or not 1 <= max_iter <= 10000:
        raise ValueError("max_iter 1–10000 arasında tamsayı olmalı.")
    if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, Real) or not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol sonlu ve pozitif olmalı.")
    assume_normal = bool(assume_normal)
    groups = _groups(x)
    used = np.flatnonzero((~np.isnan(x)).any(axis=1))
    blank = len(x) - len(used)
    result = dict(status="REFUSED", reason="", converged=False, mean=None, covariance=None,
                  loglik=None, iterations=0, loglik_history=[], data=None, imputed_cells=0,
                  n_total=len(x), n_used=len(used), all_missing_rows=blank,
                  columns=columns, input_signature=_signature(frame, columns, declared, assume_normal),
                  settings=dict(max_iter=int(max_iter), tol=float(tol)), assume_normal=assume_normal,
                  covariance_estimand="Observed-data Gaussian ML population covariance, not covariance of parameter estimates",
                  warnings=[NORMAL_NOTE], certification="NOT CERTIFIED / assumption-dependent numerical calculation")
    if blank:
        result["warnings"].append("Tamamen boş satırlar ML hesabından çıkarıldı ve doldurulmadı; satır/ID bilgileri korunur.")
    if not assume_normal:
        result["reason"] = "Çok değişkenli normal model için açık assume_normal=True beyanı gerekli."
        return result
    p = len(columns)
    if not len(used):
        result["reason"] = "Tamamen boş veri: gözlenen satır yok."
        return result
    counts = (~np.isnan(x)).astype(np.int64)
    pair_counts = counts.T @ counts
    result["observed_pair_counts"] = pair_counts
    if (np.diag(pair_counts) < 2).any():
        result["reason"] = "Her değişkende en az iki gözlenen değer gerekli; tamamen boş/yetersiz değişken var."
        return result
    if len(used) <= p:
        result["reason"] = "Kovaryans için gözlenen satır sayısı değişken sayısından büyük olmalı."
        return result
    if (pair_counts == 0).any():
        result["reason"] = "Bazı değişken çiftleri birlikte hiç gözlenmedi; ortak kovaryans tanımlanamaz."
        return result
    try:
        # Center once for stable sufficient statistics; diagonal PD covariance
        # is an initial value, never a ridge modification of the final ML fit.
        location = np.nanmean(x, axis=0)
        centered = x - location
        variance = np.nanmean(centered * centered, axis=0)
        if not np.isfinite(variance).all() or (variance <= 0).any():
            raise ValueError("Sıfır/sonlu olmayan gözlenen varyans; kovaryans kestirimi reddedildi.")
        mean, covariance = np.zeros(p), np.diag(variance)
        _factor(covariance)
        value = _observed_loglik(centered, mean, covariance, groups)
        result["loglik_history"] = [value]
        for iteration in range(1, int(max_iter) + 1):
            next_mean, next_covariance = _em_step(centered, mean, covariance, groups)
            _factor(next_covariance)
            next_value = _observed_loglik(centered, next_mean, next_covariance, groups)
            roundoff = 64 * np.finfo(float).eps * max(1., abs(value), abs(next_value))
            if next_value < value - roundoff:
                raise ValueError("EM gözlenen olabilirliği azaldı; sayısal hata gizlenmedi.")
            scale = np.sqrt(np.diag(covariance))
            change = max(float(np.max(np.abs(next_mean - mean) / scale)),
                         float(np.max(np.abs(next_covariance - covariance) / np.outer(scale, scale))))
            increment = abs(next_value - value)
            mean, covariance, value = next_mean, next_covariance, next_value
            result["iterations"] = iteration
            result["loglik_history"].append(value)
            result.update(mean=mean + location, covariance=covariance, loglik=value)
            if change <= tol and increment <= tol:
                result.update(converged=True, status="CONVERGED", reason="")
                break
        if not result["converged"]:
            result.update(status="NOT_CONVERGED", reason="EM yineleme sınırında yakınsamadı; doldurma ve çıkarım sunulmadı.")
            return result
        score_mean, score_covariance = _observed_score(centered, mean, covariance, groups)
        scale = np.sqrt(np.diag(covariance))
        scaled_score = max(float(np.abs(score_mean * scale).max()),
                           float(np.abs(score_covariance * np.outer(scale, scale)).max())) / len(used)
        if not np.isfinite(scaled_score):
            raise ValueError("Gözlenen olabilirlik skoru sonlu değil.")
        result["max_scaled_score"] = scaled_score
        result["data"], result["imputed_cells"] = _fill(frame, columns, x, mean + location, covariance, groups)
        result["output_signature"] = _solution_signature(result)
        return result
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        result.update(status="REFUSED", converged=False, reason=str(exc), data=None, imputed_cells=0)
        return result


def little_mcar(frame, columns, *, variable_types, assume_normal=False,
                max_iter=DEFAULT_MAX_ITER, tol=DEFAULT_TOL, fit_result=None):
    """Little's statistic from the SAME normal ML fit; optional validated reuse."""
    x, columns, declared = _prepare(frame, columns, variable_types)
    if not isinstance(assume_normal, (bool, np.bool_)):
        raise ValueError("assume_normal açık bir bool beyanı olmalı.")
    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, Integral) or not 1 <= max_iter <= 10000:
        raise ValueError("max_iter 1–10000 arasında tamsayı olmalı.")
    if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, Real) or not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol sonlu ve pozitif olmalı.")
    if fit_result is not None and not isinstance(fit_result, dict):
        raise ValueError("fit_result aynı fit_em çağrısının sonuç sözlüğü olmalı.")
    signature = _signature(frame, columns, declared, bool(assume_normal))
    result = dict(status="REFUSED", statistic=None, df=None, p=None, p_status="WITHHELD",
                  reason="", warnings=[MCAR_NOTE], fit=None)
    if fit_result is None:
        fitted = fit_em(frame, columns, variable_types=variable_types, assume_normal=assume_normal,
                        max_iter=max_iter, tol=tol)
    else:
        fitted = fit_result
        if (fitted.get("input_signature") != signature or fitted.get("columns") != columns or
                fitted.get("settings") != dict(max_iter=int(max_iter), tol=float(tol))):
            result["reason"] = "Önceki fit veri/şema/ayar imzasıyla eşleşmiyor; eski istatistik kullanılmadı."
            return result
    result["fit"] = fitted
    if not bool(assume_normal) or not fitted.get("converged") or fitted.get("status") != "CONVERGED":
        result["reason"] = fitted.get("reason") or "Geçerli/yakınsamış normal ML kestirimi yok."
        return result
    try:
        if fitted.get("output_signature") != _solution_signature(fitted):
            result["reason"] = "ML çözümünün ortalama/kovaryans/olabilirlik imzası değişti; eski kestirim kullanılmadı."
            return result
        mean, covariance = np.asarray(fitted["mean"]), np.asarray(fitted["covariance"])
        _factor(covariance)
        score_mean,score_cov=_observed_score(x,mean,covariance)
        scale=np.sqrt(np.diag(covariance)); n_used=int((~np.isnan(x)).any(axis=1).sum())
        score=max(float(np.abs(score_mean*scale).max()),float(np.abs(score_cov*np.outer(scale,scale)).max()))/n_used
        result["max_scaled_score"]=score
        if not np.isfinite(score) or score>1e-7:
            raise ValueError("Little çıkarımı için normal ML durağanlık skoru 1e-7 sınırını geçiyor.")
        total, dimensions = 0., 0
        pattern_summary = []
        for rows, observed, _ in _groups(x):
            delta = x[np.ix_(rows, observed)].mean(axis=0) - mean[observed]
            term = float(len(rows) * (delta @ cho_solve(
                _factor(covariance[np.ix_(observed, observed)]), delta, check_finite=True)))
            if not np.isfinite(term) or term < 0:
                raise ValueError("Little kuadratik biçimi sonlu/negatif olmayan değil; kırpılmadı.")
            total += term
            dimensions += len(observed)
            pattern_summary.append(dict(n=len(rows), observed=[str(columns[j]) for j in observed]))
        degrees = int(dimensions - len(columns))
        result.update(statistic=float(total), df=degrees, patterns=pattern_summary)
        if degrees <= 0:
            result.update(status="NOT_APPLICABLE", reason="Pozitif serbestlik derecesi yok; örneğin kayıp örüntüsü bulunmayan tam veri.")
            return result
        probability = float(chi2.sf(total, degrees))
        if not np.isfinite(probability):
            raise ValueError("Asimptotik p değeri sonlu değil.")
        result.update(status="ASYMPTOTIC", p=probability,
                      p_status="ASYMPTOTIC / NORMAL-MODEL ASSUMPTION / NOT CALIBRATION-CERTIFIED",
                      reason="Normal model altında asimptotik test; MCAR kabul/kanıt kararı üretilmez.")
    except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
        result.update(status="REFUSED", statistic=None, df=None, p=None, p_status="WITHHELD", reason=str(exc))
    return result


def analyze_gaussian(frame, columns, *, variable_types, assume_normal=False,
                     test_mcar=False, max_iter=DEFAULT_MAX_ITER, tol=DEFAULT_TOL):
    """One recorded analysis call; reuse exactly one normal ML fit."""
    fitted=fit_em(frame,columns,variable_types=variable_types,assume_normal=assume_normal,
                  max_iter=max_iter,tol=tol)
    if test_mcar:
        return little_mcar(frame,columns,variable_types=variable_types,assume_normal=assume_normal,
                           max_iter=max_iter,tol=tol,fit_result=fitted)
    return fitted


def analyze_gaussian(frame, columns, *, variable_types, assume_normal=False, test_mcar=False,
                     max_iter=DEFAULT_MAX_ITER, tol=DEFAULT_TOL):
    """One recorded primary analysis; share one ML fit without refitting for Little."""
    fitted=fit_em(frame,columns,variable_types=variable_types,assume_normal=assume_normal,
                  max_iter=max_iter,tol=tol)
    if test_mcar:
        return little_mcar(frame,columns,variable_types=variable_types,assume_normal=assume_normal,
                           max_iter=max_iter,tol=tol,fit_result=fitted)
    return fitted
