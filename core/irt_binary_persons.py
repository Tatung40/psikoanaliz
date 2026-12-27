"""1PL-4PL and GRM/PCM/GPCM/NRM conditional EAP from the supported Python mirt scoring API (mirt.fscores).

No recalibration, finite plotting-grid substitution, or inference certification.
The posterior SD conditions on fitted items; it is not a frequentist SE/CI.
"""
import numpy as np
import pandas as pd

SCORING_VERSION = "library-gh121-241-481-exact-posterior-v5"
QUADRATURE_TOL = 1e-6


def binary_person_abilities(outcome, responses, identifiers=None):
    import mirt
    poly = outcome.model in ("GRM", "PCM", "GPCM", "NRM")
    if outcome.model not in ("1PL", "2PL", "3PL", "4PL") and not poly:
        raise ValueError("Bu yol 1PL-4PL ve GRM/PCM/GPCM/NRM içindir; Rasch, RSM ve çok boyutlu modellerin yolu değiştirilmedi.")
    fit = outcome.fit
    if not bool(getattr(fit, "converged", False)):
        raise ValueError("Yakınsamayan kalibrasyondan kişi kestirimi üretilmez.")
    x = np.asarray(responses, float)
    codes = np.arange(int(outcome.n_categories)) if poly and outcome.n_categories else np.array([0, 1])
    if x.ndim != 2 or x.shape[1] != outcome.n_items or not len(x) or not np.isfinite(x).all() or not np.isin(x, codes).all():
        raise ValueError("Aynı madde sırasıyla, eksiksiz ve modelin kategori kodlarıyla (0, 1, ...) yanıtlar gerekir.")
    for name, expected in (("latent_mean", [0.]), ("latent_covariance", [[1.]])):
        value = getattr(fit, name, None)
        if value is not None and not np.array_equal(np.asarray(value, float), expected):
            raise ValueError("Yalnız tek boyutlu N(0,1) latent ölçek doğrulandı.")
    if getattr(getattr(fit, "model", None), "n_factors", 1) != 1:
        raise ValueError("Çok boyutlu kişi kestirimi bu yolda desteklenmiyor.")
    ids = pd.Series(list(identifiers) if identifiers is not None else np.arange(1, len(x)+1))
    if len(ids) != len(x) or ids.isna().any() or ids.duplicated().any():
        raise ValueError("Kişi kimlikleri aynı satır sırasıyla eksiksiz ve benzersiz olmalıdır.")
    def score(nodes):
        scored = mirt.fscores(fit, x.astype(int), method="EAP", n_quadpts=nodes, person_ids=ids.tolist())
        theta = np.asarray(scored.theta, float).reshape(-1)
        sd = np.asarray(scored.standard_error, float).reshape(-1)
        if theta.shape != (len(x),) or sd.shape != theta.shape or not np.array_equal(scored.person_ids, ids):
            raise ValueError("Kütüphane kişi sırası/boyutu uyuşmuyor.")
        if not np.isfinite(np.r_[theta, sd]).all() or np.any(sd <= 0):
            raise ValueError("Sonlu EAP ve pozitif koşullu posterior SS gerekir.")
        return theta, sd

    def gap(a, b):
        return max(float(np.max(abs(u - v))) for u, v in zip(a, b))

    # Reported values are GH241. Their accuracy is verified against a finer grid under the unchanged tolerance:
    # GH121 first (registered pair); only if GH121 itself is too coarse, GH241 is checked against GH481.
    # The tolerance is never relaxed and nothing is shown when GH241 is not within it.
    g121, g241 = score(121), score(241)
    results, delta, check = [g121, g241], gap(g121, g241), "GH121"
    if delta > QUADRATURE_TOL:
        delta, check = gap(g241, score(481)), "GH481"
    if delta > QUADRATURE_TOL:
        raise ValueError(f"Kişi quadrature denetimi geçmedi: GH241/GH481 farkı {delta:.3g}; çıktı kapalı.")
    # Every library grid shares one probability floor (1e-10), so agreeing grids can agree on a wrong posterior. The floor-free
    # posterior with a proved error bound decides: library values within the same tolerance stay bit for bit, others are replaced.
    from core.irt_exact_eap import METHOD, corrected
    theta, sd, new, bound = corrected(fit.model, outcome.model, x, *results[-1])
    return pd.DataFrame({
        "Birey": ids, "Ham puan": x.sum(axis=1).astype(int),
        "Yetenek (θ)": theta, "SH (θ)": sd, "Posterior SS (θ)": sd,
        "Yöntem": np.where(new, METHOD, f"EAP (mirt.fscores GH241; {check} denetimli)"),
        "Model": outcome.model,
        "Belirsizlik türü": "Madde kestirimlerine koşullu posterior SS; örnekleme SH/GA değil",
        "Bilimsel durum": "NOT CERTIFIED — kişi geri kazanımı/kapsaması doğrulanmadı",
        "Quadrature max fark": np.where(new, bound, delta),
    })
