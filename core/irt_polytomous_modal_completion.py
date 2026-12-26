"""Finish MAP and MLE person scores of GRM, PCM, GPCM and NRM that failed only the stationarity check.

The item response functions are log-concave in theta: PCM, GPCM and NRM are exponential families in theta, and each
GRM category is an interval probability of a logistic density, which is log-concave. A stationary point with negative
curvature is therefore the unique maximum. Other rows, methods, limits and tolerances stay as they are.
"""
import numpy as np
from core.irt_binary_methods import modal_diagnostics
from core.irt_polytomous_methods import SCORING_VERSION as NATIVE_VERSION, _information, person_scores as _native_scores

SCORING_VERSION = NATIVE_VERSION + "+modal-completion-1"
KKT_TOL = 1e-5                                       # the existing limit of core.irt_polytomous_methods


def person_scores(outcome, responses, *, method, identifiers=None):
    import mirt
    if hasattr(outcome, "numeric_binding"):
        from core.irt_observed_polytomous import verified
        verified(outcome, responses)
    frame = _native_scores(outcome, responses, method=method, identifiers=identifiers)
    if method == "WLE" and (getattr(outcome, "masked_profile", None) or {}).get("natural"):
        from core.irt_wle_guard import checked_scores
        return checked_scores(outcome, frame, np.asarray(responses, float), method)
    if method not in ("MAP", "MLE"):
        return frame
    bad = np.flatnonzero(frame["Durum"].str.startswith("Durağanlık"))
    if not len(bad):
        return frame
    x = np.asarray(responses, float)[bad]
    name = "ML" if method == "MLE" else "MAP"
    model = outcome.fit.model
    start = np.asarray(mirt.fscores(outcome.fit, x, method=name, bounds=(-6., 6.)).theta, float).ravel()
    check = lambda t: modal_diagnostics(model, x, t, name)
    curvature = lambda t: (check(t - .001)["score"] - check(t + .001)["score"]) / .002
    t = np.where(np.isfinite(start), start, 0.)
    for _ in range(4):
        H = curvature(t)
        step = np.divide(check(t)["score"], H, out=np.zeros_like(t), where=H > 0)
        t = np.where(abs(t + step - start) <= .001, t + step, t)
    d, H = check(t), curvature(t)
    # Existing definitions: MAP reports observed log-posterior curvature, MLE the expected item information.
    info = H if name == "MAP" else _information(model, x, t)
    resolution = 64 * np.finfo(float).eps * np.maximum(1., abs(d["objective"]))
    ok = (np.isfinite(start) & (abs(start) < 6 - 1e-4) & (abs(t) < 6 - 1e-4) & (abs(t - start) <= .001) & np.isfinite(H) & (H > 0)
          & np.isfinite(info) & (info > 0) & (abs(d["projected_score"]) <= KKT_TOL) & (d["derivative_step_difference"] <= 1e-6)
          & (d["objective"] >= check(np.where(np.isfinite(start), start, 0.))["objective"] - resolution))
    for i in np.flatnonzero(ok):
        frame.loc[bad[i], ["Yetenek (θ)", "SH (θ)", "KKT artık", "Durum"]] = [
            t[i], 1 / np.sqrt(info[i]), d["projected_score"][i], "Hesaplandı; maddelere koşullu (Newton ile tamamlandı)"]
    return frame
