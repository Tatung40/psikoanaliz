"""Observed-response marginal ML for GRM, PCM, GPCM and NRM: any N, J, common category count and response mask.

Library EM endpoint -> safeguarded joint Newton on the same likelihood, box, N(0,1) scale and GH61 nodes -> the
unchanged full-information audit of core.polytomous_information, plus score/person <= 1e-9. Numerical curvature only.
"""
import hashlib
from importlib.metadata import version
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from core.irt_joint_newton import NotSolved, ascend
from core.polytomous_information import Marginal, Refusal, audit, coordinates, layout, require, terms

VERSION = "observed-polytomous-newton-louis-v1"
NATURAL_VERSION = VERSION + "+natural-space-1"     # separate label: outside the limits there is no coverage evidence
SETTINGS = dict(max_iter=500, tol=1e-4, n_quadpts=61)
MODELS = ("GRM", "PCM", "GPCM", "NRM")
REGISTERED = (500, 8, 4)                  # masked historical profile keeps its own settings, evidence and code path
NATURAL = ("GRM", "GPCM")                 # models with the optional search over a > 0 and every real threshold or step
AGREE = 1e-3                              # frozen parameter and relative SE tolerance of the reference protocol
MARGIN = 1e-4                             # unchanged wall margin of core.polytomous_information.physical
REASONS = {
    "PROFILE": "Bu sayısal çözüm yalnız GRM, PCM, GPCM ve NRM için ML ile, 500 iterasyon, 0.0001 tolerans ve 61 düğümle kullanılabilir.",
    "DATA": "En az üç madde, benzersiz madde adları, yanıtı olan en az 30 kişi ve 0'dan başlayan kategori kodları gerekir.",
    "CATEGORY": "Her maddede tanımlı her kategoriden en az bir yanıt gerekir. Eksik kategori: ",
    "LIKELIHOOD": "Kütüphane olabilirliği ile gözlenen yanıtlardan hesaplanan olabilirlik uyuşmuyor.",
    "BOUNDARY": "İç nokta çözümü yok: bir parametre sınırda ya da eşikler çakışıyor. Madde: ",
    "NATURAL": "Kütüphanenin arama sınırları dışında da doğrulanabilir bir ML çözümü bulunamadı; sonuç üretilmedi.",
    "NODES": "Çözüm daha ince integral düğümleriyle doğrulanmadı; sonuç üretilmedi.",
    "NATURAL_MODEL": "Sınır dışı arama yalnız GRM, GPCM, 2PL ve 3PL için ML ile kullanılabilir.",
    "STALL": "Ortak Newton çözümü durağan noktaya ulaşamadı; sonuç üretilmedi.",
    "AUDIT": "Gözlenen bilgi denetimi geçmedi; sonuç üretilmedi. Kod: ",
}


def refuse(code, detail=""):
    raise ValueError(REASONS[code] + detail)


def box(model, J, C, natural=False):
    m = C - 1
    if natural:
        return np.tile(np.array([(0., np.inf)] + [(-np.inf, np.inf)] * m), (J, 1)).T
    row = ([(-5., 5.)] * m + [(-6., 6.)] * m if model == "NRM" else
           ([] if model == "PCM" else [(.1, 5.)]) + [(-6., 6.)] * m)
    return np.tile(np.array(row), (J, 1)).T


class Engine(Marginal):
    """Adds the objective value to the existing score and Louis information."""
    def __init__(self, x, model, C, nodes=61):
        z, w = np.polynomial.hermite.hermgauss(nodes)
        super().__init__(x, model, C, z * np.sqrt(2), w / np.sqrt(np.pi))
        self.shape = (self.j, len(layout(model, C)))

    def __call__(self, v, information=False):
        v = v.reshape(self.shape)
        if information:
            return self.evaluate(v)[:3]
        p, S, _ = terms(self.model, v, self.nodes, False)
        r = self.flat @ p.transpose(0, 2, 1).reshape(self.j * self.c, -1) + self.lw
        den = logsumexp(r, axis=1)
        weight = (np.exp(r - den[:, None]).T @ self.flat).reshape(-1, self.j, self.c).transpose(1, 0, 2)
        return den.sum(), np.einsum("jqc,jqck->jk", weight, S).ravel()

    def feasible(self, v):
        return self.model != "GRM" or bool(np.all(np.diff(v.reshape(self.shape)[:, 1:]) > MARGIN))


def _check(x, model, C, names):
    x = np.asarray(x, float)
    if (x.ndim != 2 or x.shape[1] < 3 or np.isinf(x).any() or not isinstance(C, (int, np.integer)) or not 3 <= C <= 20
            or not np.isin(x[np.isfinite(x)], np.arange(C)).all() or np.count_nonzero(~np.isnan(x).all(1)) < 30
            or names is None or len(names) != x.shape[1] or len(set(names)) != len(names)):
        refuse("DATA")
    empty = [f"{names[j]}={c}" for j in range(x.shape[1]) for c in range(C) if not (x[:, j] == c).any()]
    if empty:
        refuse("CATEGORY", ", ".join(empty[:10]))
    return x


def _parameters(model, v):
    if model == "NRM":
        k = v.shape[1] // 2
        zero = np.zeros((len(v), 1))
        return dict(slopes=np.c_[zero, v[:, :k]], intercepts=np.c_[zero, v[:, k:]])
    field = "thresholds" if model == "GRM" else "steps"
    return {field: v.copy()} if model == "PCM" else {"discrimination": v[:, 0].copy(), field: v[:, 1:].copy()}


def _confirm(e, x, v, lower, upper):
    """Outside the library's limits: same maximum from a neutral start, and a GH61 solution that finer nodes repeat."""
    neutral = np.tile(np.r_[1., np.linspace(-1., 1., e.c - 1)], e.j)
    fine = Engine(x, e.model, e.c, 241)
    try:
        again = ascend(e, neutral, e.n, lower, upper, e.feasible)[0]
        close = ascend(fine, v, e.n, lower, upper, e.feasible)[0]
    except NotSolved:
        refuse("NATURAL")
    if not np.max(abs(again - v)) <= AGREE:
        refuse("NATURAL")
    se = []
    for engine, point in ((e, v), (fine, close)):
        info = engine(point, True)[2]
        eig = np.linalg.eigvalsh(info)
        if not (eig[0] > 0 and eig[-1]/eig[0] <= 1e8):
            refuse("NODES")
        se.append(np.sqrt(np.diag(np.linalg.inv(info))))
    if not (np.max(abs(close - v)) <= AGREE and np.max(abs(se[1] / se[0] - 1)) <= AGREE):
        refuse("NODES")


def fit_numeric(x, model, n_categories, items, natural=False):
    """natural=True searches the model's own parameter space instead of the library's limits. Same likelihood and gates."""
    import dataclasses
    import mirt
    from core.irt_python_mirt_adapter import PythonMirtResult
    names = tuple(map(str, items)) if items is not None else None
    if type(natural) is not bool or version("mirt") != "1.2.0" or model not in MODELS:
        refuse("PROFILE")
    if natural and model not in NATURAL:
        refuse("NATURAL_MODEL")
    x = _check(x, model, n_categories, names)
    C = int(n_categories)
    fit = mirt.fit_mirt(x, model=model, n_categories=C, priors=None, compute_standard_errors=False, **SETTINGS)
    for value, target in ((fit.latent_mean, [0.]), (fit.latent_covariance, [[1.]])):
        if value is not None and not np.array_equal(value, target):
            refuse("LIKELIHOOD")
    e = Engine(x, model, C)
    start = coordinates(model, fit.model.parameters)
    if fit.model.n_factors != 1 or fit.n_observations != len(x) or start.shape != e.shape or not np.isfinite(start).all():
        refuse("LIKELIHOOD")
    lower, upper = box(model, x.shape[1], C, natural)
    owner = lambda index: ", ".join(dict.fromkeys(names[i // e.shape[1]] for i in index))
    if not e.feasible(start):
        refuse("BOUNDARY", owner(np.flatnonzero(np.diff(start[:, 1:]).min(1) <= MARGIN) * e.shape[1]))
    before = e(start.ravel())[0]
    if not np.isfinite([before, fit.log_likelihood]).all() or abs(before - fit.log_likelihood) > 1e-6 * max(1., abs(before)):
        refuse("LIKELIHOOD")
    try:                                   # EM is only a start: the audit below, not EM's flag, decides convergence
        v, steps, _ = ascend(e, start.ravel(), len(x), lower + MARGIN, upper - MARGIN, e.feasible)
    except NotSolved as error:
        refuse("NATURAL" if natural and error.code == "STALL" else error.code,
               owner(error.index) if error.code == "BOUNDARY" else "")
    if natural:
        _confirm(e, x, v, lower + MARGIN, upper - MARGIN)
    v = v.reshape(e.shape)
    ll = float(e(v.ravel())[0])
    try:
        rec = audit(e, v, ll)
        require(rec["score"] <= 1e-9, "STATIONARITY")
    except Refusal as error:
        refuse("AUDIT", str(error))
    fitted = fit.model.copy()
    fitted.set_parameters(**_parameters(model, v))
    if not np.array_equal(coordinates(model, fitted.parameters), v):
        refuse("LIKELIHOOD")
    fitted._is_fitted = True
    actual = np.asarray(fitted.probability(e.nodes[:, None])).transpose(1, 0, 2)
    if not np.isfinite(actual).all() or actual.shape != rec["probability"].shape or np.max(abs(actual - rec["probability"])) > 1e-10:
        refuse("LIKELIHOOD")
    fresh = dataclasses.replace(fit, model=fitted, log_likelihood=ll, log_posterior=None, n_parameters=v.size,
                                aic=2 * v.size - 2 * ll, bic=v.size * np.log(len(x)) - 2 * ll, standard_errors={}, vcov=None,
                                vcov_labels=None, se_method=None, refit_recipe=None, n_iterations=fit.n_iterations + steps,
                                converged=True)
    route = NATURAL_VERSION if natural else VERSION
    out = PythonMirtResult("python_mirt", model, *x.shape, C, fresh, estimation="ML",
                           solver_settings=dict(SETTINGS, solver=route), scientific_status="Numerical curvature only")
    out.masked_profile = dict(case=model, common=False, steps=steps, solver=route, partial=bool(np.isnan(x).any()),
                              names=names, em_converged=bool(fit.converged), gain=ll - float(before),
                              move=float(np.max(abs(v - start))))
    if natural:
        low, high = box(model, x.shape[1], C)
        flat = v.ravel()
        out.masked_profile.update(natural=True, outside=tuple(
            names[i // e.shape[1]] for i in np.flatnonzero((flat <= low + MARGIN) | (flat >= high - MARGIN))))
    out.numeric_review = (rec["covariance"].tobytes(),
                          tuple((k, float(rec[k])) for k in ("LL", "score", "condition", "stability")))
    out.numeric_binding = _binding(out, x)
    return out


def _binding(out, x):
    from core.irt_observed_binary import _binding as shared
    h = hashlib.sha256(shared(out, x))
    for name in ("irt_observed_polytomous.py", "irt_joint_newton.py", "polytomous_information.py"):
        h.update((Path(__file__).with_name(name)).read_bytes())
    return h.digest()


def verified(out, x, items=None):
    profile = getattr(out, "masked_profile", None) or {}
    route = NATURAL_VERSION if profile.get("natural") else VERSION
    if (profile.get("solver") != route or not hasattr(out, "numeric_review")
            or out.solver_settings != dict(SETTINGS, solver=route) or out.numeric_binding != _binding(out, x)
            or (items is not None and tuple(map(str, items)) != profile["names"])):
        raise ValueError("Sonuç, yanıtlar veya madde sırası bu sayısal çözümle eşleşmiyor.")
    return out.model


def tables(out, x, items):
    """Point, observed-information SE and the full covariance, item by item. No interval."""
    import pandas as pd
    model = verified(out, x, items)
    fields = layout(model, out.n_categories)
    label = {"discrimination": "a", "thresholds": "threshold", "steps": "step", "slopes": "a", "intercepts": "d"}
    text = lambda f, k: "a" if f == "discrimination" else f"{label[f]}{k + (f in ('thresholds', 'steps'))}"
    labels = [f"{name}:{text(f, k)}" for name in map(str, items) for f, k in fields]
    V = np.frombuffer(out.numeric_review[0], dtype=float).reshape(len(labels), len(labels))
    v = coordinates(model, out.fit.model.parameters).ravel()
    r = dict(out.numeric_review[1])
    p = out.masked_profile
    table = pd.DataFrame({"Parametre": labels, "Kestirim": v, "Gözlenen bilgi eğrilik SS": np.sqrt(np.diag(V))})
    cov = pd.DataFrame(V, index=labels, columns=labels).rename_axis("Parametre").reset_index()
    return dict(tables={"Madde_Egrilik_SS": table, "Ortak_Kovaryans": cov},
                metadata=dict(LogLik=r["LL"], LogPrior=0., Amaç=r["LL"], KKT_N=r["score"], Koşul=r["condition"],
                              Kararlılık=r["stability"], Kestirim_yolu=p["solver"], Newton=p["steps"],
                              EM_yakınsadı=p["em_converged"], LogLik_artışı=p["gain"], GA_p="WITHHELD",
                              **({"Kütüphane_sınırı_dışı": ", ".join(dict.fromkeys(p["outside"]))} if p.get("outside") else {})))
