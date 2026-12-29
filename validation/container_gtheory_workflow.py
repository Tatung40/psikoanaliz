"""G-theory user workflow with the installed R lme4: page, analysis, exports, both languages.

Runs inside the production image (docker run ... python validation/container_gtheory_workflow.py) or in any
environment that has the pinned runtime. Nothing is simulated or replaced: the page calls scripts/gtheory_reml.R.
References: closed-form mean squares for balanced data with positive components, where REML equals ANOVA, and a
dense restricted likelihood maximised with SciPy for the data with missing cells.
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import generalizability_advanced as ga  # noqa: E402
from core import gtheory as G  # noqa: E402
from tools.audit_i18n import NAMES, has_turkish  # noqa: E402

PAGE = "Genellenebilirlik Kuramı (G ve D Çalışmaları)"
FILES = {"gt_xlsx", "gt_zip", "gt_r", "gt_csv", "gt_png", "academic_word", "repro_zip"}


def balanced_reference(d):
    x = d.pivot(index="p", columns="i", values="score").to_numpy(float)
    n, k = x.shape
    row, col, m = x.mean(1), x.mean(0), x.mean()
    residual = ((x-row[:, None]-col+m)**2).sum()/((n-1)*(k-1))
    p = (k*((row-m)**2).sum()/(n-1)-residual)/k
    i = (n*((col-m)**2).sum()/(k-1)-residual)/n
    return {"p": p, "i": i, "p:i": residual}


def reml_reference(d):
    """Restricted likelihood of the crossed p x i x r design from its dense covariance matrix."""
    y = d.score.to_numpy(float)
    scale = y.std()
    z = (y-y.mean())/scale
    keys = {"p": ["p"], "i": ["i"], "r": ["r"], "p:i": ["p", "i"], "p:r": ["p", "r"], "i:r": ["i", "r"]}
    same = [np.logical_and.reduce([np.equal.outer(d[c].to_numpy(), d[c].to_numpy()) for c in v]).astype(float)
            for v in keys.values()]
    one = np.ones(len(z))

    def objective(t):
        v = sum(np.exp(a)*k for a, k in zip(t, same))+np.exp(t[-1])*np.eye(len(z))
        s, logdet = np.linalg.slogdet(v)
        w = np.linalg.solve(v, np.c_[one, z])
        a = one@w[:, 0]
        e = z-one*(one@w[:, 1])/a
        return .5*(logdet+np.log(a)+e@np.linalg.solve(v, e))
    best = min((minimize(objective, np.full(7, start), method="L-BFGS-B", bounds=[(-25, 5)]*7,
                         options=dict(maxiter=5000, ftol=1e-15, gtol=1e-9)) for start in (-1., -3.)), key=lambda r: r.fun)
    return dict(zip([*keys, "p:i:r"], np.exp(best.x)*scale**2)), best.fun, objective, scale


def shown(at):
    out = []
    for e in at.main:
        # A choice widget holds the canonical value; the person reads its translated options.
        choices = getattr(e, "options", None)
        out += [str(v) for v in choices or []]
        for name in ("label", "body", "help", "placeholder") if choices else ("value", "label", "body", "help", "placeholder"):
            v = getattr(e, name, None)
            if isinstance(v, str):
                out.append(v)
        if isinstance(getattr(e, "value", None), pd.DataFrame):
            # The page keeps canonical column names and shows translated labels from the column configuration.
            config = json.loads(e.proto.columns or "{}")
            for c in e.value.columns:
                out.append(str(config.get(str(c), {}).get("label") or c))
                if not pd.api.types.is_numeric_dtype(e.value[c]):
                    out += [str(v) for v in e.value[c]]
    return out


def workflow(data, design, locale):
    at = AppTest.from_file(str(ROOT/"app.py"), default_timeout=240)
    for k, v in dict(raw_df=data, nav_page=PAGE, gt_design=design, _presentation_locale=locale).items():
        at.session_state[k] = v
    at.run()
    assert not at.exception and not at.error, (at.exception, at.error)
    at.button(key="gt_run").click().run()
    assert not at.exception and not at.error, (at.exception, [e.value for e in at.error])
    at.radio(key="_presentation_locale_control").set_value(locale).run()
    assert at.session_state["_presentation_locale"] == locale
    result = at.session_state["gt_result"]
    assert not result["refused"], result["refused"]
    reml = result["estimates"][G.REML]
    assert reml["diagnostics"]["verified"] and reml["diagnostics"]["versions"]["lme4_DESCRIPTION"] == "2.1-0"
    assert FILES <= {b.key for b in at.get("download_button")}
    leaks = sorted({line for text in shown(at) for line in text.splitlines()
                    if locale == "en" and has_turkish(NAMES.sub("", line))})
    from reports import gtheory_outputs as O
    from ui.dimensionality_localfit_view import _xlsx
    facets = {f: f for f in result["plan"]["facets"]}
    book = pd.read_excel(io.BytesIO(_xlsx(O.full_tables(result, facets, {}))), sheet_name=None)
    exported = next(t for name, t in book.items() if name.startswith("REML"))
    np.testing.assert_allclose(exported["Varyans kestirimi"], reml["table"].raw, rtol=1e-12)
    if locale == "en":
        script = O.r_script(result, data, facets, "score", {}, "en")
        leaks += [f"script: {line}" for line in script.splitlines() if has_turkish(NAMES.sub("", line))]
    return result, leaks


def main():
    full = ga.example("balanced")
    cases = {"p x i": full[full.r == 0].drop(columns="r").reset_index(drop=True), "p x i x r": ga.example("unbalanced")}
    out, ok = {}, True
    for design, data in cases.items():
        values = {}
        for locale in ("tr", "en"):
            result, leaks = workflow(data, design, locale)
            values[locale] = result["estimates"][G.REML]["table"].raw
            ok &= not leaks
            out[f"{design} {locale}"] = dict(estimators=list(result["estimates"]), untranslated=leaks)
        np.testing.assert_array_equal(values["tr"], values["en"])
        got = values["tr"].to_dict()
        if design == "p x i":
            ref = balanced_reference(data)
            gap = max(abs(got[k]-ref[k])/ref[k] for k in ref)
            out[design] = dict(reference="closed-form mean squares", max_relative_difference=gap)
        else:
            ref, best, objective, scale = reml_reference(data)
            f = objective(np.log([max(got[k], 1e-12)/scale**2 for k in ref]))
            gap = max(abs(got[k]-ref[k]) for k in ref)/sum(ref.values())
            out[design] = dict(reference="dense restricted likelihood", max_difference_in_total_variance=gap,
                               deviance_gap=2*(f-best))
            ok &= abs(2*(f-best)) < 1e-4
        ok &= gap < 1e-4
        out[design].update(versions=result["estimates"][G.REML]["diagnostics"]["versions"], variance=got)
    out["passed"] = bool(ok)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
