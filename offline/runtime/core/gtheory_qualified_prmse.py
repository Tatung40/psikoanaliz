"""Qualified population PRMSE identity; cached variance components only, no fitting."""
import numpy as np
import pandas as pd
from core.generalizability_advanced import _terms, _coefficient_row

ASSUMPTION = "Gaussian independent universe and relative error; known population mean and variance components"

def qualified_prmse(result, *, assumptions=None):
    """For X=mu+T+e, report PRMSE of E[T|X], never of the raw score or arbitrary BLUP."""
    if assumptions != ASSUMPTION:
        raise ValueError("Explicit population assumptions are required; not inferable from fitted data.")
    settings=result["settings"];design=settings["design"]
    if settings.get("fixed_facets") or result["status"] not in ("LIBRARY TESTED","NUMERICALLY VALIDATED"):
        raise ValueError("Only validated random-facet point results are eligible.")
    counts=result["counts"]
    if set(counts)!=set(__import__("core.generalizability",fromlist=["DESIGNS"]).DESIGNS[design]) or any(type(n)is not int or n<2 for n in counts.values()):
        raise ValueError("A balanced D-target with positive integer replication is required.")
    variance=result["variance"];terms,residual=_terms(design)
    if set(variance.index)!=set(terms+[residual]):
        raise ValueError("Complete original variance-component decomposition required.")
    raw=variance["Variance"].to_numpy(float);used=variance["coefficient_variance"].to_numpy(float)
    if not np.isfinite(raw).all() or (raw<0).any() or not np.array_equal(raw,used):
        raise ValueError("No clipped, negative or nonfinite variance components.")
    row=_coefficient_row(variance,design,counts)
    U,E=row["universe"],row["relative_error"]
    rho=row["rho^2"]
    mse=U*E/(U+E)
    # Identity: risk of the population conditional mean is U*E/(U+E).
    return {"table":pd.DataFrame([{"Eρ²":rho,"PRMSE":rho,"population_prediction_MSE":mse,
                                  "universe_variance":U,"relative_error":E}]),
            "status":"QUALIFIED MODEL-BASED IDENTITY; NOT UNIVERSAL CERTIFICATION",
            "estimand":"1-E[(T-E[T|X])²]/Var(T), relative-score Gaussian population",
            "assumptions":ASSUMPTION,
            "limitations":"Plug-in components give a model-based estimate, not empirical out-of-sample PRMSE. Known mean/components assumed; estimation uncertainty excluded. Not absolute Phi, raw-score MSE, arbitrary person BLUP, MNAR or general multivariate REML.",
            "new_fits":0,"original_inventory_promotions":0}
