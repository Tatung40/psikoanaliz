"""Actual archived lme4 boundary results; no new fits or R."""
import io,json
from pathlib import Path
import numpy as np,pandas as pd,pytest
from core import generalizability_advanced as ga
from core.generalizability_boundary import audit
ROOT=Path(__file__).resolve().parents[1]
@pytest.mark.parametrize("case",(4,9))
def test_identified_boundary_point_matches_archived_independent_R(case):
 e=json.loads((ROOT/"validation/gtheory_advanced/evidence.json").read_text());prefix="test_independent_r_reml_mappin"+str(case)+"/"
 files={v["path"][len(prefix):]:v["content"]for v in e["files"]if v["path"].startswith(prefix)}
 df=pd.read_csv(io.StringIO(files["normalized.csv"]));settings=json.loads(files["settings.json"]);scale=settings["score_scale"]
 var=pd.read_csv(io.StringIO(files["python_variance.csv"])).set_index("source")
 # Original normalized score and original-unit variances reconstructed consistently.
 df.score=df.score*scale+settings["score_center"]
 got=audit(df,var,"p x (i:r)");assert got["passed"],got
 assert settings["convergence"]["singular"] and not settings["convergence"]["converged"] # preserve old flags
 counts={"p":8,"r":3,"i":4}
 result=dict(status="BOUNDARY POINT / LIMITED NUMERICAL",variance=var,counts=counts,settings=dict(design="p x (i:r)",boundary_variance_audit=got))
 scenarios={"p":[8],"r":[3,6],"i":[4,8]};d=ga.d_study(result,scenarios)
 for ref in pd.read_csv(io.StringIO(files["reference/coefficients.csv"])).itertuples():
  row=d[(d.r==3*ref.multiplier)&(d.i==4*ref.multiplier)].iloc[0]
  for name in ("universe","relative_error","absolute_error"):assert row[name]==pytest.approx(getattr(ref,name)*scale**2,rel=1e-8)
  for name in ("relative_sem","absolute_sem"):assert row[name]==pytest.approx(getattr(ref,name)*scale,rel=1e-8)
  assert row["rho^2"]==pytest.approx(ref.rho,abs=1e-8)and row["phi^2"]==pytest.approx(ref.phi,abs=1e-8)
 bad=var.copy();bad.loc["p","Variance"]=-1
 assert not audit(df,bad,"p x (i:r)")["passed"]
 assert not audit(df,var,"p x i")["passed"]
