import copy
import numpy as np
import pandas as pd
import pytest
from core.gtheory_qualified_prmse import qualified_prmse,ASSUMPTION

def cached():
 return dict(status="LIBRARY TESTED",settings=dict(design="p x i",fixed_facets=[]),
             counts=dict(p=8,i=4),
             variance=pd.DataFrame({"Variance":[2.,.4,4.],"coefficient_variance":[2.,.4,4.]},index=["p","i","p:i"]))

def test_population_prediction_risk_identity_without_fitting():
 r=cached();before=copy.deepcopy(r)
 out=qualified_prmse(r,assumptions=ASSUMPTION);v=out["table"].iloc[0]
 # Exact polynomial Gaussian integration, not simulation or a fitted model.
 q,w=np.polynomial.hermite.hermgauss(3);q=q*np.sqrt(2);w=w/np.sqrt(np.pi)
 T=np.sqrt(2)*q[:,None];error=q[None,:];predict=(2/3)*(T+error)
 risk=float(np.sum(np.outer(w,w)*(T-predict)**2))
 assert abs(risk-v.population_prediction_MSE)<1e-12
 assert abs(1-risk/2-v.PRMSE)<1e-12 and v.PRMSE==v["Eρ²"]
 assert abs(v.PRMSE-2/3)<1e-12
 # Raw-score risk would give .5, so that different estimand is not substituted.
 assert abs(v.PRMSE-.5)>.1
 pd.testing.assert_frame_equal(r["variance"],before["variance"])

@pytest.mark.parametrize("kind",["assumption","negative","clipping","fixed","unvalidated","incomplete"])
def test_unsupported_targets_refused(kind):
 r=cached();assumptions=ASSUMPTION
 if kind=="assumption":assumptions=None
 if kind=="negative":r["variance"].loc["p:i","Variance"]=-1
 if kind=="clipping":r["variance"].loc["p:i","coefficient_variance"]=0
 if kind=="fixed":r["settings"]["fixed_facets"]=["i"]
 if kind=="unvalidated":r["status"]="NOT CERTIFIED"
 if kind=="incomplete":r["variance"]=r["variance"].drop("i")
 with pytest.raises(ValueError):qualified_prmse(r,assumptions=assumptions)
