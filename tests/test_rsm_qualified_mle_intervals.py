import json
import numpy as np
import pandas as pd
import pytest
from core import irt_rsm_person_methods as R

def fixture():
 proof=json.loads((R.ROOT/"validation/global_output_batch2/RSM_EVIDENCE.json").read_text())
 point=json.loads(proof["files"]["point.json"])
 f=dict(steps=np.asarray(point["delta"])[:,None]+np.asarray(point["tau"])[None,:],sd=point["sigma"])
 t=pd.DataFrame({"Yetenek (θ)":[.4,np.nan],"SH (θ)":[.2,np.nan],"KKT artık":[1e-7,np.nan]})
 return f,t

def test_known_item_intervals_preserve_values_and_refusals():
 f,t=fixture();out=R._qualified_mle_intervals(f,t,"MLE",True)
 assert out.loc[0,"Estimate"]==.4 and out.loc[0,"Std. Error"]==.2
 assert out.loc[0,"Lower 95%"]==.4-1.96*.2
 assert out.loc[0,"Upper 95%"]==.4+1.96*.2
 assert np.isnan(out.loc[1,"Lower 95%"])
 assert "Lower 95%"not in t and "finite-test coverage unverified"in out.Method.iloc[0]
 pd.testing.assert_series_equal(out["Yetenek (θ)"],t["Yetenek (θ)"])

@pytest.mark.parametrize("bad",["MAP","EAPsum","declaration","point","sigma"])
def test_unsupported_estimands_and_points_refused(bad):
 f,t=fixture();method=bad if bad in("MAP","EAPsum")else"MLE"
 if bad=="point":f["steps"][0,0]+=.001
 if bad=="sigma":f["sd"]+=.001
 with pytest.raises(ValueError):R._qualified_mle_intervals(f,t,method,bad!="declaration")

def test_failed_stationarity_never_gets_interval():
 f,t=fixture();t.loc[0,"KKT artık"]=1.1e-5
 assert R._qualified_mle_intervals(f,t,"MLE",True)["Lower 95%"].isna().all()
