"""No fits, R calls or simulations."""
import copy
import numpy as np
import pandas as pd
import pytest
from core.conditional_link_regions import add_link_region,NOTE

def result(model="2PL",method="haebara"):
 return dict(meta={"Model ailesi":model,"Bağlantılama yöntemi":method,"A":1.1,"B":.2},
             tables={"AB kovaryansı":pd.DataFrame({"Parametre":["A","B"],"A":[.04,.01],"B":[.01,.09]})},warnings=[])

@pytest.mark.parametrize("model",["2PL","3PL","GRM","GPCM"])
@pytest.mark.parametrize("method",["haebara","stocking-lord"])
def test_full_covariance_region(model,method):
 x=result(model,method);old=copy.deepcopy(x);y=add_link_region(x);row=y["tables"]["Kosullu_AB_Bolgesi"].iloc[0]
 assert abs(row.Mahalanobis_kare_siniri-5.991464547107979)<1e-12
 assert row.V_AB==.01 and row.Sertifika==False and NOTE in y["warnings"]
 pd.testing.assert_frame_equal(x["tables"]["AB kovaryansı"],old["tables"]["AB kovaryansı"])
 assert x["meta"]==old["meta"]and not x["warnings"]
 C=np.array([[.04,.01],[.01,.09]])
 direction=np.linalg.cholesky(C)[:,0]*np.sqrt(row.Mahalanobis_kare_siniri)
 assert abs(direction@np.linalg.solve(C,direction)-row.Mahalanobis_kare_siniri)<1e-12

def test_unmatched_profiles_unchanged():
 x=result("PCM");assert add_link_region(x)is x

@pytest.mark.parametrize("bad",["negative","asymmetric","order"])
def test_invalid_covariance_withheld(bad):
 x=result()
 if bad=="negative":x["tables"]["AB kovaryansı"].loc[0,"A"]=-1
 if bad=="asymmetric":x["tables"]["AB kovaryansı"].loc[0,"B"]=.02
 if bad=="order":x["tables"]["AB kovaryansı"]["Parametre"]=["B","A"]
 with pytest.raises(ValueError):add_link_region(x)

def test_existing_gate_cannot_be_bypassed(monkeypatch):
 import core.equating_link_uncertainty as L
 def reject(*a,**k):raise ValueError("original scientific gate")
 monkeypatch.setattr(L,"_validated_link",reject)
 with pytest.raises(ValueError,match="original scientific gate"):L.link({},{},"haebara")
