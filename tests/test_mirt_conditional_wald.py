import copy
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from core.mirt_conditional_wald import add,NOTE

def fixture(model="2PL",q=2,partial=False):
 labels=["I1:a1","I1:d","rho12"];C=np.array([[.04,.01,.002],[.01,.09,.003],[.002,.003,.01]])
 outcome=dict(model=model,fit=SimpleNamespace(converged=True,model=SimpleNamespace(n_factors=q)),missing={}if partial else None,exploratory=False)
 meta=dict(Joint_information_fingerprint="passed-existing-gates",Joint_information_status="AVAILABLE WITH LIMITED EVIDENCE",Joint_information_score_per_person=1e-7,Joint_information_condition=10,Joint_information_stability=1e-5)
 result=dict(metadata=meta,tables={"Joint_parameter_SD":pd.DataFrame({"Parametre":labels,"Kestirim":[1.2,-.3,.2],"Ortak eğrilik SS":np.sqrt(np.diag(C))}),"Joint_parameter_covariance":pd.DataFrame(C,index=pd.Index(labels,name="Parametre"),columns=labels).reset_index()})
 return outcome,result

@pytest.mark.parametrize("model",["2PL","Rasch","PCM","GPCM","GRM","NRM"])
@pytest.mark.parametrize("q,partial",[(2,False),(2,True),(3,False),(3,True)])
def test_exact_supported_23_cells_and_unsupported_nominal_partial(model,q,partial):
 o,r=fixture(model,q,partial);old=copy.deepcopy(r)
 out=add(o,r,assumptions_declared=True)
 if model=="NRM"and q==3 and partial:assert"Conditional_item_Wald"not in out["tables"];return
 t=out["tables"]["Conditional_item_Wald"]
 assert t.Parameter.tolist()==["I1:a1","I1:d"]
 np.testing.assert_allclose(t["Lower 95%"],np.array([1.2,-.3])-1.96*np.array([.2,.3]),atol=0,rtol=0)
 assert t.Method.eq(NOTE).all()
 pd.testing.assert_frame_equal(r["tables"]["Joint_parameter_covariance"],old["tables"]["Joint_parameter_covariance"])
 assert r["metadata"]==old["metadata"]

@pytest.mark.parametrize("bad",["declaration","score","condition","stability","boundary","refusal","fingerprint","diagonal","asymmetry"])
def test_existing_gates_fail_closed(bad):
 o,r=fixture();declared=True
 if bad=="declaration":declared=False
 elif bad=="score":r["metadata"]["Joint_information_score_per_person"]=1.1e-5
 elif bad=="condition":r["metadata"]["Joint_information_condition"]=1.1e8
 elif bad=="stability":r["metadata"]["Joint_information_stability"]=.0011
 elif bad=="boundary":r["metadata"]["At_box_bound"]=True
 elif bad=="refusal":r["metadata"]["Joint_information_refusal"]="failed"
 elif bad=="fingerprint":r["metadata"].pop("Joint_information_fingerprint")
 elif bad=="diagonal":r["tables"]["Joint_parameter_SD"].loc[0,"Ortak eğrilik SS"]=.3
 elif bad=="asymmetry":r["tables"]["Joint_parameter_covariance"].iloc[0,2]=.02
 assert"Conditional_item_Wald"not in add(o,r,assumptions_declared=declared)["tables"]
