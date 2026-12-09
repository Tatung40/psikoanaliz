import json
from pathlib import Path
import numpy as np,pandas as pd,pytest
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[2];RAW=ROOT/"validation-output/link3pl_production/raw"
P=json.loads((ROOT/"validation/global_output_closure/LINK3PL_INSTANCE_PROTOCOL.json").read_text())
S=dict(max_iter=1000,tol=1e-8,n_quadpts=61)
def data(form):
 rng=np.random.default_rng(P["seed_"+form]);N,J=P["N"],P["J"];a=np.array(P["true_a"]);b=np.array(P["true_b"]);c=np.array(P["true_c"])
 if form=="Y":a=a/1.15;b=1.15*b+.25
 th=rng.normal(size=N);x=(rng.random((N,J))<c+(1-c)*expit((th[:,None]-b)*a)).astype(float)
 assert np.array_equal(x,pd.read_csv(RAW/form/"data.csv").to_numpy(float));return x
def packet(form):
 from core.irt_python_mirt_adapter import fit_python_mirt
 from core.equating_link_uncertainty import sampling_packet,eligible_packet
 x=data(form);out=fit_python_mirt(x,model="3PL",estimation="ML",**S);assert eligible_packet(out)
 fresh=sampling_packet(out,x,["M%03d"%(j+1)for j in range(8)])
 ropt=json.loads((RAW/form/"R_OPTIM_RAW.json").read_text())
 assert np.max(abs(np.asarray(fresh["center"])-np.asarray(ropt["par"])))<=.001
 from validation.mega_scientific_closure.univariate_kernel import information
 cfg=dict(case="3PL",J=8,n_categories=2,fixed=False,common=False,estimation="ML")
 q,w=np.polynomial.hermite.hermgauss(61)
 info=information(cfg,out.fit.model,x,q*np.sqrt(2),w/np.sqrt(np.pi),np.asarray(fresh["center"]))
 assert info["preflight"]and abs(info["common_objective"]+ropt["value"])<=.001
 # Fixed-center R information/link comparisons use only the archived item point.
 import copy
 py=json.loads((RAW/form/"Python_INFORMATION.json").read_text());assert py["preflight"]
 frozen=copy.deepcopy(out);v=np.asarray(py["center"]);J=8
 frozen.fit.model.set_parameters(discrimination=v[:J],difficulty=v[J:2*J],guessing=v[2*J:])
 frozen.fit.log_likelihood=py["common_logLik"]
 return sampling_packet(frozen,x,["M%03d"%(j+1)for j in range(8)]),x,out
@pytest.mark.parametrize("form",["X","Y"])
def test_form_packet_matches_archived_actual_R(form):
 p,_,_=packet(form);r=json.loads((RAW/form/"R_INFORMATION.json").read_text());assert r["passed"]
 V=np.asarray(r["covariance"]);C=np.asarray(p["covariance"]);s=np.sqrt(np.diag(V))
 assert np.max(abs(C-V)/np.outer(s,s))<=.001 and np.all(abs(np.sqrt(np.diag(C))-s)<=1e-5+.001*s)
 assert np.max(abs(np.asarray(p["center"])-np.asarray(r["center"])))<=1e-12
def test_HB_SL_link_matches_archived_equateIRT():
 from core.equating_link_uncertainty import link
 px,_,_=packet("X");py,_,_=packet("Y");R=json.loads((RAW/"link"/"3PL"/"R_RAW.json").read_text())
 for m in("haebara","stocking-lord"):
  z=link(px,py,m,independent_forms_declared=True);t=z["tables"]["Bağlantılama belirsizliği"].iloc[0];r=R["methods"][m];V=np.asarray(r["covariance"]);s=np.sqrt(np.diag(V))
  C=z["tables"]["AB kovaryansı"].iloc[:,1:].to_numpy(float)
  assert max(abs(t["A"]-r["A"]),abs(t["B"]-r["B"]))<=1e-5 and np.all(abs(np.sqrt(np.diag(C))-s[:2])<=1e-5+.001*s[:2])and np.max(abs(C-V[:2,:2])/np.outer(s[:2],s[:2]))<=.001
  assert z["meta"]["Bilimsel durum"]=="AVAILABLE WITH LIMITED EVIDENCE"and"kapsaması doğrulanmadı"in z["warnings"][0]
def test_refusals_and_assets():
 from core.equating_link_uncertainty import link,sampling_packet
 from core.reproducible import _runtime_assets
 px,x,out=packet("X");py,_,_=packet("Y")
 with pytest.raises(ValueError):link(px,py,"haebara")
 bad=dict(px);bad["center"]=list(bad["center"]);bad["center"][0]+=.01
 with pytest.raises(ValueError):link(bad,py,"haebara",independent_forms_declared=True)
 with pytest.raises(ValueError):link(px,dict(px),"haebara",independent_forms_declared=True)
 with pytest.raises(ValueError):sampling_packet(out,x[:5999],["M%03d"%(j+1)for j in range(8)])
 paths={str(p.relative_to(ROOT))for p in _runtime_assets([dict(module="core.equating_link_uncertainty",function="link")])}
 assert"validation/global_output_closure/LINK3PL_INSTANCE_EVIDENCE.json"in paths
