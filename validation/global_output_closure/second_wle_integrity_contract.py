"""Existing independent R outputs only; original-coordinate and tanh/boundary falsification."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pytest
ROOT=Path(__file__).resolve().parents[1]
def test_all128_existing_R_roots_in_original_coordinates_no_solver_rerun():
 from core.irt_mirt_weighted import archived_point
 from validation.global_output_batch2.mirt_wle_kernel import objective
 old=ROOT/"validation-output/master/native_wle/M255_native_complete/R_ROOTS_RAW.json"
 new=ROOT/"validation-output/master/canonical_root"
 from validation.global_output_closure.master_wle_production_contract import data
 cases=[("M255",data(),json.loads(old.read_text()))]
 import pandas as pd
 for case in ("M255_native_partial","EFA_native_complete","EFA_native_partial"):
  d=new/case;cases.append(("M255"if case.startswith("M255")else"EFA",pd.read_csv(d/"responses.csv").to_numpy(),json.loads((d/"R_EXACT_ROOTS_RAW.json").read_text())))
 count=0;max_gradient=0.;max_cov=0.
 for profile,x,rows in cases:
  fit=archived_point(profile=profile);p=fit.model.parameters
  for response,row in zip(x,rows):
   t=np.asarray(row["theta"]);_,g,H=objective(t,response,p["discrimination"],p["steps"]);assert np.max(abs(t))<6-1e-4
   max_gradient=max(max_gradient,float(np.max(abs(g))));assert np.max(abs(g))<=1e-5
   V=np.linalg.inv(np.asarray(row["Hessian"]));s=np.sqrt(np.diag(V));gap=float(np.max(abs(np.linalg.inv(H)-V)/np.outer(s,s)));max_cov=max(max_cov,gap);assert gap<=.001;count+=1
 assert count==128
 print("SECOND_WLE_ORIGINAL="+json.dumps(dict(rows=count,max_gradient=max_gradient,max_std_cov=max_cov,new_R=0,new_solvers=0,new_itemfits=0)))
def test_saturated_tanh_does_not_satisfy_original_score_and_boundary_refuses(monkeypatch):
 from core.irt_mirt_weighted import archived_point
 from validation.global_output_batch2 import mirt_wle_kernel as K
 import scipy.optimize
 fit=archived_point();p=fit.model.parameters;y=np.arange(10)%5
 theta=np.array([6*np.tanh(20.),0.]);_,g,_=K.objective(theta,y,p["discrimination"],p["steps"])
 compressed=g*np.array([6*(1-np.tanh(20.)**2),1.])
 assert abs(compressed[0])<1e-12 and abs(g[0])>1e-5
 for t in (theta,np.array([6-1e-5,0.]),np.array([0.,0.])):
  monkeypatch.setattr(scipy.optimize,"minimize",lambda *a,point=t,**k:SimpleNamespace(x=point,success=True,status=0,message="injected optimizer success",nit=0))
  z=K.estimate(y,p["discrimination"],p["steps"]);assert not z["valid"]
def test_runtime_does_not_trust_compressed_backend_KKT(monkeypatch):
 from core.irt_mirt_weighted import archived_point,person_scores
 from validation.global_output_batch2 import mirt_wle_kernel as K
 fit=archived_point();x=np.tile(np.arange(10)%5,(1,1))
 monkeypatch.setattr(K,"estimate",lambda *a,**k:dict(theta=np.array([6.,0.]),gradient=np.array([.5,0.]),KKT=0.,covariance=np.eye(2),valid=True))
 out=person_scores(fit,x);table=out["tables"]["WLE"]
 assert table[["F1","F2"]].isna().all().all()and table.KKT.iloc[0]==.5
 assert "beklenen Fisher"in out["metadata"]["WLE_uncertainty"]
