"""Numerical observed-item uncertainty, separate from unchanged P4-C1 interval gates.

The independent reference covers four frozen N300/J8/C4 centers only. Same-profile
runtime results have LIMITED evidence; never call this population CI certification.
No likelihood, estimator, prior, covariance algorithm or point estimate is changed.
"""
import json
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
PROOF=ROOT/"validation/global_output_batch3/ITEM_COVARIANCE_EVIDENCE.json"
SETTINGS=dict(max_iter=5000,tol=1e-8,n_quadpts=61)
STATUS="LIMITED EVIDENCE — observed-information numerical reference at frozen N300/J8/C4 centers; CI not certified"
def _matrix(outcome,item_names):
 try:
  name=outcome.model;fit=outcome.fit;model=fit.model
  if name not in("GRM","PCM","GPCM","NRM")or version("mirt")!="1.2.0":return None
  if(outcome.n_persons,outcome.n_items,outcome.n_categories)!=(300,8,4):return None
  if outcome.estimation!="ML"or dict(outcome.solver_settings)!=SETTINGS:return None
  if not fit.converged or model.n_factors!=1 or fit.se_method!="oakes":return None
  proof=json.loads(PROOF.read_text());ref=proof["models"][name]
  if not ref["passed"]or not all(ref["gates"].values())or proof["item_calibrations"]!=0 or proof["Monte_Carlo"]!=0:return None
  if ref["score_per_person"]>1e-5 or ref["standardized_covariance_max"]>1e-3:return None
  blocks=model.parameters;se=fit.standard_errors or {};labels=[];signs=[];errors=[]
  flipped=name=="NRM"and np.asarray(blocks["slopes"])[0,-1]<0
  for field,value in blocks.items():
   ar=np.asarray(value,float);ss=np.asarray(se.get(field,np.full(ar.shape,np.nan)),float)
   if not np.isfinite(ar).all()or ss.shape!=ar.shape:return None
   if field=="discrimination":
    if name=="PCM":
     if not np.all(ar==1):return None
     continue
    if np.any(ar<=.1+1e-4)or np.any(ar>=5-1e-4):return None
   if field in("steps","thresholds")and np.any(abs(ar)>=6-1e-4):return None
   if name=="NRM"and(field not in("slopes","intercepts")or np.max(abs(ar[:,0]))!=0):return None
   it=ar.reshape(len(item_names),-1);err=ss.reshape(it.shape)
   for j in range(len(item_names)):
    for k in range(1 if name=="NRM"else 0,it.shape[1]):
     labels.append(f"{field}[{item_names[j]},{k}]");errors.append(err[j,k])
     signs.append(-1. if flipped and field=="slopes"else 1.)
  value=fit.vcov()if callable(fit.vcov)else fit.vcov;C=np.asarray(value,float)
  if C.shape!=(len(labels),len(labels))or not np.isfinite(C).all():return None
  if not np.isfinite(errors).all()or np.any(np.asarray(errors)<=0):return None
  if not np.allclose(np.diag(C),np.asarray(errors)**2,rtol=1e-8,atol=1e-12):return None
  C=(C+C.T)/2;e=np.linalg.eigvalsh(C)
  if e[0]<=0 or e[-1]/e[0]>1e8:return None
  S=np.asarray(signs);return C*S[:,None]*S[None,:],labels
 except (AttributeError,KeyError,ValueError,TypeError,OSError,ImportError,np.linalg.LinAlgError):
  return None
def eligible(outcome,item_names):
 return _matrix(outcome,item_names)is not None
def covariance_table(outcome,item_names):
 result=_matrix(outcome,item_names)
 if result is None:return None
 C,labels=result
 table=pd.DataFrame(C,columns=labels);table.insert(0,"Parametre",labels)
 return table
