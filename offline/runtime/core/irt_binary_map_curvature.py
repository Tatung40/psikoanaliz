"""Numerical MAP posterior curvature; not sampling SE, credible interval or CI.

Independent references cover three archived stationary centers only. Same-profile
runtime availability is LIMITED evidence. Existing native covariance is read,
never recomputed or substituted; full joint/tied covariance must be admissible.
"""
import hashlib,json
from pathlib import Path
from importlib.metadata import version
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
PROOF=ROOT/"validation/global_output_batch4/EVIDENCE.json"
RECOVERY_PROOF=ROOT/"validation/global_output_batch5/EVIDENCE.json"
SETTINGS=dict(max_iter=1000,tol=1e-8,n_quadpts=61)
NOTE="Posterior eğrilik SS; frekansçı örnekleme SH veya güven aralığı değildir."
def cache_fingerprint():
 return tuple(hashlib.sha256(p.read_bytes()).hexdigest()if p.is_file()else"MISSING"for p in(Path(__file__),PROOF,RECOVERY_PROOF))
def curvature_table(outcome,item_names):
 reason="Bu MAP profilinde madde belirsizliği doğrulanmadı; güven aralıkları gösterilmez."
 try:
  from mirt.models.dichotomous import OneParameterLogistic
  fit=outcome.fit;model=fit.model;names=list(map(str,item_names));k=len(names)
  fixed=outcome.model=="1PL"and isinstance(model,OneParameterLogistic);common=outcome.model=="1PL"and not fixed
  case="1PL_fixed"if fixed else"1PL_common"if common else"2PL"
  if outcome.model not in("1PL","2PL")or outcome.estimation!="MAP"or version("mirt")!="1.2.0":return None,reason
  if outcome.solver_settings!=SETTINGS or model.n_factors!=1 or not fit.converged or fit.se_method!="oakes":return None,reason
  if(outcome.n_persons,outcome.n_items)!=((1200,10)if case=="2PL"else(1000,10))or k!=10:return None,reason
  for field,expected in(("latent_mean",[0.]),("latent_covariance",[[1.]])):
   value=getattr(fit,field,None)
   if value is not None and not np.array_equal(np.asarray(value,float),expected):return None,reason
  proof=json.loads((PROOF if fixed else RECOVERY_PROOF).read_text())
  ref=proof["models"][case]if fixed else proof["binary"][case]
  if not fixed and not proof["prior"]["passed"]:return None,reason
  if not ref["passed"]or not all(ref["gates"].values())or proof["new_item_calibrations"]!=0 or proof["Monte_Carlo"]!=0:return None,reason
  C=np.asarray(fit.vcov()if callable(fit.vcov)else fit.vcov,float)
  labels=list(fit.vcov_labels()if callable(fit.vcov_labels)else fit.vcov_labels);coef=fit.coef();library_names=list(map(str,coef.index))
  if len(library_names)!=k or C.shape!=(len(labels),len(labels))or not np.isfinite(C).all():return None,reason
  rows=[];kinds=[]
  for label in labels:
   field,_,item=label.partition("[");item=item.rstrip("]")
   if field not in("discrimination","difficulty")or item not in library_names:return None,reason
   i=library_names.index(item);value=float(coef.iloc[i][field]);low,high=(.1,5.)if field=="discrimination"else(-6.,6.)
   if not np.isfinite(value)or value<=low+1e-4 or value>=high-1e-4:return None,reason
   rows.append(dict(Madde=names[i],Parametre="a"if field=="discrimination"else"b",Kestirim=value));kinds.append(field)
  if fixed and kinds!=["difficulty"]*k:return None,reason
  if not fixed and(kinds.count("discrimination")!=k or kinds.count("difficulty")!=k):return None,reason
  keep=np.arange(len(C))
  if common:
   ix=np.array([i for i,f in enumerate(kinds)if f=="discrimination"])
   if not np.allclose(coef.discrimination,coef.discrimination.iloc[0],atol=1e-12,rtol=0):return None,reason
   if not all(np.allclose(C[i],C[ix[0]],rtol=0,atol=1e-12)for i in ix):return None,reason
   keep=np.array([i for i in keep if i not in set(ix[1:])])
  B=C[np.ix_(keep,keep)];ev=np.linalg.eigvalsh((B+B.T)/2)
  if ev[0]<=0 or ev[-1]/ev[0]>1e8:return None,reason
  for row,sd in zip(rows,np.sqrt(np.diag(C)),strict=True):
   if not np.isfinite(sd)or sd<=0:return None,reason
   row["Posterior eğrilik SS"]=float(sd);row["Belirsizlik türü"]=NOTE
  return pd.DataFrame(rows),NOTE
 except(AttributeError,KeyError,ValueError,TypeError,OSError,ImportError,np.linalg.LinAlgError):
  return None,reason
