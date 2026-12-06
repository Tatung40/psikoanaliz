"""Identified boundary-zero REML point audit; no fitting, regularization or inference."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
ROOT=Path(__file__).resolve().parents[1]
def audit(df,variance,design):
 if design!="p x (i:r)"or len(df)not in(93,96)or df.p.nunique()!=8 or df.r.nunique()!=3 or df.i.nunique()!=12:return dict(passed=False,reason="Outside independently checked boundary profile")
 if df.duplicated(["p","r","i"]).any():return dict(passed=False,reason="Repeated cells outside registered no-replication profile")
 if df.groupby("i").r.nunique().max()!=1 or not df.groupby("r").i.nunique().eq(4).all():return dict(passed=False,reason="Different nesting")
 try:
  proof=json.loads((ROOT/"validation/global_output_closure/MASTER_GT_BOUNDARY_EVIDENCE.json").read_text())
  if not all(v["passed"]for v in proof["report"]["cases"].values()):return dict(passed=False,reason="Independent R boundary gates absent")
  sources=["p","r","r:i","p:r","p:r:i"];scale=float(df.score.std(ddof=0));y=(df.score.to_numpy()-df.score.mean())/scale
  lam=variance.loc[sources,"Variance"].to_numpy(float)/scale**2;n=len(y)
  if not np.isfinite(lam).all()or np.any(lam<0)or lam[0]<=0 or lam[-1]<=0 or lam[3]!=0 or np.count_nonzero(lam==0)!=1:return dict(passed=False,reason="Unsupported variance boundary")
  K=[]
  for term in sources:
   if term=="p:r:i":K.append(np.eye(n));continue
   codes=df[term.split(":")].astype(str).agg(":".join,axis=1).to_numpy();K.append((codes[:,None]==codes[None,:]).astype(float))
  Q=np.eye(n)-np.ones((n,n))/n;pk=[Q@k@Q for k in K];G=np.array([[np.sum(a*b)for b in pk]for a in pk]);diag=np.diag(G)
  if np.any(diag<=0):return dict(passed=False,reason="Covariance component confounded with fixed intercept")
  ev=np.linalg.eigvalsh(G/np.sqrt(np.outer(diag,diag)))
  if ev[0]<=1e-10:return dict(passed=False,reason="Projected covariance components are not identifiable")
  V=sum(a*b for a,b in zip(lam,K));cf=cho_factor(V,lower=True);iv=cho_solve(cf,np.eye(n));one=np.ones(n);iv1=iv@one
  P=iv-np.outer(iv1,iv1)/(one@iv1);py=P@y
  g=np.array([.5*(np.trace(P@k)-py@k@py)for k in K]);H=np.array([[.5*(-np.trace(P@a@P@b)+py@(a@P@b+b@P@a)@py)for b in K]for a in K])
  active=lam<=np.finfo(float).eps;projected=np.where(active,np.minimum(g,0),g);free=np.flatnonzero(~active);he=np.linalg.eigvalsh(H[np.ix_(free,free)])
  kkt=float(np.max(abs(projected))/n);condition=float(he[-1]/he[0])if he[0]>0 else float("inf")
  passed=bool(kkt<=1e-5 and he[0]>0 and condition<=1e8)
  return dict(passed=passed,KKT_per_observation=kkt,projected_kernel_min=float(ev[0]),free_Hessian_min=float(he[0]),free_Hessian_condition=condition,boundary_components=[sources[i]for i in np.flatnonzero(active)],scope="Identified constrained REML boundary point / LIMITED numerical evidence; no SE or interval certificate",new_fits=0)
 except (OSError,ValueError,KeyError,np.linalg.LinAlgError)as exc:return dict(passed=False,reason=str(exc))


def fingerprint():
 import hashlib
 return tuple(hashlib.sha256(p.read_bytes()).hexdigest()for p in(Path(__file__),ROOT/"core/generalizability_advanced.py",ROOT/"validation/global_output_closure/MASTER_GT_BOUNDARY_EVIDENCE.json"))
def retained_point(data, variance, settings, scenarios=None):
 """Recheck an existing constrained REML point; never calibrates or fabricates convergence."""
 import pandas as pd
 from core import generalizability_advanced as ga
 design=settings.get("design")
 if design!="p x (i:r)":raise ValueError("Outside independently checked boundary profile")
 columns=settings.get("columns",{f:f for f in ("p","r","i")});score=settings.get("score","score")
 df,counts,validation=ga.structure(data,design,columns,score)
 variance=variance.copy()
 if not np.array_equal(variance["Variance"],variance["coefficient_variance"]):raise ValueError("Boundary point cannot clip or replace variance components")
 check=audit(df,variance,design)
 if not check["passed"]:raise ValueError("Retained boundary point refused: "+check.get("reason","KKT/information gate"))
 diagnostics=dict(settings.get("convergence",{}))
 if not diagnostics.get("singular")or diagnostics.get("converged",True):raise ValueError("Original singular/convergence flags required")
 kept={**settings,"boundary_variance_audit":check,"retained_point_postprocess":True}
 result=dict(status="BOUNDARY POINT / LIMITED NUMERICAL",variance=variance,counts=counts,settings=kept,
  method=ga.METHOD+" Tanımlı sıfır-sınır varyansında yalnız nokta G/Phi/SEM/D; SH/GA kapalıdır.",
  log="Existing constrained REML point reused; no R or new fit.",
  diagnostics=pd.DataFrame([{k:json.dumps(v)if isinstance(v,(dict,list))else v for k,v in diagnostics.items()}]),
  random_effects=pd.DataFrame(),profile_ci=pd.DataFrame(columns=["source","lower","upper"]),
  anova=pd.DataFrame(columns=["SS","df","MS"]),henderson=pd.DataFrame())
 targets=scenarios or {f:[n]for f,n in counts.items()};kept["scenarios"]=targets
 result["d"]=ga.d_study(result,targets);row=ga._coefficient_row(variance,design,counts)
 result["g"]=pd.DataFrame([{k:row[k]for k in ("rho^2","phi^2")}],index=["p"])
 result["errors"]=pd.DataFrame([{k:v for k,v in row.items()if k not in ("rho^2","phi^2")}],index=["p"])
 return result
