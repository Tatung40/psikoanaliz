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
