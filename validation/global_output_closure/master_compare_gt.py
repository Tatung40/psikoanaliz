import json,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import cho_factor,cho_solve
root=Path("validation-output/master/gt");raw=json.loads((root/"R_RAW.json").read_text());rep={};start=time.process_time()
for case in ("4","9"):
 d=pd.read_csv(root/case/"data.csv");v=pd.read_csv(root/case/"variance.csv").set_index("source").Variance;n=len(d);y=d.score.to_numpy();one=np.ones(n);sources=["p","r","r:i","p:r","p:i:r"];lam=v.loc[sources].to_numpy()
 K=[]
 for term in sources:
  if term=="p:i:r":K.append(np.eye(n));continue
  key=d[term.split(":")].astype(str).agg(":".join,axis=1).to_numpy();K.append((key[:,None]==key[None,:]).astype(float))
 V=sum(a*b for a,b in zip(lam,K));cf=cho_factor(V,lower=True);iv=cho_solve(cf,np.eye(n));iv1=iv@one;P=iv-np.outer(iv1,iv1)/(one@iv1);py=P@y
 ll=-.5*((n-1)*np.log(2*np.pi)+2*np.log(np.diag(cf[0])).sum()+np.log(one@iv1)+y@py)
 g=np.array([.5*(np.trace(P@k)-py@k@py)for k in K])
 H=np.array([[.5*(-np.trace(P@a@P@b)+py@(a@P@b+b@P@a)@py)for b in K]for a in K])
 # Identification after removal of fixed intercept, independent of fitted variance boundary.
 Q=np.eye(n)-np.ones((n,n))/n;projected=[Q@k@Q for k in K];gram=np.array([[np.sum(a*b)for b in projected]for a in projected]);cor=gram/np.sqrt(np.outer(np.diag(gram),np.diag(gram)));eig=np.linalg.eigvalsh(cor)
 active=lam<=np.finfo(float).eps;res=np.where(active,np.minimum(g,0),g);free=np.flatnonzero(~active);he=np.linalg.eigvalsh(H[np.ix_(free,free)])
 oldll=float(pd.read_csv(root/case/"fit.csv").logLik.iloc[0])
 gates=dict(R_likelihood=abs(ll-raw[case]["logLik"])<=1e-8,archived_lme4_likelihood=abs(ll-oldll)<=1e-8,R_gradient=np.max(abs(g-raw[case]["gradient"]))<=1e-8,R_Hessian=np.max(abs(H-np.asarray(raw[case]["Hessian"])))<=1e-8,identified=eig[0]>1e-10,KKT=np.max(abs(res))/n<=1e-5,free_Hessian=he[0]>0 and he[-1]/he[0]<=1e8)
 rep[case]=dict(passed=bool(all(gates.values())),gates={k:bool(v)for k,v in gates.items()},variance=lam.tolist(),kernel_min=float(eig[0]),KKT_per_observation=float(np.max(abs(res))/n),boundary_gradient=g[active].tolist(),free_Hessian_min=float(he[0]),free_Hessian_condition=float(he[-1]/he[0])if he[0]>0 else None,logLik=ll)
summary=dict(cases=rep,calibrations=0,Monte_Carlo=0,Python_CPU=time.process_time()-start,R_CPU=max(v["CPU_seconds"]for v in raw.values()),no_MoM_substitution=True)
(root/"COMPARISON.json").write_text(json.dumps(summary,indent=2));print("MASTER_GT_BOUNDARY="+json.dumps(summary))
