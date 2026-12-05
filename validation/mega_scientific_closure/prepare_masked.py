"""Restore the already independently calibrated partial M2PL fit; no calibration."""
import io,json,traceback
from pathlib import Path
import numpy as np,pandas as pd
from validation.mirt_missing.probe import engine_for
from validation.mega_scientific_closure.joint_kernel import joint_function,hessian
d=Path("validation-output/mega/B/2PL");d.mkdir(parents=True,exist_ok=True)
def save(f,x):(d/f).write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
try:
 e=json.loads(Path("validation/mirt_missing/EVIDENCE.json").read_text())["files"]
 for src,dest in(("data.csv","data.csv"),("integration.csv","integration.csv"),("settings.json","settings.json"),("fit/raw_parameters.csv","raw_parameters.csv"),("fit/metadata.json","metadata.json")):(d/dest).write_text(e["M2PL_MCAR/"+src])
 cfg=json.loads((d/"settings.json").read_text());cfg["n_categories"]=2;save("settings.json",cfg);meta=json.loads((d/"metadata.json").read_text());sv=pd.read_csv(d/"raw_parameters.csv");x=pd.read_csv(d/"data.csv");mask=x.isna().to_numpy();p=np.asarray(cfg["pattern"],bool);J,Q=p.shape
 assert meta["converged"]and meta["constraints_valid"]and meta["logPrior"]==0 and mask.any()and not mask.all(0).any()
 assert all(set(x[c].dropna())=={0,1}for c in x)
 a=np.array([[float(sv.loc[(sv.item==item)&(sv.name=="a"+str(q+1)),"value"].iloc[0])for q in range(Q)]for item in x]);b=np.array([float(sv.loc[(sv.item==item)&(sv.name=="d"),"value"].iloc[0])for item in x]);S=np.asarray(meta["covariance"])
 model=engine_for("2PL",p);model.set_parameters(slopes=a,intercepts=b);v=np.r_[np.array([[a[j,p[j]][0],b[j]]for j in range(J)]).ravel(),S[0,1]]
 grid=pd.read_csv(d/"integration.csv");nodes=grid[["F1","F2"]].to_numpy();w=grid.weight.to_numpy();coded=x.fillna(-1).to_numpy(int);fun=joint_function(model,"2PL",coded,p,nodes,w,v)
 identity=abs(fun(v)-meta["logLik"]);scores=[]
 for step in(1e-5,5e-6):
  g=[]
  for i in range(len(v)):
   h=step*max(1,abs(v[i]));u=v.copy();l=v.copy();u[i]+=h;l[i]-=h;g.append((fun(u)-fun(l))/(2*h*len(x)))
  scores.append(max(abs(np.asarray(g))))
 gaps=[]
 for sign in(-1.,1.):
  u=v+sign*1e-4*np.linspace(-1,1,len(v));gaps.append(abs(fun(u)-fun.direct(u)))
 rec=dict(preflight=max(scores)<=1e-5 and identity<=1e-6,center=v.tolist(),score_per_person=max(scores),likelihood_identity=identity,full_probability_identity=fun.pure_error,acceleration_identity=max(gaps),probability=fun.diagonal_probability.tolist(),full_coordinates=len(v),mask=mask.astype(int).tolist(),observed_cells=int((~mask).sum()),missing_cells=int(mask.sum()),archived_independent_calibration="validation/mirt_missing/EVIDENCE.json M2PL_MCAR",new_item_calibrations=0,Monte_Carlo=0)
 if rec["preflight"]:
  H1=hessian(fun,v,.01);H2=hessian(fun,v,.005);I=-(4*H2-H1)/3;cov=np.linalg.inv(I);ev=np.linalg.eigvalsh(cov);sc=np.sqrt(abs(np.diag(I)));stability=float(np.max(abs(H1-H2)/(sc[:,None]*sc[None,:])))
  rec.update(covariance=cov.tolist(),SE=np.sqrt(np.diag(cov)).tolist(),condition=float(ev[-1]/ev[0]),information_stability=stability);rec["preflight"]=bool(ev[0]>0 and ev[-1]/ev[0]<=1e8 and stability<=.001)
 save("Python.json",rec)
except Exception:
 (d/"Python_error.txt").write_text(traceback.format_exc());save("Python.json",dict(preflight=False,error=traceback.format_exc()))
