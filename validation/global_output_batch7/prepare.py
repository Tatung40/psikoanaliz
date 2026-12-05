"""Restore independently fitted Phase2 coefficients, never recalibrate."""
import json,sys,time,traceback
from pathlib import Path
import numpy as np,pandas as pd
from mirt.results.fit_result import FitResult
from validation.global_output_batch7.joint_kernel import specification,apply_parameters,joint_function,hessian
d=Path(sys.argv[1]);name=sys.argv[2];d.mkdir(parents=True,exist_ok=True)
def save(f,x):(d/f).write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
try:
 archive=json.loads(Path("validation/mirt_cfa_phase2/EVIDENCE.json").read_text())["files"]
 for src in("data.csv","settings.json","integration.csv","fit/raw_parameters.csv","fit/metadata.json","Python/fit.json"):(d/Path(src).name).write_text(archive[name+"/"+src])
 cfg=json.loads((d/"settings.json").read_text());meta=json.loads((d/"metadata.json").read_text());values=pd.read_csv(d/"raw_parameters.csv");x=pd.read_csv(d/"data.csv");p=np.asarray(cfg["pattern"],bool);J=len(x.columns);C=cfg["n_categories"];binary=name in("Rasch","2PL")
 assert meta["version"]=="1.48"and meta["converged"]and meta["constraints_valid"]and meta["logPrior"]==0 and cfg["q"]==3
 assert x.shape==(350,15)and p.shape==(15,3)and np.all(p.sum(1)==1)and np.array_equal(p,np.repeat(np.eye(3,dtype=bool),5,axis=0))
 assert all(set(x[c])==set(range(C))for c in x)and not x.isna().any().any()
 def val(item,key):return float(values.loc[(values.item==item)&(values.name==key),"value"].iloc[0])
 a=np.array([[val(item,"a"+str(q+1))for q in range(3)]for item in x]);assert np.all(a[~p]==0)
 if name in("Rasch","PCM"):assert np.array_equal(a,p.astype(float))
 else:assert np.all((a[p]>.1001)&(a[p]<4.9999))
 if binary:
  ds=np.array([val(item,"d")for item in x]);params=dict(slopes=a.tolist(),intercepts=ds.tolist());masks=dict(slopes=np.zeros_like(p)if name=="Rasch"else p,intercepts=np.ones(J,bool));assert np.max(abs(ds))<5.9999
 else:
  ds=np.array([[val(item,"d"+str(k))for k in range(1,C)]for item in x]);b=-ds/a.sum(1)[:,None]if name=="GRM"else -np.diff(np.column_stack((np.zeros(J),ds)),axis=1)/a.sum(1)[:,None];assert np.max(abs(b))<5.9999
  if name=="GRM":assert np.all(np.diff(b,axis=1)>1e-6)
  field="thresholds"if name=="GRM"else"steps";params=dict(discrimination=a.tolist(),**{field:b.tolist()});masks=dict(discrimination=np.zeros_like(p)if name=="PCM"else p,**{field:np.ones(b.shape,bool)})
 # Check every original R free mask, including fixed asymptotes/structural zeros.
 for item in x:
  expected={("d"if binary else"d"+str(k))for k in([0]if binary else range(1,C))}
  if name not in("Rasch","PCM"):expected.add("a"+str(np.flatnonzero(p[list(x).index(item)])[0]+1))
  assert set(values.loc[(values.item==item)&values.est,"name"])==expected
 S=np.asarray(meta["covariance"]);assert np.array_equal(np.diag(S),np.ones(3))and np.linalg.eigvalsh(S)[0]>0
 L=np.linalg.cholesky(S);L=L/np.diag(L)[:,None];etas=L[[1,2,2],[0,0,1]]
 assert np.max(abs(etas-values.loc[values.item=="GROUP","value"].to_numpy()))<=1e-12
 payload=json.loads((d/"fit.json").read_text());payload.update(parameters=params,latent_covariance=S.tolist(),latent_mean=[0.]*3,log_likelihood=meta["logLik"],converged=True,n_parameters=meta["parameter_count"])
 payload["model"]["free_parameter_masks"]={k:v.tolist()for k,v in masks.items()};save("reference_center_fit.json",payload)
 model=FitResult.from_dict(payload).model;blocks,_=specification(name,model,p);v=np.r_[blocks.ravel(),S[[0,0,1],[1,2,2]]]
 assert int(values.est.sum())==len(v)==meta["parameter_count"]
 grid=pd.read_csv(d/"integration.csv");nodes=grid[["F1","F2","F3"]].to_numpy();weights=grid.weight.to_numpy()
 fun=joint_function(model,name,x.to_numpy(int),p,nodes,weights,v)
 identity=abs(fun(v)-meta["logLik"]);acceleration=[]
 for sign in(-1.,1.):
  u=v+sign*1e-4*np.linspace(-1,1,len(v));acceleration.append(abs(fun(u)-fun.direct(u)))
 for pair in((0,5*blocks.shape[1]),(0,len(v)-3),(len(v)-3,len(v)-2)):
  for sign in(-1.,1.):
   u=v.copy();u[list(pair)]+=sign*1e-4;acceleration.append(abs(fun(u)-fun.direct(u)))
 assert max(acceleration)<=1e-8
 scores=[]
 for step in(1e-5,5e-6):
  g=[]
  for i in range(len(v)):
   h=step*max(1,abs(v[i]));u=v.copy();l=v.copy();u[i]+=h;l[i]-=h;g.append((fun(u)-fun(l))/(2*h*len(x)))
  scores.append(max(abs(np.asarray(g))))
 rec=dict(preflight=bool(max(scores)<=1e-5 and identity<=1e-6),center=v.tolist(),full_coordinates=len(v),free_parameter_masks={k:a.tolist()for k,a in masks.items()},score_per_person=max(scores),likelihood_identity=identity,acceleration_identity=max(acceleration),full_probability_identity=fun.pure_error,probability=fun.diagonal_probability.tolist(),original_converged=True,new_item_calibrations=0,Monte_Carlo=0)
 save("Python_preflight.json",rec)
 if rec["preflight"]:
  started=time.perf_counter();H1=hessian(fun,v,.01);H2=hessian(fun,v,.005);I=-(4*H2-H1)/3;cov=np.linalg.inv(I);ev=np.linalg.eigvalsh(cov);scale=np.sqrt(abs(np.diag(I)));stability=float(np.max(abs(H1-H2)/(scale[:,None]*scale[None,:])))
  rec.update(information=I.tolist(),covariance=cov.tolist(),condition=float(ev[-1]/ev[0])if ev[0]>0 else None,information_stability=stability,seconds=time.perf_counter()-started)
  rec["preflight"]=bool(ev[0]>0 and ev[-1]/ev[0]<=1e8 and stability<=.001)
  if rec["preflight"]:rec["SE"]=np.sqrt(np.diag(cov)).tolist()
 save("Python.json",rec)
except Exception as e:
 (d/"Python_error.txt").write_text(traceback.format_exc());rec=locals().get("rec",{});rec.update(preflight=False,error=type(e).__name__+": "+str(e),new_item_calibrations=0,Monte_Carlo=0);save("Python.json",rec)
