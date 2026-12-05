"""One archived fitted center, zero calibration. New joint-information experiment only."""
import json,hashlib,time,traceback,sys
from pathlib import Path
import numpy as np,pandas as pd
from mirt.results.fit_result import FitResult
from validation.mega_scientific_closure_ii.joint_kernel import specification,joint_function,hessian
d=Path(sys.argv[1]);d.mkdir(parents=True,exist_ok=True)
def save(name,obj):(d/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
try:
 archive=json.loads(Path("validation/mirt_cfa_phase2/EVIDENCE.json").read_text())["files"]
 for src,dst in (("data.csv","data.csv"),("settings.json","settings.json"),("integration.csv","integration.csv"),("Python/metadata.json","metadata.json"),("Python/fit.json","fitted_native.json"),("Python/raw_fit.json","original_raw_fit.json"),("Python/boundaries.csv","boundaries.csv")):
  (d/dst).write_text(archive["NRM/"+src])
 save("SOURCE_HASHES.json",{src:hashlib.sha256(archive["NRM/"+src].encode()).hexdigest()for src in("Python/fit.json","Python/raw_fit.json","data.csv","settings.json","integration.csv")})
 cfg=json.loads((d/"settings.json").read_text());meta=json.loads((d/"metadata.json").read_text());payload=json.loads((d/"fitted_native.json").read_text());fit=FitResult.from_dict(payload);m=fit.model
 x=pd.read_csv(d/"data.csv");p=np.asarray(cfg["pattern"],bool);a=np.asarray(m.parameters["slopes"]);b=np.asarray(m.parameters["intercepts"])
 assert fit.converged and meta["converged"] and fit.n_parameters==75 and payload["n_observations"]==350
 assert x.shape==(350,12)and p.shape==(12,3)and np.array_equal(p,np.repeat(np.eye(3,dtype=bool),4,axis=0))
 assert not x.isna().any().any()and all(set(x[c])==set(range(4))for c in x)
 assert a.shape==(12,4,3)and b.shape==(12,4)and np.all(a[:,0]==0)and np.all(b[:,0]==0)
 assert np.all(a[~np.broadcast_to(p[:,None,:],a.shape)]==0)and np.max(abs(a))<4.9999 and np.max(abs(b))<5.9999
 masks=dict(slopes=np.broadcast_to(p[:,None,:],a.shape).copy(),intercepts=np.ones(b.shape,bool));masks["slopes"][:,0]=False;masks["intercepts"][:,0]=False
 given=payload["model"].get("free_parameter_masks")
 if given:
  for key,value in masks.items():assert np.array_equal(value,given[key])
 S=np.asarray(payload["latent_covariance"]);assert np.array_equal(np.diag(S),np.ones(3))and np.linalg.eigvalsh(S)[0]>0
 blocks,C=specification("NRM",m,p);v=np.r_[blocks.ravel(),S[[0,0,1],[1,2,2]]];assert len(v)==75
 grid=pd.read_csv(d/"integration.csv");nodes=grid.iloc[:,:3].to_numpy();w=grid.weight.to_numpy()
 fun=joint_function(m,"NRM",x.to_numpy(int),p,nodes,w,v);identity=abs(fun(v)-meta["common_logLik"]);acc=[]
 for sign in(-1.,1.):
  u=v+sign*1e-4*np.linspace(-1,1,len(v));acc.append(abs(fun(u)-fun.direct(u)))
 for pair in((0,24),(0,72),(72,73)):
  for sign in(-1.,1.):
   u=v.copy();u[list(pair)]+=sign*1e-4;acc.append(abs(fun(u)-fun.direct(u)))
 scores=[]
 for step in(1e-5,5e-6):
  g=[]
  for i in range(len(v)):
   h=step*max(1,abs(v[i]));u=v.copy();l=v.copy();u[i]+=h;l[i]-=h;g.append((fun(u)-fun(l))/(2*h*len(x)))
  scores.append(max(abs(np.asarray(g))))
 rec=dict(preflight=bool(max(scores)<=1e-5 and identity<=1e-6 and max(acc)<=1e-8),center=v.tolist(),full_coordinates=75,score_per_person=float(max(scores)),likelihood_identity=float(identity),acceleration_identity=float(max(acc)),full_probability_identity=fun.pure_error,probability=fun.diagonal_probability.tolist(),original_converged=True,new_item_calibrations=0,Monte_Carlo=0,free_parameter_masks={k:z.tolist()for k,z in masks.items()})
 save("Python_preflight.json",rec)
 if rec["preflight"]:
  start=time.perf_counter();H1=hessian(fun,v,.01);H2=hessian(fun,v,.005);I=-(4*H2-H1)/3;ev=np.linalg.eigvalsh(I);sc=np.sqrt(abs(np.diag(I)));stable=float(np.max(abs(H1-H2)/(sc[:,None]*sc[None,:])))
  rec.update(information=I.tolist(),condition=float(ev[-1]/ev[0])if ev[0]>0 else None,information_stability=stable,seconds=time.perf_counter()-start)
  rec["preflight"]=bool(ev[0]>0 and ev[-1]/ev[0]<=1e8 and stable<=.001)
  if rec["preflight"]:
   V=np.linalg.inv(I);rec.update(covariance=V.tolist(),SE=np.sqrt(np.diag(V)).tolist())
 save("Python.json",rec)
except Exception:
 save("Python.json",dict(preflight=False,error=traceback.format_exc(),new_item_calibrations=0,Monte_Carlo=0))
