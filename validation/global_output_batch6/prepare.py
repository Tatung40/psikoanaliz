"""Restore actual archived R coefficients. No fitting/scoring/optimization."""
import json,sys,time,hashlib,traceback
from pathlib import Path
import numpy as np,pandas as pd
from mirt.results.fit_result import FitResult
from validation.global_output_batch6.joint_kernel import specification,apply_parameters,joint_function,hessian
root=Path(sys.argv[1]);name=sys.argv[2];d=root/name;d.mkdir(parents=True,exist_ok=True)
def save(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False))
archive=json.loads(Path("validation/mirt_cfa_phase1/EVIDENCE.json").read_text())
for path in("data.csv","settings.json","integration.csv","fit/raw_parameters.csv","fit/metadata.json","Python/fit.json"):
 (d/Path(path).name).write_text(archive["files"][name+"/"+path])
try:
 cfg=json.loads((d/"settings.json").read_text());meta=json.loads((d/"metadata.json").read_text());values=pd.read_csv(d/"raw_parameters.csv")
 assert meta["version"]=="1.48"and meta["converged"]and meta["constraints_valid"]and meta["logPrior"]==0
 x=pd.read_csv(d/"data.csv");pattern=np.asarray(cfg["pattern"],bool);J=x.shape[1];C=cfg["n_categories"]
 assert x.shape==(500,cfg["k"])and pattern.shape==(J,2)and np.all(pattern.sum(1)==1)
 assert all(set(x[c])==set(range(C))for c in x)and not x.isna().any().any()
 def val(item,field):return float(values.loc[(values.item==item)&(values.name==field),"value"].iloc[0])
 if name=="NRM":
  slopes=np.array([[[val(item,"ak"+str(c)+"_"+str(q+1))for q in range(2)]for c in range(C)]for item in x])
  intercepts=np.array([[val(item,"d"+str(c))for c in range(C)]for item in x])
  assert np.all(slopes[:,0]==0)and np.all(intercepts[:,0]==0)and np.all(slopes[~np.broadcast_to(pattern[:,None,:],slopes.shape)]==0)
  assert np.max(abs(slopes))<4.9999 and np.max(abs(intercepts))<5.9999
  params=dict(slopes=slopes.tolist(),intercepts=intercepts.tolist())
  masks=dict(slopes=np.broadcast_to(pattern[:,None,:],slopes.shape).copy(),intercepts=np.ones(intercepts.shape,bool));masks["slopes"][:,0]=False;masks["intercepts"][:,0]=False
 else:
  slopes=np.array([[val(item,"a"+str(q+1))for q in range(2)]for item in x])
  ds=np.array([[val(item,"d"+str(c))for c in range(1,C)]for item in x])
  b=-ds/slopes.sum(1)[:,None]if name=="GRM"else -np.diff(np.column_stack((np.zeros(J),ds)),axis=1)/slopes.sum(1)[:,None]
  assert np.all(slopes[~pattern]==0)and np.max(abs(b))<5.9999
  if name=="PCM":assert np.array_equal(slopes,pattern.astype(float))
  else:assert np.all((slopes[pattern]>.1001)&(slopes[pattern]<4.9999))
  if name=="GRM":assert np.all(np.diff(b,axis=1)>1e-6)
  field="thresholds"if name=="GRM"else"steps";params=dict(discrimination=slopes.tolist(),**{field:b.tolist()})
  masks=dict(discrimination=np.zeros_like(pattern)if name=="PCM"else pattern,**{field:np.ones(b.shape,bool)})
 payload=json.loads((d/"fit.json").read_text());payload["parameters"]=params;payload["latent_covariance"]=meta["covariance"];payload["latent_mean"]=[0.,0.];payload["log_likelihood"]=meta["logLik"];payload["converged"]=True
 payload["model"]["free_parameter_masks"]={k:a.tolist()for k,a in masks.items()};save(d/"reference_center_fit.json",payload)
 fit=FitResult.from_dict(payload);model=fit.model;blocks,_=specification(name,model,pattern);rho=meta["covariance"][0][1];v=np.r_[blocks.ravel(),rho]
 assert abs(np.tanh(values.loc[values.name=="eta12","value"].iloc[0])-rho)<=1e-12
 assert int(values.est.sum())==len(v)==meta["parameter_count"]
 grid=pd.read_csv(d/"integration.csv");nodes=grid[["F1","F2"]].to_numpy();weights=grid.weight.to_numpy()
 fun=joint_function(model,name,x.to_numpy(int),pattern,nodes,weights);score=[]
 for step in(1e-5,5e-6):
  grad=[]
  for i in range(len(v)):
   h=step*max(1,abs(v[i]));u=v.copy();l=v.copy();u[i]+=h;l[i]-=h;grad.append((fun(u)-fun(l))/(2*h*len(x)))
  score.append(max(abs(np.asarray(grad))))
 identity=abs(fun(v)-meta["logLik"]);ready=max(score)<=1e-5 and identity<=1e-6
 rec=dict(preflight=bool(ready),center=v.tolist(),full_coordinates=len(v),free_parameter_masks={k:a.tolist()for k,a in masks.items()},score_per_person=max(score),likelihood_identity=identity,new_item_calibrations=0,Monte_Carlo=0,original_converged=True)
 if ready:
  started=time.perf_counter();H1=hessian(fun,v,.01);H2=hessian(fun,v,.005);I=-(4*H2-H1)/3;cov=np.linalg.inv(I);ev=np.linalg.eigvalsh(cov)
  scale=np.sqrt(abs(np.diag(I)));stability=float(np.max(abs(H1-H2)/(scale[:,None]*scale[None,:])))
  rec.update(information=I.tolist(),covariance=cov.tolist(),eigenvalues=ev.tolist(),condition=float(ev[-1]/ev[0]),information_stability=stability,seconds=time.perf_counter()-started)
  if not(ev[0]>0 and ev[-1]/ev[0]<=1e8 and stability<=.001):
   rec.update(preflight=False,error="PD/condition/Richardson stability gate failed")
   save(d/"Python.json",rec);sys.exit(0)
  apply_parameters(model,name,pattern,v);prob=np.asarray(model.probability(nodes),float)
  rec.update(information=I.tolist(),covariance=cov.tolist(),SE=np.sqrt(np.diag(cov)).tolist(),condition=float(ev[-1]/ev[0]),information_stability=stability,seconds=time.perf_counter()-started,probability=prob.tolist())
 save(d/"Python.json",rec)
except Exception as e:
 (d/"Python_error.txt").write_text(traceback.format_exc());rec=locals().get("rec",{});rec.update(preflight=False,error=type(e).__name__+": "+str(e),new_item_calibrations=0,Monte_Carlo=0);save(d/"Python.json",rec)
