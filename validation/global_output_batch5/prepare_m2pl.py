"""One additional same-mechanism archived center. No calibration/scoring."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from mirt.results.fit_result import FitResult
from validation.global_output_batch5.joint_kernel import joint_function,hessian
OUT=Path(sys.argv[1]);d=OUT/"M2PL2D";d.mkdir(parents=True,exist_ok=True)
def save(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False))
archive=json.loads(Path("validation/mirt_cfa_phase1/EVIDENCE.json").read_text())
for name in("data.csv","settings.json","integration.csv","fit/raw_parameters.csv","fit/metadata.json","fixed_python/fit.json"):
 (d/Path(name).name).write_text(archive["files"]["2PL/"+name])
try:
 meta=json.loads((d/"metadata.json").read_text());assert meta["converged"]and meta["version"]=="1.48"
 payload=json.loads((d/"fit.json").read_text());values=pd.read_csv(d/"raw_parameters.csv");x=pd.read_csv(d/"data.csv");names=list(x)
 slopes=np.array([[values.loc[(values["item"]==name)&(values["name"]==field),"value"].iloc[0]for field in("a1","a2")]for name in names],float)
 intercepts=np.array([values.loc[(values["item"]==name)&(values["name"]=="d"),"value"].iloc[0]for name in names],float)
 pattern=np.asarray(json.loads((d/"settings.json").read_text())["pattern"],bool)
 assert np.all(slopes[~pattern]==0)and np.all(slopes[pattern]>.1001)and np.all(slopes[pattern]<4.9999)and np.max(abs(intercepts))<5.9999
 payload["parameters"]={"slopes":slopes.tolist(),"intercepts":intercepts.tolist()};payload["latent_covariance"]=meta["covariance"]
 save(d/"reference_center_fit.json",payload);model=FitResult.from_dict(payload).model
 rho=float(meta["covariance"][0][1]);v=np.r_[slopes[pattern],intercepts,rho];assert len(v)==31
 grid=pd.read_csv(d/"integration.csv");nodes=grid[["F1","F2"]].to_numpy();mass=grid.weight.to_numpy();data=x.to_numpy(int)
 fun=joint_function(model,data,nodes,mass,free_slopes=True);score=[]
 for step in(1e-5,5e-6):
  g=[]
  for i in range(len(v)):
   h=step*max(1,abs(v[i]));up=v.copy();lo=v.copy();up[i]+=h;lo[i]-=h;g.append((fun(up)-fun(lo))/(2*h*len(x)))
  score.append(max(abs(np.asarray(g))))
 identity=abs(fun(v)-meta["logLik"]);ready=max(score)<=1e-5 and identity<=1e-6
 rec=dict(preflight=bool(ready),score_per_person=max(score),likelihood_identity=identity,center=v.tolist(),original_converged=True,full_coordinates=31,latent_nuisance="rho12",new_calibrations=0)
 if ready:
  t=time.perf_counter();H1=hessian(fun,v,.01);H2=hessian(fun,v,.005);I=-(4*H2-H1)/3;C=np.linalg.inv(I);e=np.linalg.eigvalsh(C);assert e[0]>0 and e[-1]/e[0]<=1e8
  scale=np.sqrt(abs(np.diag(I)));stability=float(np.max(abs(H1-H2)/(scale[:,None]*scale[None,:])));assert stability<=.001
  model.set_parameters(slopes=slopes,intercepts=intercepts)
  rec.update(information=I.tolist(),covariance=C.tolist(),SE=np.sqrt(np.diag(C)).tolist(),condition=float(e[-1]/e[0]),information_stability=stability,seconds=time.perf_counter()-t,probability=np.asarray(model.probability(np.array([[-2.,-2.],[0.,0.],[2.,2.]]))).tolist())
 else:rec["decision"]="NEW CALIBRATION REQUIRED / SKIPPED: true archived fitted center is not stationary on matched full objective"
 save(d/"Python.json",rec)
except Exception as ex:save(d/"Python.json",dict(preflight=False,error=type(ex).__name__+": "+str(ex),new_calibrations=0))
