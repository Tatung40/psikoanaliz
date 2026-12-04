"""Archived inputs only. No fitting, R, scoring or optimization."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logsumexp
from mirt.results.fit_result import FitResult
ROOT=Path(__file__).resolve().parents[2];OUT=Path(sys.argv[1]);OUT.mkdir(parents=True,exist_ok=True)
def save(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False))
old=json.loads((ROOT/"validation/binary_methods/EVIDENCE.json").read_text())
for case in("1PL_common","2PL"):
 d=OUT/case;d.mkdir(exist_ok=True)
 for n in("integration.csv",case+"/R_items.csv",case+"/R_values.csv",case+"/R_report.json"):
  (OUT/n).write_text(old["item_map_files"][n])
 source=ROOT/"tests/fixtures/irt_b10"/("data_irt2pl_ok.csv"if case=="2PL"else"data_irt1pl_ok.csv")
 assert hashlib.sha256(source.read_bytes()).hexdigest()==old["item_map_report"]["cases"][case]["data_sha256"]
 pd.read_csv(source).to_csv(d/"data.csv",index=False)
 save(d/"expected.json",dict(original=old["item_map_report"]["cases"][case],cached_native=json.loads((ROOT/"validation/global_output_batch4/EVIDENCE.json").read_text())["models"][case]["Python"]))
 save(d/"fixture.json",dict(path=str(source.relative_to(ROOT)),sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
archive=json.loads((ROOT/"validation/mirt_cfa_phase1/EVIDENCE.json").read_text());d=OUT/"MRasch2D";d.mkdir(exist_ok=True)
for name in("data.csv","settings.json","integration.csv","fit/raw_parameters.csv","fit/metadata.json","fixed_python/fit.json"):
 p=d/Path(name).name;p.write_text(archive["files"]["Rasch/"+name])
from validation.global_output_batch5.joint_kernel import joint_function,hessian
try:
 meta=json.loads((d/"metadata.json").read_text());assert meta["converged"]and meta["version"]=="1.48"
 payload=json.loads((d/"fit.json").read_text())
 # fixed_python/fit.json is the original preflight start, NOT the calibrated R center.
 # Reuse its public model schema only; actual coefficients come from the archived fitted R values.
 values=pd.read_csv(d/"raw_parameters.csv");names=list(pd.read_csv(d/"data.csv").columns)
 slopes=np.array([[float(values.loc[(values["item"]==name)&(values["name"]==field),"value"].iloc[0])for field in("a1","a2")]for name in names])
 intercepts=np.array([float(values.loc[(values["item"]==name)&(values["name"]=="d"),"value"].iloc[0])for name in names])
 assert np.array_equal(slopes,np.asarray(json.loads((d/"settings.json").read_text())["pattern"],float))
 assert abs(np.tanh(values.loc[values["name"]=="eta12","value"].iloc[0])-meta["covariance"][0][1])<=1e-12
 payload["parameters"]={"slopes":slopes.tolist(),"intercepts":intercepts.tolist()}
 payload["latent_covariance"]=meta["covariance"]
 save(d/"reference_center_fit.json",payload)
 model=FitResult.from_dict(payload).model
 x=pd.read_csv(d/"data.csv").to_numpy(int);grid=pd.read_csv(d/"integration.csv");nodes=grid[["F1","F2"]].to_numpy();w=grid.weight.to_numpy()
 rho=float(meta["covariance"][0][1]);v=np.r_[np.asarray(model.parameters["intercepts"]),rho];original={k:np.asarray(a).copy()for k,a in model.parameters.items()}
 fun=joint_function(model,x,nodes,w);score=[]
 for step in(1e-5,5e-6):
  gg=[]
  for i in range(len(v)):
   h=step*max(1,abs(v[i]));u=v.copy();l=v.copy();u[i]+=h;l[i]-=h;gg.append((fun(u)-fun(l))/(2*h*len(x)))
  score.append(max(abs(np.asarray(gg))))
 ll=fun(v);identity=abs(ll-meta["logLik"]);preflight=max(score)<=1e-5 and identity<=1e-6
 record=dict(preflight=bool(preflight),score_per_person=max(score),likelihood_identity=identity,center=v.tolist(),original_converged=True,full_coordinates=16,latent_nuisance="rho12",new_calibrations=0)
 if preflight:
  t=time.perf_counter();H1=hessian(fun,v,.01);H2=hessian(fun,v,.005);I=-(4*H2-H1)/3;C=np.linalg.inv(I);e=np.linalg.eigvalsh(C)
  assert e[0]>0 and e[-1]/e[0]<=1e8
  s=np.sqrt(np.diag(C));change=np.max(abs(H2-H1)/(np.sqrt(abs(np.diag(I)))[:,None]*np.sqrt(abs(np.diag(I)))[None,:]))
  assert change<=.001
  model.set_parameters(intercepts=v[:-1]);p=model.probability(np.array([[-2.,-2.],[0.,0.],[2.,2.]]))
  record.update(covariance=C.tolist(),information=I.tolist(),SE=s.tolist(),condition=float(e[-1]/e[0]),information_stability=float(change),seconds=time.perf_counter()-t,probability=np.asarray(p).tolist())
 else:record["decision"]="NEW CALIBRATION REQUIRED: archived full-joint center failed registered stationarity/identity; skipped, no refit"
 model.set_parameters(intercepts=v[:-1])
 save(d/"Python.json",record)
except Exception as ex:save(d/"Python.json",dict(preflight=False,error=type(ex).__name__+": "+str(ex),decision="Bounded native information diagnostic failed; no calibration attempted"))
save(OUT/"CONFIG.json",dict(protocol_sha256=hashlib.sha256(Path(__file__).with_name("PROTOCOL.json").read_bytes()).hexdigest(),item_calibrations=0,Monte_Carlo=0))
print("Prepared archived binary and one joint MIRT center; zero fits.")
