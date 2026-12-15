"""Profile-limited 3D full joint observed curvature. No calibration/CI/p."""
import hashlib,json,time
from pathlib import Path
from importlib.metadata import version
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
ASSETS=("validation/global_output_batch7/EVIDENCE.json","validation/global_output_batch8/EVIDENCE.json","validation/global_output_batch8/PROTOCOL.json","validation/global_output_batch7/PROTOCOL.json","validation/global_output_batch7/joint_kernel.py","validation/global_output_batch5/joint_kernel.py")
NOTE="Ortak gözlenen bilgi eğrilik SS/kovaryansı; üç serbest faktör korelasyonu dahildir. Sınırlı sayısal kanıt; GA/p veya örnekleme kapsaması sertifikası değildir."
def fingerprint():
 return tuple(hashlib.sha256(p.read_bytes()).hexdigest()if p.is_file()else"MISSING"for p in(Path(__file__),*(ROOT/p for p in ASSETS)))
def enrich(outcome,result):
 if outcome.get("model")=="NRM":
  from core.irt_mirt_3d_nominal_information import enrich as nominal_enrich
  return nominal_enrich(outcome,result)
 out={"metadata":{k:v for k,v in result["metadata"].items()if not k.startswith("Joint_information_")},"tables":{k:v for k,v in result["tables"].items()if k not in("Joint_parameter_SD","Joint_parameter_covariance")}}
 meta,tables=out["metadata"],out["tables"]
 try:
  from mirt.results.fit_result import FitResult
  from validation.global_output_batch7.joint_kernel import specification,joint_function,hessian
  name=outcome.get("model");name="Rasch"if name=="1PL (a=1)"else name
  if name not in("Rasch","2PL","PCM","GPCM","GRM")or outcome.get("exploratory")or outcome.get("correlated")!="full"or outcome.get("missing")is not None:return out
  fit=outcome["fit"];x=outcome["coded"];p=np.asarray(outcome["pattern"],bool);expected=np.repeat(np.eye(3,dtype=bool),5,axis=0);binary=name in("Rasch","2PL");C=2 if binary else 5
  if version("mirt")!="1.2.0"or x.shape!=(350,15)or not np.array_equal(p,expected)or fit.model.n_factors!=3 or not fit.converged:return out
  if outcome["settings"]!=dict(n_quadpts=15,max_iter=1000,tol=1e-7):return out
  data=x.to_numpy(float);S=np.asarray(outcome["covariance"],float);mean=getattr(fit,"latent_mean",None)
  if not np.isfinite(data).all()or not np.array_equal(data,data.astype(int))or any(set(data[:,j])!=set(range(C))for j in range(15)):return out
  if S.shape!=(3,3)or not np.isfinite(S).all()or not np.array_equal(np.diag(S),np.ones(3))or not np.allclose(S,S.T,atol=1e-12,rtol=0)or np.linalg.eigvalsh(S)[0]<=0:return out
  if mean is not None and not np.array_equal(np.asarray(mean),np.zeros(3)):return out
  if not binary and not np.all(np.asarray(fit.model.n_categories)==C):return out
  proof=json.loads((ROOT/ASSETS[0]).read_text());record=proof["models"].get(name,{})
  if name=="Rasch":
   proof=json.loads((ROOT/"validation/global_output_batch8/EVIDENCE.json").read_text());record=proof["models"].get(name,{})
  if not record.get("passed")or not all(record.get("gates",{}).values())or proof["new_item_calibrations"]!=0 or proof["Monte_Carlo"]!=0:return out
  pars={k:np.asarray(v,float)for k,v in fit.model.parameters.items()};masks=fit.model.free_parameter_masks
  if any(not np.isfinite(a).all()for a in pars.values()):return out
  a=pars["slopes"if binary else"discrimination"];field="intercepts"if binary else"thresholds"if name=="GRM"else"steps";b=pars[field];afield="slopes"if binary else"discrimination"
  if a.shape!=(15,3)or b.shape!=((15,)if binary else(15,4))or np.any(a[~p]!=0)or np.max(abs(b))>=5.9999:return out
  unit=name in("Rasch","PCM")
  if unit:
   if not np.array_equal(a,p.astype(float)):return out
  elif not np.all((a[p]>.1001)&(a[p]<4.9999)):return out
  if name=="GRM"and np.any(np.diff(b,axis=1)<=1e-6):return out
  if not np.array_equal(masks.get(afield),np.zeros_like(p)if unit else p)or not np.array_equal(masks.get(field),np.ones(b.shape,bool)):return out
  blocks,_=specification(name,fit.model,p);v=np.r_[blocks.ravel(),S[[0,0,1],[1,2,2]]]
  if len(v)!=record["Python"]["full_coordinates"]or fit.n_parameters!=len(v):return out
  signature=hashlib.sha256(json.dumps([fingerprint(),x.to_dict(orient="split"),{k:a.tolist()for k,a in pars.items()},S.tolist(),outcome["settings"]],sort_keys=True,default=str).encode()).hexdigest()
  if result["metadata"].get("Joint_information_fingerprint")==signature and all(k in result["tables"]for k in("Joint_parameter_SD","Joint_parameter_covariance")):return {"metadata":dict(result["metadata"]),"tables":dict(result["tables"])}
  clone=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model
  z,w=np.polynomial.hermite.hermgauss(15);z*=np.sqrt(2);w/=np.sqrt(np.pi);mesh=np.meshgrid(z,z,z,indexing="ij");nodes=np.column_stack([a.ravel()for a in mesh]);weights=np.einsum("i,j,k->ijk",w,w,w).ravel()
  fun=joint_function(clone,name,data.astype(int),p,nodes,weights,v);scores=[]
  for step in(1e-5,5e-6):
   g=[]
   for i in range(len(v)):
    h=step*max(1,abs(v[i]));u=v.copy();l=v.copy();u[i]+=h;l[i]-=h;g.append((fun(u)-fun(l))/(2*h*len(x)))
   scores.append(max(abs(np.asarray(g))))
  identity=abs(fun(v)-fit.log_likelihood)
  if max(scores)>1e-5 or identity>1e-6:
   meta.update(Joint_information_refusal="Full joint stationarity/likelihood gate failed",Joint_information_score_per_person=max(scores),Joint_information_likelihood_identity=identity);return out
  started=time.perf_counter();H1=hessian(fun,v,.01);H2=hessian(fun,v,.005);I=-(4*H2-H1)/3;cov=np.linalg.inv(I);ev=np.linalg.eigvalsh(cov);scale=np.sqrt(abs(np.diag(I)));stability=float(np.max(abs(H1-H2)/(scale[:,None]*scale[None,:])))
  if ev[0]<=0 or ev[-1]/ev[0]>1e8 or stability>.001:
   meta.update(Joint_information_refusal="Full joint PD/conditioning/stability gate failed",Joint_information_stability=stability);return out
  labels=[]
  for j,item in enumerate(x):
   q=np.flatnonzero(p[j])[0]+1
   labels.extend(([f"{item}:a{q}"]if not unit else[])+([f"{item}:d"]if binary else[f"{item}:{'threshold'if name=='GRM'else'step'}{k}"for k in range(1,5)]))
  labels+=["rho12","rho13","rho23"]
  tables["Joint_parameter_SD"]=pd.DataFrame({"Parametre":labels,"Kestirim":v,"Ortak eğrilik SS":np.sqrt(np.diag(cov)),"Belirsizlik türü":NOTE})
  tables["Joint_parameter_covariance"]=pd.DataFrame(cov,index=labels,columns=labels).rename_axis("Parametre").reset_index()
  meta.update(Joint_information_fingerprint=signature,Joint_information_status="AVAILABLE WITH LIMITED EVIDENCE",Joint_information_scope=f"{name}: completeN350/J15/C{C}/pure3D5+5+5/GH15^3, mean0/unit variances, three free correlations; frozen-center numerical reference only",Joint_information_note=NOTE,Joint_information_score_per_person=max(scores),Joint_information_condition=float(ev[-1]/ev[0]),Joint_information_stability=stability,Joint_information_seconds=time.perf_counter()-started)
 except(AttributeError,KeyError,ValueError,TypeError,OSError,ImportError,np.linalg.LinAlgError):
  return out
 return out
