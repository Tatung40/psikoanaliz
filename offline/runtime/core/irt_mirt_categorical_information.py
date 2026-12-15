"""Scoped categorical full joint observed information; no estimator or inference."""
import hashlib,json,time
from pathlib import Path
from importlib.metadata import version
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
ASSETS=("validation/global_output_batch6/EVIDENCE.json","validation/global_output_batch6/joint_kernel.py","validation/global_output_batch5/joint_kernel.py")
NOTE="Ortak gözlenen bilgi eğrilik SS/kovaryansı; faktör korelasyonu dahildir. Sınırlı sayısal kanıt; GA/p veya örnekleme kapsaması sertifikası değildir."
def fingerprint():
 return tuple(hashlib.sha256(p.read_bytes()).hexdigest()if p.is_file()else"MISSING"for p in(Path(__file__),*(ROOT/p for p in ASSETS)))
def _pure_objective(model,name,x,pattern,nodes,weights):
 from scipy.special import logsumexp
 from validation.global_output_batch6.joint_kernel import apply_parameters
 x=np.asarray(x)
 if x.dtype.kind not in"iu":raise ValueError("Integer categories required")
 patterns,freq=np.unique(x,axis=0,return_counts=True);C=int(np.asarray(model.n_categories).ravel()[0]);indicator=np.eye(C)[patterns].reshape(len(patterns),-1)
 u0,i0=np.unique(nodes[:,0],return_inverse=True);u1,i1=np.unique(nodes[:,1],return_inverse=True)
 if len(u0)!=15 or len(u1)!=15 or len(nodes)!=225 or len(np.unique(np.column_stack((i0,i1)),axis=0))!=225:raise ValueError("Exact GH15 squared Cartesian grid required")
 diagonal=np.column_stack((u0,u1));columns=[np.repeat(np.asarray(pattern,bool)[:,q],C)for q in range(2)];indices=(i0,i1)
 original=np.asarray(model.probability(nodes),float);small=np.asarray(model.probability(diagonal),float)
 reconstructed=np.stack([small[indices[np.flatnonzero(pattern[j])[0]],j,:]for j in range(x.shape[1])],axis=1)
 if original.shape!=reconstructed.shape or np.max(abs(original-reconstructed))>1e-10:raise ValueError("Native pure-item factorization identity failed")
 def evaluate(v):
  apply_parameters(model,name,pattern,v);p=np.asarray(model.probability(diagonal),float)
  if not np.isfinite(p).all()or np.any(p<=0):raise ValueError("Invalid probabilities; no clipping")
  lp=np.log(p).reshape(15,-1);parts=[indicator[:,mask]@lp[:,mask].T for mask in columns];logs=parts[0][:,i0]+parts[1][:,i1]
  rho=float(v[-1])
  if not abs(rho)<1:raise ValueError("Invalid rho")
  S=np.array([[1.,rho],[rho,1.]])
  lm=np.log(weights)-.5*np.linalg.slogdet(S)[1]-.5*np.sum((nodes@np.linalg.inv(S)-nodes)*nodes,axis=1);lm-=logsumexp(lm)
  return float(freq@logsumexp(logs+lm,axis=1))
 return evaluate
def enrich(outcome,result):
 out={"metadata":{k:v for k,v in result["metadata"].items()if not k.startswith("Joint_information_")},"tables":{k:v for k,v in result["tables"].items()if k not in("Joint_parameter_SD","Joint_parameter_covariance")}}
 meta,tables=out["metadata"],out["tables"]
 try:
  from mirt.results.fit_result import FitResult
  from validation.global_output_batch6.joint_kernel import specification,hessian
  name=outcome.get("model")
  if name not in("PCM","GPCM","GRM","NRM")or outcome.get("exploratory")or outcome.get("correlated")is not True or outcome.get("missing")is not None:return out
  fit=outcome["fit"];x=outcome["coded"];J=10 if name=="NRM"else 15;C=4 if name=="NRM"else 5
  pattern=np.asarray(outcome["pattern"],bool);expected=np.zeros((J,2),bool);expected[:J//2,0]=True;expected[J//2:,1]=True
  if version("mirt")!="1.2.0"or x.shape!=(500,J)or not np.array_equal(pattern,expected)or not fit.converged:return out
  settings=dict(n_quadpts=15,max_iter=3000 if name=="NRM"else 1000,tol=1e-9 if name=="NRM"else 1e-7)
  if outcome["settings"]!=settings or fit.model.n_factors!=2 or not np.all(np.asarray(fit.model.n_categories)==C):return out
  data=x.to_numpy(float);S=np.asarray(outcome["covariance"],float);mean=getattr(fit,"latent_mean",None)
  if not np.isfinite(data).all()or not np.array_equal(data,data.astype(int))or any(set(data[:,j])!=set(range(C))for j in range(J)):return out
  if S.shape!=(2,2)or not np.array_equal(np.diag(S),[1.,1.])or not np.allclose(S,S.T,atol=1e-12,rtol=0)or abs(S[0,1])>=.9999:return out
  if mean is not None and not np.array_equal(np.asarray(mean),np.zeros(2)):return out
  proof=json.loads((ROOT/ASSETS[0]).read_text());record=proof["models"].get(name,{})
  if not record.get("passed")or not all(record.get("gates",{}).values())or proof["new_item_calibrations"]!=0 or proof["Monte_Carlo"]!=0:return out
  pars={k:np.asarray(v,float)for k,v in fit.model.parameters.items()};masks=fit.model.free_parameter_masks
  if any(not np.isfinite(a).all()for a in pars.values()):return out
  if name=="NRM":
   a,d=pars["slopes"],pars["intercepts"];am=np.broadcast_to(pattern[:,None,:],(J,C,2)).copy();am[:,0]=False;dm=np.ones((J,C),bool);dm[:,0]=False
   if a.shape!=(J,C,2)or d.shape!=(J,C)or np.any(a[~am]!=0)or np.any(d[:,0]!=0)or np.max(abs(a))>=4.9999 or np.max(abs(d))>=5.9999:return out
   if not np.array_equal(masks.get("slopes"),am)or not np.array_equal(masks.get("intercepts"),dm):return out
   if any(a[np.flatnonzero(pattern[:,q])[0],1,q]<=np.sqrt(np.finfo(float).eps)for q in range(2)):return out
  else:
   a=pars["discrimination"];field="thresholds"if name=="GRM"else"steps";b=pars[field]
   if a.shape!=(J,2)or b.shape!=(J,C-1)or np.any(a[~pattern]!=0)or np.max(abs(b))>=5.9999:return out
   if name=="PCM":
    if not np.array_equal(a,pattern.astype(float)):return out
   elif not np.all((a[pattern]>.1001)&(a[pattern]<4.9999)):return out
   if name=="GRM"and np.any(np.diff(b,axis=1)<=1e-6):return out
   if not np.array_equal(masks.get("discrimination",np.ones_like(a,bool)),np.zeros_like(pattern)if name=="PCM"else pattern):return out
   if not np.array_equal(masks.get(field,np.ones_like(b,bool)),np.ones_like(b,bool)):return out
  blocks,_=specification(name,fit.model,pattern);v=np.r_[blocks.ravel(),S[0,1]]
  if len(v)!=record["Python"]["full_coordinates"]or fit.n_parameters!=len(v):return out
  signature=hashlib.sha256(json.dumps([fingerprint(),x.to_dict(orient="split"),{k:a.tolist()for k,a in pars.items()},S.tolist(),settings],sort_keys=True,default=str).encode()).hexdigest()
  if result["metadata"].get("Joint_information_fingerprint")==signature and all(k in result["tables"]for k in("Joint_parameter_SD","Joint_parameter_covariance")):return {"metadata":dict(result["metadata"]),"tables":dict(result["tables"])}
  clone=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model
  z,w=np.polynomial.hermite.hermgauss(15);z*=np.sqrt(2);w/=np.sqrt(np.pi);a1,a2=np.meshgrid(z,z,indexing="ij");nodes=np.column_stack((a1.ravel(),a2.ravel()));weights=np.outer(w,w).ravel()
  fun=_pure_objective(clone,name,data.astype(int),pattern,nodes,weights);scores=[]
  for step in(1e-5,5e-6):
   g=[]
   for i in range(len(v)):
    h=step*max(1,abs(v[i]));u=v.copy();l=v.copy();u[i]+=h;l[i]-=h;g.append((fun(u)-fun(l))/(2*h*len(x)))
   scores.append(max(abs(np.asarray(g))))
  identity=abs(fun(v)-fit.log_likelihood)
  if max(scores)>1e-5 or identity>1e-6:
   meta.update(Joint_information_refusal="Joint stationarity/likelihood gate failed",Joint_information_score_per_person=max(scores),Joint_information_likelihood_identity=identity);return out
  started=time.perf_counter();H1=hessian(fun,v,.01);H2=hessian(fun,v,.005);I=-(4*H2-H1)/3;cov=np.linalg.inv(I);ev=np.linalg.eigvalsh(cov)
  scale=np.sqrt(abs(np.diag(I)));stability=float(np.max(abs(H1-H2)/(scale[:,None]*scale[None,:])))
  if ev[0]<=0 or ev[-1]/ev[0]>1e8 or stability>.001:
   meta.update(Joint_information_refusal="Joint PD/conditioning/stability gate failed",Joint_information_stability=stability);return out
  labels=[]
  for j,item in enumerate(x):
   q=np.flatnonzero(pattern[j])[0]+1
   if name=="NRM":labels.extend([f"{item}:a{q}[category{k}]"for k in range(1,C)]+[f"{item}:d[category{k}]"for k in range(1,C)])
   else:labels.extend(([f"{item}:a{q}"]if name!="PCM"else[])+[f"{item}:{'threshold'if name=='GRM'else'step'}{k}"for k in range(1,C)])
  labels.append("rho12")
  tables["Joint_parameter_SD"]=pd.DataFrame({"Parametre":labels,"Kestirim":v,"Ortak eğrilik SS":np.sqrt(np.diag(cov)),"Belirsizlik türü":NOTE})
  tables["Joint_parameter_covariance"]=pd.DataFrame(cov,index=labels,columns=labels).rename_axis("Parametre").reset_index()
  meta.update(Joint_information_fingerprint=signature,Joint_information_status="AVAILABLE WITH LIMITED EVIDENCE",Joint_information_scope=f"{name}: completeN500/J{J}/C{C}/2D pure/GH15^2, zero means/unit variances, free rho; frozen-center numerical reference only",Joint_information_note=NOTE,Joint_information_score_per_person=max(scores),Joint_information_condition=float(ev[-1]/ev[0]),Joint_information_stability=stability,Joint_information_seconds=time.perf_counter()-started)
 except(AttributeError,KeyError,ValueError,TypeError,OSError,ImportError,np.linalg.LinAlgError):
  return out
 return out
