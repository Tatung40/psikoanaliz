"""Scoped full joint observed information. No fit, prior, CI or p-value."""
import hashlib,json
from pathlib import Path
from importlib.metadata import version
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
ASSETS=("validation/global_output_batch5/EVIDENCE.json","validation/global_output_batch5/joint_kernel.py")
NOTE="Ortak gözlenen bilgi eğrilik SS; madde ve serbest faktör korelasyonu birlikte. Sayısal kanıt sınırlıdır; GA/p veya kapsama sertifikası değildir."
def fingerprint():
 return tuple(hashlib.sha256(p.read_bytes()).hexdigest()if p.is_file()else"MISSING"for p in(Path(__file__),*(ROOT/x for x in ASSETS)))
def enrich(outcome,result):
 out={"metadata":{k:v for k,v in result["metadata"].items()if not k.startswith("Joint_information_")},"tables":{k:v for k,v in result["tables"].items()if k not in("Joint_parameter_SD","Joint_parameter_covariance")}}
 meta,tables=out["metadata"],out["tables"]
 try:
  from mirt.results.fit_result import FitResult
  from validation.global_output_batch5.joint_kernel import joint_function,hessian
  name=outcome.get("model");free=name=="2PL";case="MIRT_M2PL"if free else"MIRT"
  if name not in("Rasch","1PL (a=1)","2PL")or outcome.get("exploratory")or outcome.get("correlated")is not True:return out
  fit=outcome["fit"];x=outcome["coded"];pattern=np.asarray(outcome["pattern"],bool)
  expected=np.zeros((15,2),bool);expected[:7,0]=True;expected[7:,1]=True
  if version("mirt")!="1.2.0"or x.shape!=(500,15)or not np.array_equal(pattern,expected):return out
  if outcome["settings"]!=dict(n_quadpts=15,max_iter=1000,tol=1e-7)or not fit.converged or outcome.get("missing")is not None:return out
  data=x.to_numpy();S=np.asarray(outcome["covariance"],float)
  if not np.isin(data,[0,1]).all()or S.shape!=(2,2)or not np.array_equal(np.diag(S),[1.,1.]):return out
  mean=getattr(fit,"latent_mean",None)  # Native fixed-zero mean is also represented by an absent/None field.
  if mean is not None and not np.array_equal(np.asarray(mean),np.zeros(2)):return out
  proof=json.loads((ROOT/ASSETS[0]).read_text());record=proof.get(case,{})
  if not record.get("passed")or not all(record.get("gates",{}).values()):return out
  slopes=np.asarray(fit.model.parameters["slopes"],float);d=np.asarray(fit.model.parameters["intercepts"],float)
  masks=fit.model.free_parameter_masks
  if not np.array_equal(np.asarray(masks["slopes"],bool),pattern if free else np.zeros_like(pattern))or not np.array_equal(np.asarray(masks["intercepts"],bool),np.ones(15,bool)):return out
  if slopes.shape!=(15,2)or d.shape!=(15,)or not np.all(slopes[~pattern]==0)or not np.isfinite(d).all():return out
  if free:
   if not np.all((slopes[pattern]>.1001)&(slopes[pattern]<4.9999))or np.max(abs(d))>=5.9999:return out
  elif not np.array_equal(slopes,pattern.astype(float)):return out
  rho=float(S[0,1])
  if abs(rho)>=.9999:return out
  v=np.r_[slopes[pattern],d,rho]if free else np.r_[d,rho]
  signature=hashlib.sha256(json.dumps([fingerprint(),x.to_dict(orient="split"),slopes.tolist(),d.tolist(),S.tolist()],sort_keys=True,default=str).encode()).hexdigest()
  if result["metadata"].get("Joint_information_fingerprint")==signature and all(k in result["tables"]for k in("Joint_parameter_SD","Joint_parameter_covariance")):return {"metadata":dict(result["metadata"]),"tables":dict(result["tables"])}
  clone=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model
  z,w=np.polynomial.hermite.hermgauss(15);z=z*np.sqrt(2);w=w/np.sqrt(np.pi)
  a,b=np.meshgrid(z,z,indexing="ij");nodes=np.column_stack((a.ravel(),b.ravel()));mass=np.outer(w,w).ravel()
  fun=joint_function(clone,data.astype(int),nodes,mass,free_slopes=free);scores=[]
  for step in(1e-5,5e-6):
   g=[]
   for j in range(len(v)):
    h=step*max(1,abs(v[j]));u=v.copy();l=v.copy();u[j]+=h;l[j]-=h;g.append((fun(u)-fun(l))/(2*h*len(x)))
   scores.append(max(abs(np.asarray(g))))
  identity=abs(fun(v)-fit.log_likelihood)
  if max(scores)>1e-5 or identity>1e-6:
   meta.update(Joint_information_refusal="Full joint stationarity/likelihood gate failed",Joint_information_score_per_person=max(scores),Joint_information_likelihood_identity=identity)
   return out
  H1=hessian(fun,v,.01);H2=hessian(fun,v,.005);I=-(4*H2-H1)/3
  C=np.linalg.inv(I);ev=np.linalg.eigvalsh((C+C.T)/2)
  scale=np.sqrt(abs(np.diag(I)));stability=float(np.max(abs(H1-H2)/(scale[:,None]*scale[None,:])))
  if ev[0]<=0 or ev[-1]/ev[0]>1e8 or stability>.001:
   meta.update(Joint_information_refusal="Positive-definiteness/conditioning/stability gate failed",Joint_information_stability=stability)
   return out
  labels=([str(item)+":a"+str(np.flatnonzero(pattern[i])[0]+1)for i,item in enumerate(x)]if free else[])+[str(item)+":d"for item in x]+["rho12"]
  tables["Joint_parameter_SD"]=pd.DataFrame({"Parametre":labels,"Kestirim":v,"Ortak eğrilik SS":np.sqrt(np.diag(C)),"Belirsizlik türü":NOTE})
  tables["Joint_parameter_covariance"]=pd.DataFrame(C,index=labels,columns=labels).rename_axis("Parametre").reset_index()
  meta.update(Joint_information_fingerprint=signature,Joint_information_status="AVAILABLE WITH LIMITED EVIDENCE",Joint_information_scope="N500/J15/2D complete pure7+8, GH15^2, zero means/unit variances, free rho; archived fixed-center R numerical reference only",
              Joint_information_score_per_person=max(scores),Joint_information_condition=float(ev[-1]/ev[0]),Joint_information_stability=stability,Joint_information_note=NOTE)
 except(AttributeError,KeyError,ValueError,TypeError,OSError,ImportError,np.linalg.LinAlgError):
  return out
 return out
