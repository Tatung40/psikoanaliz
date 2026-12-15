"""Evidence-gated joint observed-response information; no fitting or inference."""
import hashlib,json,itertools,time
from pathlib import Path
from importlib.metadata import version
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
ASSETS=("validation/mega_scientific_closure/B_EVIDENCE.json","validation/mega_scientific_closure/joint_kernel.py","validation/mega_scientific_closure/information.py","validation/mega_scientific_closure/PROTOCOL.json","validation/global_output_batch5/joint_kernel.py")
NOTE="Gözlenen yanıtlara koşullu ortak bilgi eğrilik SS/kovaryansı; serbest faktör korelasyonları dahildir. Sınırlı sayısal kanıt; örnekleme SH, GA/p veya kapsama sertifikası değildir."
def fingerprint():
 return tuple(hashlib.sha256(p.read_bytes()).hexdigest()if p.is_file()else"MISSING"for p in(Path(__file__),*(ROOT/x for x in ASSETS)))
def enrich(outcome,result):
 out={"metadata":{k:v for k,v in result["metadata"].items()if not k.startswith("Joint_information_")},"tables":{k:v for k,v in result["tables"].items()if k not in("Joint_parameter_SD","Joint_parameter_covariance")}}
 meta,tables=out["metadata"],out["tables"]
 if outcome.get("missing")is None:return out
 try:
  from mirt.results.fit_result import FitResult
  from validation.mega_scientific_closure.information import evaluate
  name="Rasch"if outcome.get("model")=="1PL (a=1)"else outcome.get("model")
  fit=outcome["fit"];x=outcome["coded"];q=fit.model.n_factors;pattern=np.asarray(outcome["pattern"],bool)
  if version("mirt")!="1.2.0"or name not in("Rasch","2PL","PCM","GPCM","GRM","NRM")or q not in(2,3)or (name=="NRM"and q!=2)or outcome.get("exploratory")or not fit.converged:return out
  if not outcome.get("correlated")or(q==3 and outcome.get("correlated")!="full"):return out
  N,J=x.shape;C=2 if name in("Rasch","2PL")else int(np.asarray(fit.model.n_categories).ravel()[0])
  cached=(name=="2PL"and q==2 and(N,J,C)==(400,10,2))
  expected=np.zeros((J,q),bool)
  if cached:expected[[0,1,2,3,8,9],0]=True;expected[[4,5,6,7],1]=True
  elif q==2 and(N,J,C)==(500,10 if name=="NRM"else 15,4 if name=="NRM"else 2 if name in("Rasch","2PL")else 5):expected[:J//2,0]=True;expected[J//2:,1]=True
  elif q==3 and(N,J,C)==(350,15,2 if name in("Rasch","2PL")else 5):expected[np.arange(J),np.arange(J)//5]=True
  else:return out
  if not np.array_equal(pattern,expected):return out
  settings=dict(n_quadpts=15,max_iter=3000 if name=="NRM"else 1000,tol=1e-9 if name=="NRM"else 1e-7)
  if outcome["settings"]!=settings:return out
  key="2PL_2_cached"if cached else name+"_"+str(q)
  record=json.loads((ROOT/ASSETS[0]).read_text())["models"].get(key,{})
  if not record.get("passed")or not record.get("gates")or not all(record["gates"].values()):return out
  if not cached and not all(record["execution"]["calibration_gates"].values()):return out
  data=x.to_numpy(float);mask=data<0
  if not mask.any()or mask.all(0).any()or not np.isin(data,range(-1,C)).all()or any(set(data[~mask[:,j],j])!=set(range(C))for j in range(J)):return out
  if not np.array_equal(mask,outcome["missing"]["mask"].to_numpy(bool)):return out
  S=np.asarray(outcome["covariance"],float);mean=getattr(fit,"latent_mean",None)
  if S.shape!=(q,q)or not np.array_equal(np.diag(S),np.ones(q))or not np.allclose(S,S.T,atol=1e-12,rtol=0)or np.linalg.eigvalsh(S)[0]<=0:return out
  if mean is not None and not np.array_equal(np.asarray(mean),np.zeros(q)):return out
  pars={k:np.asarray(v,float)for k,v in fit.model.parameters.items()};masks=fit.model.free_parameter_masks
  if any(not np.isfinite(a).all()for a in pars.values()):return out
  if name=="NRM":
   a,d=pars["slopes"],pars["intercepts"];am=np.broadcast_to(pattern[:,None,:],(J,C,q)).copy();am[:,0]=False;dm=np.ones((J,C),bool);dm[:,0]=False
   if a.shape!=(J,C,q)or d.shape!=(J,C)or np.any(a[~am]!=0)or np.any(d[:,0]!=0)or np.max(abs(a))>=4.9999 or np.max(abs(d))>=5.9999 or not np.array_equal(masks.get("slopes"),am)or not np.array_equal(masks.get("intercepts"),dm):return out
  elif name in("Rasch","2PL"):
   a,d=pars["slopes"],pars["intercepts"]
   if a.shape!=(J,q)or d.shape!=(J,)or np.any(a[~pattern]!=0)or np.max(abs(d))>=5.9999:return out
   if name=="Rasch"and not np.array_equal(a,pattern.astype(float)):return out
   if name=="2PL"and not np.all((a[pattern]>.1001)&(a[pattern]<4.9999)):return out
   if not np.array_equal(masks.get("slopes"),pattern if name=="2PL"else np.zeros_like(pattern))or not np.array_equal(masks.get("intercepts"),np.ones(J,bool)):return out
  else:
   a=pars["discrimination"];field="thresholds"if name=="GRM"else"steps";b=pars[field]
   if a.shape!=(J,q)or b.shape!=(J,C-1)or np.any(a[~pattern]!=0)or np.max(abs(b))>=5.9999:return out
   if name=="PCM"and not np.array_equal(a,pattern.astype(float)):return out
   if name!="PCM"and not np.all((a[pattern]>.1001)&(a[pattern]<4.9999)):return out
   if name=="GRM"and np.any(np.diff(b,axis=1)<=1e-6):return out
   if not np.array_equal(masks.get("discrimination",np.ones_like(a,bool)),np.zeros_like(pattern)if name=="PCM"else pattern)or not np.array_equal(masks.get(field,np.ones_like(b,bool)),np.ones_like(b,bool)):return out
  signature=hashlib.sha256(json.dumps([fingerprint(),x.to_dict(orient="split"),{k:v.tolist()for k,v in pars.items()},S.tolist(),settings],sort_keys=True,default=str).encode()).hexdigest()
  if result["metadata"].get("Joint_information_fingerprint")==signature and all(k in result["tables"]for k in("Joint_parameter_SD","Joint_parameter_covariance")):return {"metadata":dict(result["metadata"]),"tables":dict(result["tables"])}
  clone=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model
  z,w=np.polynomial.hermite.hermgauss(15);z*=np.sqrt(2);w/=np.sqrt(np.pi);nodes=np.asarray(list(itertools.product(z,repeat=q)));weights=np.prod(np.asarray(list(itertools.product(w,repeat=q))),axis=1)
  started=time.perf_counter();raw=data.copy();raw[mask]=np.nan
  rec=evaluate(name,clone,raw,pattern,S,nodes,weights,float(fit.log_likelihood))
  if not rec["preflight"]or "covariance"not in rec:
   meta.update(Joint_information_refusal="Observed-data joint stationarity/information gate failed",Joint_information_score_per_person=rec["score_per_person"],Joint_information_likelihood_identity=rec["likelihood_identity"]);return out
  v=np.asarray(rec["center"]);cov=np.asarray(rec["covariance"]);labels=[]
  if fit.n_parameters!=len(v):return out
  for j,item in enumerate(x):
   factor=np.flatnonzero(pattern[j])[0]+1
   if name=="NRM":labels.extend([f"{item}:a{factor}[category{k}]"for k in range(1,C)]+[f"{item}:d[category{k}]"for k in range(1,C)])
   elif name in("Rasch","2PL"):labels.extend(([f"{item}:a{factor}"]if name=="2PL"else[])+[f"{item}:d"])
   else:labels.extend(([f"{item}:a{factor}"]if name!="PCM"else[])+[f"{item}:{'threshold'if name=='GRM'else'step'}{k}"for k in range(1,C)])
  labels.extend(f"rho{i+1}{j+1}"for i in range(q)for j in range(i+1,q))
  if len(labels)!=len(v):return out
  tables["Joint_parameter_SD"]=pd.DataFrame({"Parametre":labels,"Kestirim":v,"Ortak eğrilik SS":np.sqrt(np.diag(cov)),"Belirsizlik türü":NOTE})
  tables["Joint_parameter_covariance"]=pd.DataFrame(cov,index=labels,columns=labels).rename_axis("Parametre").reset_index()
  scope=f"{name}: observed-response N{N}/J{J}/C{C}/{q}D pure/GH15^{q}; mean0/unit variances/free correlations; independently calibrated partial fixture and fixed-center information, conditional on runtime stationarity"
  meta.update(Joint_information_fingerprint=signature,Joint_information_status="AVAILABLE WITH LIMITED EVIDENCE",Joint_information_scope=scope,Joint_information_note=NOTE,Joint_information_score_per_person=rec["score_per_person"],Joint_information_condition=rec["condition"],Joint_information_stability=rec["information_stability"],Joint_information_seconds=time.perf_counter()-started,Missing_scope="LIMITED / matched independent observed-response calibration and full joint numerical information in registered profile; no missingness-mechanism/coverage certification")
 except(AttributeError,KeyError,ValueError,TypeError,OSError,ImportError,np.linalg.LinAlgError):return out
 return out
