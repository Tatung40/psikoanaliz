"""Minimal new partial calibrations only where no suitable partial archive exists.
Two workers, one attempt/profile, original GH15^q and absolute shared deadline.
"""
import concurrent.futures,hashlib,json,subprocess,time,traceback,shutil,sys
from pathlib import Path
import numpy as np,pandas as pd
from mirt.results.fit_result import FitResult
from core.irt_multidim import fit
from validation.mega_scientific_closure.information import engine,evaluate
ROOT=Path("validation-output/mega/expansion");ROOT.mkdir(parents=True,exist_ok=True)
DEADLINE=1796491584.0 # 2026-12-05 17:26:24 UTC; original campaign start15:26:24 +7200s.
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
def worker(profile,mode):
 name,Q=profile.split("_");Q=int(Q);d=ROOT/profile/name;d.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
 result=dict(profile=profile,mode=mode,passed=False,python_calibrations=int((d/"NATIVE_ATTEMPTED.json").is_file()),R_calibrations=int((d/"fit/CALIBRATION_ATTEMPTED").is_file()))
 try:
  if mode=="calibrate":
   if time.time()>=DEADLINE:raise TimeoutError("Original shared120minute campaign deadline")
   archive=json.loads(Path("validation/mirt_cfa_phase"+("1"if Q==2 else"2")+"/EVIDENCE.json").read_text())["files"]
   key=name
   cfg=json.loads(archive[key+"/settings.json"]);x=pd.read_csv(__import__("io").StringIO(archive[key+"/data.csv"]));p=np.asarray(cfg["pattern"],bool);C=2 if name in("Rasch","2PL")else int(cfg["n_categories"])
   assert p.shape==(len(x.columns),Q)and np.all(p.sum(1)==1)and cfg["n_quadpts"]==15
   cfg.update(model=name,q=Q,n_categories=C,n_quadpts=15,max_iter=cfg.get("max_iter",1000),tol=cfg.get("tol",1e-7))
   # Original dataset preserved; same Bernoulli mask across all compatible same-shaped fixtures.
   rng=np.random.default_rng(2026120502);mask=rng.random(x.shape)<.05
   assert not mask.all(0).any()and all(set(x.loc[~mask[:,j],c])==set(range(C))for j,c in enumerate(x))
   x=x.astype(float).mask(mask);x.to_csv(d/"data.csv",index=False);save(d/"MASK.json",dict(seed=2026120502,mask=mask.astype(int).tolist(),data_sha256=hashlib.sha256((d/"data.csv").read_bytes()).hexdigest()));save(d/"settings.json",cfg)
   for f in("integration.csv","trace.csv"):(d/f).write_text(archive[key+"/"+f])
   save(d/"CALIBRATION_CONFIG.json",dict(original_source="mirt_cfa_phase"+str(Q-1),original_config=cfg,new_partial=True,R_start="original cold declared constraints; no native/R fitted-item seeding",native_start="unchanged actual production cold adapter",independent_engines_same_observed_data=True))
   save(d/"NATIVE_ATTEMPTED.json",dict(started=time.time()));result["python_calibrations"]=1
   native_data=x;native_labels=None
   if name=="NRM":
    native_labels=tuple(str(k)for k in range(C));native_data=x.map(lambda v:np.nan if pd.isna(v)else native_labels[int(v)])
   out=fit(native_data,name,p,labels=native_labels,correlated="full"if Q==3 else True,n_quadpts=15,max_iter=cfg["max_iter"],tol=cfg["tol"])
   assert np.array_equal(out["coded"].to_numpy()<0,mask)and np.array_equal(out["coded"].to_numpy()[~mask],x.to_numpy()[~mask])
   payload=out["fit"].to_dict(include_standard_errors=False);save(d/"NATIVE_COLD.json",payload)
   # Preserve the exact proven R calibration setup, omit only irrelevant person-scoring output.
   source=Path("validation/mirt_cfa_phase1/reference.R").read_text();anchor="\n{\n allp<-"
   assert source.count(anchor)==1
   source=source[:source.index(anchor)]+"\njsonlite::write_json(meta,file.path(out,'metadata.json'),auto_unbox=TRUE,pretty=TRUE,digits=NA)\ncapture.output(sessionInfo(),file=file.path(out,'sessionInfo.txt'))\n"
   (d/"CALIBRATION_REFERENCE.R").write_text(source)
   remaining=min(600,DEADLINE-time.time())
   if remaining<=0:raise TimeoutError("Original campaign deadline before R")
   with(d/"CALIBRATION_R.log").open("w")as log:proc=subprocess.run(["Rscript",str(d/"CALIBRATION_REFERENCE.R"),str(d),"fit"],stdout=log,stderr=subprocess.STDOUT,text=True,timeout=remaining)
   result["R_calibrations"]=int((d/"fit/CALIBRATION_ATTEMPTED").is_file())
   if proc.returncode:raise RuntimeError("R calibration returned "+str(proc.returncode))
   result["calibration_process_completed"]=True
  else:
   cfg=json.loads((d/"settings.json").read_text());x=pd.read_csv(d/"data.csv");p=np.asarray(cfg["pattern"],bool);C=int(cfg["n_categories"])
   cold=FitResult.from_dict(json.loads((d/"NATIVE_COLD.json").read_text()));out=dict(fit=cold,covariance=np.asarray(cold.latent_covariance))
   meta=json.loads((d/"fit/metadata.json").read_text());sv=pd.read_csv(d/"fit/raw_parameters.csv");S=np.asarray(meta["covariance"]);model=engine(name,p,C)
   def val(item,f):return float(sv.loc[(sv.item==item)&(sv.name==f),"value"].iloc[0])
   if name=="NRM":
    a=np.zeros((len(x.columns),C,Q));b=np.zeros((len(x.columns),C))
    for j,item in enumerate(x):
     for q in range(Q):
      a[j,:,q]=[val(item,"ak"+str(k)+"_"+str(q+1))*val(item,"a"+str(q+1))for k in range(C)]
     b[j]=[val(item,"d"+str(k))for k in range(C)]
    params=dict(slopes=a,intercepts=b)
   else:
    a=np.array([[val(item,"a"+str(q+1))for q in range(Q)]for item in x])
    if name in("Rasch","2PL"):params=dict(slopes=a,intercepts=np.array([val(item,"d")for item in x]))
    else:
     ds=np.array([[val(item,"d"+str(k))for k in range(1,C)]for item in x]);bs=-ds/a.sum(1)[:,None]if name=="GRM"else -np.diff(np.column_stack((np.zeros(len(x.columns)),ds)),axis=1)/a.sum(1)[:,None]
     params=dict(discrimination=a,**{"thresholds"if name=="GRM"else"steps":bs})
   model.set_parameters(**params)
   native=out["fit"];pdiff=max(float(np.max(abs(np.asarray(native.model.parameters[k])-v)))for k,v in params.items());cdiff=float(np.max(abs(np.asarray(out["covariance"])-S)))
   result.update(R_converged=bool(meta["converged"]),Python_converged=bool(native.converged),parameter_max=pdiff,latent_covariance_max=cdiff)
   trace=pd.read_csv(d/"trace.csv").iloc[:,:Q].to_numpy();npb=np.asarray(native.model.probability(trace))
   if npb.ndim==2:npb=np.stack((1-npb,npb),axis=-1)
   rp=pd.read_csv(d/"fit/probabilities.csv").sort_values(["Node","Item","Category"]).Probability.to_numpy().reshape(len(trace),len(x.columns),C)
   pi=np.stack([native.model.item_information_matrix(trace,j)for j in range(len(x.columns))],axis=1)
   ri=pd.read_csv(d/"fit/information.csv").sort_values(["Node","Item","Row","Column"]).Information.to_numpy().reshape(len(trace),len(x.columns),Q,Q)
   probability_gap=float(np.max(abs(npb-rp)));information_gap=float(np.max(abs(pi-ri)));common_LL_gap=abs(float(native.log_likelihood)-meta["logLik"])
   result.update(calibration_probability_max=probability_gap,calibration_information_max=information_gap,common_logLik_gap=common_LL_gap)
   result["calibration_gates"]=dict(probability=probability_gap<=.0001,information=information_gap<=.001,common_logLik=common_LL_gap<=.001,convergence=bool(meta["converged"]and native.converged),parameters=pdiff<=.001,covariance=cdiff<=.001,identification=bool(meta["constraints_valid"]),no_prior=meta["logPrior"]==0)
   if not all(result["calibration_gates"].values()):raise ValueError("Original calibration agreement prerequisites failed")
   grid=pd.read_csv(d/"integration.csv");nodes=grid.iloc[:,:Q].to_numpy();weights=grid.weight.to_numpy()
   rec=evaluate(name,model,x.to_numpy(),p,S,nodes,weights,meta["logLik"]);rec.update(new_item_calibrations=2,Monte_Carlo=0)
   save(d/"Python.json",rec)
   if not rec["preflight"]:raise ValueError("Observed-data R-center native stationarity/information gate failed")
   # Information evaluation at the actual independent stationary R partial center.
   sv.to_csv(d/"raw_parameters.csv",index=False,float_format="%.17g");save(d/"metadata.json",meta)
   if Q==2:
    ix=sv.item=="GROUP";sv.loc[ix,"name"]="eta12";sv.loc[ix,"value"]=np.arctanh(S[0,1]);sv.to_csv(d/"raw_parameters.csv",index=False,float_format="%.17g")
    ref="validation/mega_scientific_closure/masked_reference.R";args=[str(d.parent),name]
   else:ref="validation/mega_scientific_closure/masked_3d_reference.R";args=[str(d),name]
   remaining=min(300,DEADLINE-time.time())
   if remaining<=0:raise TimeoutError("Original campaign deadline before fixed information")
   with(d/"INFORMATION_R.log").open("w")as log:proc=subprocess.run(["Rscript",ref,*args],stdout=log,stderr=subprocess.STDOUT,text=True,timeout=remaining)
   if proc.returncode:raise RuntimeError("R information process returned "+str(proc.returncode))
   result["reference_completed"]=True
 except Exception:
  result["error"]=traceback.format_exc();result["R_calibrations"]=int((d/"fit/CALIBRATION_ATTEMPTED").is_file())
 result["seconds"]=time.perf_counter()-started;save(d/("CALIBRATION_EXECUTION.json"if mode=="calibrate"else"EXECUTION.json"),result);return result
if __name__=="__main__":
 if sys.argv[1]=="--worker":
  worker(sys.argv[3],sys.argv[2]);sys.exit(0)
 mode=sys.argv[1];names=sys.argv[2:]
 def bounded(profile):
  name=profile.split("_")[0];d=ROOT/profile/name;d.mkdir(parents=True,exist_ok=True);remaining=min(900 if mode=="calibrate"else 600,DEADLINE-time.time());filename="CALIBRATION_EXECUTION.json"if mode=="calibrate"else"EXECUTION.json"
  try:
   if remaining<=0:raise TimeoutError("Original shared campaign deadline")
   with(d/(mode+"_WORKER.log")).open("w")as log:subprocess.run([sys.executable,__file__,"--worker",mode,profile],stdout=log,stderr=subprocess.STDOUT,timeout=remaining,check=True)
   return json.loads((d/filename).read_text())
  except Exception:
   r=dict(profile=profile,mode=mode,passed=False,error=traceback.format_exc(),python_calibrations=int((d/"NATIVE_ATTEMPTED.json").is_file()),R_calibrations=int((d/"fit/CALIBRATION_ATTEMPTED").is_file()))
   save(d/filename,r);return r
 with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:
  results=list(pool.map(bounded,names))
 save(ROOT/(mode.upper()+"_EXECUTIONS.json"),dict(models=results,deadline=DEADLINE,workers=2,coverage_MC=0))
 print("MEGA_EXECUTIONS="+json.dumps(results))
