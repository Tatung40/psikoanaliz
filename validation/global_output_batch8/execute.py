"""One Rasch R reference and, only after bounded continuation PASS, one NEW 2PL point."""
import base64,hashlib,json,subprocess,sys,time,traceback,zlib
from pathlib import Path
import numpy as np,pandas as pd
from mirt.results.fit_result import FitResult
from validation.global_output_batch7.joint_kernel import specification,joint_function,covariance
from validation.global_output_batch8.refinement_kernel import candidate
ROOT=Path(sys.argv[1]);ROOT.mkdir(parents=True,exist_ok=True)
archive=json.loads(Path("validation/mirt_cfa_phase2/EVIDENCE.json").read_text())["files"]
def save(d,f,x):(d/f).write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
def restore(d,name):
 d.mkdir(parents=True,exist_ok=True)
 for f in("data.csv","settings.json","integration.csv","fit/raw_parameters.csv","fit/metadata.json","Python/fit.json"):(d/Path(f).name).write_text(archive[name+"/"+f])
def run(d,name):
 t=time.perf_counter()
 p=subprocess.run(["Rscript","validation/global_output_batch7/reference.R",str(d),name],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=900)
 (d/"R.log").write_text(p.stdout)
 save(d,"EXECUTION.json",dict(total_seconds=time.perf_counter()-t,returncode=p.returncode,new_item_calibrations=0,Monte_Carlo=0))
# All source/protocol is prospectively committed; outputs are durable before comparison.
d=ROOT/"Rasch";restore(d,"Rasch")
raw=json.loads(Path("validation/global_output_batch7/RAW_Rasch.json").read_text())
for f in("Python.json","Python_preflight.json","raw_parameters.csv","metadata.json","settings.json","integration.csv","reference_center_fit.json","fit.json"):
 r=raw["files"][f];b=zlib.decompress(base64.b64decode(r["zlib_base64"]));assert hashlib.sha256(b).hexdigest()==r["sha256"];(d/f).write_bytes(b)
try:run(d,"Rasch")
except Exception:(d/"EXECUTION_ERROR.txt").write_text(traceback.format_exc())
d=ROOT/"2PL";restore(d,"2PL")
try:
 cold=json.loads(Path("validation/global_output_batch7/COLD_2PL_REFUSAL.json").read_text());cfg=json.loads((d/"settings.json").read_text());x=pd.read_csv(d/"data.csv");fit=FitResult.from_dict(cold["fit"])
 out=dict(model="2PL",fit=fit,coded=x,labels=tuple(cfg["category_labels"]),pattern=np.asarray(cfg["pattern"],bool),covariance=np.asarray(fit.latent_covariance),settings=cold["settings"],correlated="full",exploratory=False,syntax=cfg["syntax"])
 refined,diag=candidate(out);save(d,"REFINEMENT.json",diag);save(d,"RAW_EM_FIT.json",cold["fit"]);save(d,"CANDIDATE_FIT.json",refined["fit"].to_dict(include_standard_errors=False))
 if diag["applied"]:
  fit=refined["fit"];S=np.asarray(refined["covariance"]);v=np.asarray(diag["candidate_center"]);p=refined["pattern"];grid=pd.read_csv(d/"integration.csv");nodes=grid[["F1","F2","F3"]].to_numpy();weights=grid.weight.to_numpy()
  model=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model;fun=joint_function(model,"2PL",x.to_numpy(int),p,nodes,weights,v)
  gaps=[]
  for sign in(-1.,1.):
   u=v+sign*1e-4*np.linspace(-1,1,len(v));gaps.append(abs(fun(u)-fun.direct(u)))
  for pair in((0,10),(0,len(v)-3),(len(v)-3,len(v)-2)):
   for sign in(-1.,1.):
    u=v.copy();u[list(pair)]+=sign*1e-4;gaps.append(abs(fun(u)-fun.direct(u)))
  assert max(gaps)<=1e-8
  rec=dict(preflight=True,center=v.tolist(),full_coordinates=len(v),score_per_person=diag["candidate_gradient_per_person"],likelihood_identity=abs(fun(v)-fit.log_likelihood),acceleration_identity=max(gaps),full_probability_identity=fun.pure_error,probability=fun.diagonal_probability.tolist(),covariance=diag["full_covariance"],SE=diag["SE"],condition=diag["condition"],information_stability=diag["information_stability"],seconds=diag["seconds"],new_item_calibrations=0,Monte_Carlo=0)
  save(d,"Python.json",rec);save(d,"reference_center_fit.json",fit.to_dict(include_standard_errors=False))
  sv=pd.read_csv(d/"raw_parameters.csv");L=np.linalg.cholesky(S);L/=np.diag(L)[:,None];etas=L[[1,2,2],[0,0,1]]
  for j,item in enumerate(x):
   q=int(np.flatnonzero(p[j])[0])+1
   sv.loc[(sv.item==item)&(sv.name=="a"+str(q)),"value"]=v[2*j]
   sv.loc[(sv.item==item)&(sv.name=="d"),"value"]=v[2*j+1]
  assert sv.loc[sv.item=="GROUP","name"].tolist()==["eta21","eta31","eta32"];sv.loc[sv.item=="GROUP","value"]=etas;sv.to_csv(d/"raw_parameters.csv",index=False,float_format="%.17g")
  meta=json.loads((d/"metadata.json").read_text());meta.update(logLik=fit.log_likelihood,covariance=S.tolist(),center_origin="Native saved EM endpoint + explicit bounded ML continuation; no independent R calibration");save(d,"metadata.json",meta)
  run(d,"2PL")
 else:save(d,"Python.json",dict(preflight=False,error=diag["termination"],new_item_calibrations=0,Monte_Carlo=0))
except Exception:(d/"EXECUTION_ERROR.txt").write_text(traceback.format_exc())
