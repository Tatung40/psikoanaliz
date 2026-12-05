"""Only saved fitted points and saved successful native Hessians. No recalibration."""
import concurrent.futures,hashlib,io,json,os,subprocess,time,traceback
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path("validation-output/mega/expansion");DEADLINE=1796491584.
def restore_data(profile):
 name,Q=profile.split("_");Q=int(Q);d=ROOT/profile/name
 archive=json.loads(Path("validation/mirt_cfa_phase"+("1"if Q==2 else"2")+"/EVIDENCE.json").read_text())["files"];x=pd.read_csv(io.StringIO(archive[name+"/data.csv"]));rec=json.loads((d/"MASK.json").read_text());mask=np.asarray(rec["mask"],bool)
 x=x.astype(float).mask(mask);x.to_csv(d/"data.csv",index=False);assert hashlib.sha256((d/"data.csv").read_bytes()).hexdigest()==rec["data_sha256"]
 return d,name,Q
def recover(profile):
 result=dict(profile=profile,new_calibrations=0,new_native_Hessians=0,passed=False)
 try:
  d,name,Q=restore_data(profile);p=json.loads((d/"Python.json").read_text());assert p["preflight"],"Saved native observed-information gate failed"
  for file in("R_INFORMATION.json","COMPARISON.json","EXECUTION.json"):
   f=d/file
   if f.is_file()and not(d/("ORIGINAL_READER_FAILURE_"+file)).exists():(d/("ORIGINAL_READER_FAILURE_"+file)).write_bytes(f.read_bytes())
  remaining=min(300,DEADLINE-time.time());assert remaining>0
  # This actually identifies the failing CSV type before any model/derivative evaluation.
  ref="validation/mega_scientific_closure/masked_reference.R"if Q==2 else"validation/mega_scientific_closure/masked_3d_reference.R";args=[str(d.parent),name]if Q==2 else[str(d),name]
  started=time.perf_counter()
  with(d/"R_READER_RECOVERY.log").open("w")as log:subprocess.run(["Rscript",ref,*args],stdout=log,stderr=subprocess.STDOUT,timeout=remaining,check=True)
  e=json.loads((d/"EXECUTION.json").read_text());e["reader_recovery"]=dict(source_run=47538217884,new_calibrations=0,new_native_Hessians=0,seconds=time.perf_counter()-started);(d/"EXECUTION.json").write_text(json.dumps(e,indent=2)+"\n");result.update(reference_completed=True,seconds=time.perf_counter()-started)
 except Exception:result["error"]=traceback.format_exc()
 return result
with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:r=list(pool.map(recover,["Rasch_2","PCM_2","GPCM_2","GRM_2","Rasch_3","2PL_3"]))
(ROOT/"READER_RECOVERY.json").write_text(json.dumps(r,indent=2)+"\n");print("MEGA_READER_RECOVERY="+json.dumps(r))
