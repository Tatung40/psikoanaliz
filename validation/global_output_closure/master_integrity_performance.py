"""No-fit production-import integrity and bounded current retained-point timing."""
import ast,gzip,hashlib,io,json,os,subprocess,sys,time,tracemalloc
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=Path("validation-output/master/final_audit")
def gt_input(case):
 evidence=json.loads((ROOT/"validation/gtheory_advanced/evidence.json").read_text());prefix="test_independent_r_reml_mappin"+str(case)+"/"
 files={v["path"][len(prefix):]:v["content"]for v in evidence["files"]if v["path"].startswith(prefix)}
 data=pd.read_csv(io.StringIO(files["normalized.csv"]));settings=json.loads(files["settings.json"]);data.score=data.score*settings["score_scale"]+settings["score_center"];settings.update(design="p x (i:r)",columns={f:f for f in ("p","r","i")},score="score")
 return data,pd.read_csv(io.StringIO(files["python_variance.csv"])).set_index("source"),settings
def bench(case):
 start=time.perf_counter();tracemalloc.start()
 from core.generalizability_boundary import retained_point
 from ui.generalizability_view import exports
 data,var,settings=gt_input(case)
 def call():
  result=retained_point(data,var,settings);tables,files,_=exports(result,.8)
  return result,files
 result,files=call();cold=time.perf_counter()-start;peak=tracemalloc.get_traced_memory()[1]/1024**2;tracemalloc.stop()
 times=[]
 for _ in range(5):
  t=time.perf_counter();again,other=call();times.append(time.perf_counter()-t);assert again["g"].equals(result["g"])
 return dict(case=case,N=len(data),cold_seconds=cold,warm_samples=times,warm_median=float(np.median(times)),warm_P95=float(np.quantile(times,.95)),peak_tracemalloc_MiB=peak,itemfits=0,R=0,scope="Retained-point postprocessing and actual CSV/XLSX/PNG/text export; not new REML fitting")
def audit():
 records=[]
 for path in sorted([* (ROOT/"core").rglob("*.py"),* (ROOT/"ui").rglob("*.py"),* (ROOT/"reports").rglob("*.py")]):
  tree=ast.parse(path.read_text())
  for n in ast.walk(tree):
   names=[]
   if isinstance(n,ast.ImportFrom)and n.module and n.module.startswith("validation."):names=[n.module]
   elif isinstance(n,ast.Import):names=[a.name for a in n.names if a.name.startswith("validation.")]
   for module in names:
    base=ROOT/module.replace(".","/");target=base.with_suffix(".py");resolved=[]
    if target.is_file():resolved=[target]
    elif(base/"__init__.py").is_file():resolved=[base/"__init__.py"]
    elif base.is_dir()and isinstance(n,ast.ImportFrom):
     for alias in n.names:
      child=base/(alias.name+".py");init=base/alias.name/"__init__.py"
      if child.is_file():resolved.append(child)
      elif init.is_file():resolved.append(init)
      else:resolved=[];break
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in resolved}
    records.append(dict(production_source=str(path.relative_to(ROOT)),line=n.lineno,validation_import=module,exists=bool(resolved),resolved_files=hashes,sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()if resolved else None,classification="Resolved module or actual namespace-package imported child; dependency preserved, no deletion/relocation"))
 assert all(x["exists"]for x in records),[x for x in records if not x["exists"]]
 return dict(imports=records,public_source_only=True,new_R=0,new_itemfits=0,rule="No dependency deleted or relocated; existence/hash audit is not universal scientific certification")
if __name__=="__main__":
 if len(sys.argv)>1:
  print(json.dumps(bench(int(sys.argv[1]))));raise SystemExit
 OUT.mkdir(parents=True,exist_ok=True);integrity=audit();(OUT/"IMPORT_AUDIT.json").write_text(json.dumps(integrity,indent=2))
 cases={}
 for case in (4,9):
  samples=[]
  for _ in range(3):
   p=subprocess.run([sys.executable,__file__,str(case)],capture_output=True,text=True,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"),timeout=60)
   assert p.returncode==0,p.stderr[-2000:];samples.append(json.loads(p.stdout.splitlines()[-1]))
  cold=[x["cold_seconds"]for x in samples];warm=[t for x in samples for t in x["warm_samples"]]
  cases[str(case)]=dict(N=samples[0]["N"],cold_processes=3,cold_median=float(np.median(cold)),cold_P95=float(np.quantile(cold,.95)),warm_samples=len(warm),warm_median=float(np.median(warm)),warm_P95=float(np.quantile(warm,.95)),peak_tracemalloc_MiB=max(x["peak_tracemalloc_MiB"]for x in samples),new_REML_fits=0)
 report=dict(cases=cases,scope="Current two independently validated boundary-point report paths only; no timing threshold, small sampleP95 descriptive, not platform-wide latency guarantee",old_major_modules="validation/performance/rerun_benchmark.json retained as historical baseline; mandatory operation-count regressions preserve no-refit/session isolation for Rasch/MIRT",cold_calibration_performance="NOT newly benchmarked to avoid unnecessary item refits")
 (OUT/"PERFORMANCE.json").write_text(json.dumps(report,indent=2));print("MASTER_INTEGRITY_PERFORMANCE="+json.dumps(dict(import_count=len(integrity["imports"]),performance=report)))
