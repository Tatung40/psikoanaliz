"""Recover existing raw artifacts and cached comparisons. ZERO calculations/fits/R."""
import base64,hashlib,json,sys,zlib
from pathlib import Path
root=Path(sys.argv[1]);out=Path("validation/global_output_batch6");names=("PCM","GPCM","GRM","NRM")
artifacts=dict(PCM=15878557753,GPCM=15878359894,GRM=15880146315,NRM=15878534176)
cases={}
for p in (root/"comparisons").rglob("COMPARISON.json"):
 d=json.loads(p.read_text());cases[d["model"]]=d
assert set(cases)==set(names)and all(d["passed"]for d in cases.values())
allowed={"Python.json","R_INFORMATION.json","R_RAW_HESSIANS.json","R_RAW_COVARIANCE.json","R_CENTER_DIAGNOSTICS.json","R_STABILITY.json","VERSIONS.json","EXECUTION.json","settings.json","raw_parameters.csv","metadata.json","reference_center_fit.json","integration.csv","native_stdout.txt","native_stderr.txt","R_stdout.txt","R_stderr.txt","execution_error.txt","Python_error.txt"}
summary={}
files={}
for name in names:
 matches=[p for p in (root/"raw").iterdir()if p.is_dir()and("batch6-"+name+"-raw-")in p.name];assert len(matches)==1
 raw={}
 for p in sorted(matches[0].rglob("*")):
  if p.is_file()and p.name in allowed:
   b=p.read_bytes();raw[p.name]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),zlib_base64=base64.b64encode(zlib.compress(b,9)).decode())
 assert {"Python.json","R_INFORMATION.json","EXECUTION.json","VERSIONS.json"}<=set(raw)
 payload=dict(schema=1,model=name,source_run=47402027562,artifact=artifacts[name],contents="Item parameters/quadrature probabilities/joint matrices/config/diagnostics ONLY; no response matrices or person scores",files=raw)
 dest="RAW_"+name+".json";text=json.dumps(payload,separators=(",",":"));(out/dest).write_text(text+"\n");files[str(out/dest)]=text+"\n"
 d=cases[name]
 for key in("Python","R"):
  for field in("probability","information","covariance"):d[key].pop(field,None)
 summary[name]=d
e=dict(schema=1,protocol_commit="45bef7bb4b513ca0981b054be2d36616bdf82446",source_head="29bf2ccbe37368c1574bf99e945bb1989db67f08",run=47402027562,new_item_calibrations=0,Monte_Carlo=0,inferential_certificates_added=0,raw_uploaded_before_parsing=True,raw_artifacts=artifacts,comparison_artifact=15878708946,models=summary)
manifest=dict(schema=1,source_run=47402027562,files={n:"RAW_"+n+".json"for n in names},private_person_data=False,response_rows_included=False)
for filename,obj in(("EVIDENCE.json",e),("RAW_REFERENCE_ARCHIVE.json",manifest)):
 text=json.dumps(obj,indent=2)+"\n";(out/filename).write_text(text);files[str(out/filename)]=text
for path,text in files.items():print("B6_RECOVERED_FILE="+json.dumps(dict(path=path,content=text)))
print("B6_RECOVERY_SUMMARY="+json.dumps({n:{k:d[k]for k in("passed","SE_max","standardized_covariance_max","probability_max","execution")}for n,d in summary.items()}))
