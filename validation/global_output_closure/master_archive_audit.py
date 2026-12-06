"""No fitting, scoring, simulation or R. Recompute gates from immutable archives."""
import ast,base64,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/"validation-output/master/archive";OUT.mkdir(parents=True,exist_ok=True);start=time.process_time()
q=ROOT/"q4-archive/validation/evidence/p9_1pl_common_se";manifest=json.loads((q/"raw_manifest.json").read_text());parts=[]
for item in manifest["parts"]:
 b=(q/item["path"]).read_bytes();assert hashlib.sha256(b).hexdigest()==item["sha256"];parts.append(b.decode())
packed=base64.b64decode("".join(parts));assert hashlib.sha256(packed).hexdigest()==manifest["gzip_sha256"]
raw=gzip.decompress(packed);assert hashlib.sha256(raw).hexdigest()==manifest["raw_sha256"]
rows=[json.loads(line)for line in raw.splitlines()];assert len(rows)==4300 and sorted(v["index"]for v in rows)==list(range(4300))
p=json.loads((q/"protocol.json").read_text());saved=json.loads((q/"coverage.json").read_text())
est=np.asarray([v["estimate"]for v in rows]);se=np.asarray([v["se"]for v in rows]);truth=np.r_[p["DGP"]["a_common"],p["DGP"]["b"]]
ok=np.array([v["converged"]for v in rows])[:,None]&np.isfinite(est)&np.isfinite(se)&(se>0)
covered=ok&(est-1.959963984540054*se<=truth)&(truth<=est+1.959963984540054*se)
qcheck={}
for j,name in enumerate(["a_common"]+[f"b{i+1:02d}"for i in range(12)]):
 n=int(ok[:,j].sum());k=int(covered[:,j].sum());rate=k/n;mcse=float(np.std(covered[:,j]-rate*ok[:,j],ddof=1)/np.sqrt(4300)/ok[:,j].mean())
 qcheck[name]=dict(n=n,k=k,coverage=rate,mcse=mcse,bias=float(np.mean(est[:,j]-truth[j])))
 assert n==saved["parameters"][name]["eligible"] and k==saved["parameters"][name]["covered"]
 assert abs(rate-saved["parameters"][name]["coverage"])<1e-12 and mcse<=p["criteria"]["coverage_MCSE_max"]
 assert abs(rate-.95)<=.02 and abs(qcheck[name]["bias"])<=.05 and n>=3600 and n/4300>=.95
# Only item-coordinate estimates/covariances, never person scores, in this archive.
np.savez_compressed(OUT/"Q4_ITEM_CENTERS.npz",estimate=est[:3],covariance=np.asarray([v["independent_covariance"]for v in rows[:3]]))
cdir=ROOT/"validation-output/master/ctt";records=[]
for path in sorted(cdir.rglob("*.jsonl")):records.extend(json.loads(v)for v in path.read_text().splitlines())
assert len(records)==12000 and len({(v["cell"],v["r"])for v in records})==12000
reports=list(cdir.rglob("REPORT_C1.json"));assert len(reports)==1
rep=json.loads(reports[0].read_text());ctt={}
for cell in rep["cells"]:
 rr=[v for v in records if v["cell"]==cell["cell"]];assert sorted(v["r"]for v in rr)==list(range(1000))
 for method,old in cell["results"].items():
  v=np.array([r.get(method,np.nan)if r.get(method)is not None else np.nan for r in rr],float);valid=np.isfinite(v);n=int(valid.sum());mcse=float(v[valid].std(ddof=1)/np.sqrt(n));bias=float(v[valid].mean()-old["estimand"])
  gates=dict(bias=abs(bias)+2.576*mcse<=(.01 if cell["N"]==1000 else .02),mcse=mcse<=.002,refusal=1-n/1000<=(.05 if method.startswith("omega")else .01),R=len(rr)==1000)
  assert all(gates.values())==old["passed"] and all(gates.values())
  ctt[str(cell["cell"])+":"+method]=dict(bias=bias,mcse=mcse,n=n)
report=dict(Q4=dict(records=len(rows),checks=qcheck,original_scope=saved.get("scope"),original_versions=saved.get("versions"),source_compatibility="NOT YET ESTABLISHED; no automatic current-production certificate"),CTT=dict(records=len(records),checks=ctt,source_compatibility="Numerical code and dependency/scope matching required before any inferential promotion"),new_fits=0,new_MC_datasets=0,new_R=0,CPU_seconds=time.process_time()-start)
(OUT/"ARCHIVE_AUDIT.json").write_text(json.dumps(report,indent=2));print("MASTER_ARCHIVE_AUDIT="+json.dumps(report))
