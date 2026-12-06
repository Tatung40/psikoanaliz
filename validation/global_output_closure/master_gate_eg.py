"""Evaluate all registered endpoints only AFTER raw archival; never optional stopping."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from scipy.stats import beta
root=Path("validation-output/master/eg/confirmation");m=json.loads((root/"RAW_MANIFEST.json").read_text());start=time.process_time();cells=[];allgates=[]
for c in m["cells"]:
 path=root/c["path"];assert hashlib.sha256(path.read_bytes()).hexdigest()==c["sha256"];z=np.load(path);point=z["point"];se=z["SEE"];truth=z["truth"];R=c["R"]
 assert R==4300 and point.shape==se.shape==(R,21)
 eligible=np.isfinite(point)&np.isfinite(se)&(se>0);error=point-truth;covered=eligible&(abs(error)<=1.959963984540054*se)
 endpoints=[]
 for j in range(21):
  n=int(eligible[:,j].sum());k=int(covered[:,j].sum());rate=k/R;mcse=float(np.std(covered[:,j].astype(float),ddof=1)/np.sqrt(R));refusal=1-n/R
  bias=float(error[eligible[:,j],j].mean())if n else None;bias_mcse=float(error[eligible[:,j],j].std(ddof=1)/np.sqrt(n))if n>1 else None
  sensitivity=[k/R,(k+R-n)/R];gates=dict(coverage=.93<=rate<=.97,precision=mcse<=.004,bias=bias is not None and abs(bias)+2.576*bias_mcse<=.05,refusal=refusal<=.01,failure_sensitivity=sensitivity[0]>=.93 and sensitivity[1]<=.97)
  a=.05/(4*21);cp=[float(beta.ppf(a/2,k,R-k+1))if k else 0.,float(beta.ppf(1-a/2,k+1,R-k))if k<R else 1.]
  rec=dict(score=j,covered=k,eligible=n,total=R,coverage=rate,cluster_MCSE=mcse,bias=bias,bias_MCSE=bias_mcse,refusal=refusal,sensitivity=sensitivity,simultaneous_MC_CP95=cp,gates={k:bool(v)for k,v in gates.items()},passed=bool(all(gates.values())))
  endpoints.append(rec);allgates.append(rec["passed"])
 cells.append(dict(**c,endpoints=endpoints,passed=all(x["passed"]for x in endpoints)))
d=dict(passed=bool(all(allgates)),cells=cells,required_all84_endpoints=True,dataset_pairs=17200,dataset_cluster_unit=True,calibrations=0,bootstrap=0,CPU_seconds=m["CPU_seconds"],gate_CPU_seconds=time.process_time()-start,scope="Only the four preregistered discrete-population profiles and pointwise EG-linear Wald procedure. No simultaneous-scoreband, SG/NEAT/kernel/IRT or unrestricted coverage claim.")
(root/"DECISION.json").write_text(json.dumps(d,indent=2))
print("MASTER_EG_CONFIRMATION="+json.dumps(dict(passed=d["passed"],cells=[dict(cell=x["cell"],passed=x["passed"],max_MCSE=max(v["cluster_MCSE"]for v in x["endpoints"]),failed=[v["score"]for v in x["endpoints"]if not v["passed"]])for x in cells],CPU_seconds=d["CPU_seconds"],gate_CPU=d["gate_CPU_seconds"],dataset_pairs=17200)))
