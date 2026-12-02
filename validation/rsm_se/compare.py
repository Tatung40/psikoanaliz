"""Single cached-point RSM observed-information comparison; never fits."""
import argparse,base64,hashlib,json,os,subprocess,time,zlib
from pathlib import Path
import numpy as np,pandas as pd
from core import irt_rsm as R
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else str(v))+"\n")
def execute(out):
 out=Path(out);out.mkdir(parents=True,exist_ok=False);began=time.monotonic()
 src=json.loads((ROOT/"validation/evidence/r_rsm.json").read_text())
 case=next(c for c in src["cases"] if c["case"]=="irt_027")
 raw=zlib.decompress(base64.b64decode(case["data"]["zlib_base64"]))
 assert hashlib.sha256(raw).hexdigest()==case["data"]["sha256"]
 (out/"data.csv").write_bytes(raw);data=pd.read_csv(out/"data.csv");prep=R.prepare(data)
 steps=np.asarray(case["python_steps"]);delta=steps.mean(1);tau=steps[0]-delta[0];sigma=case["python_sd"]
 np.testing.assert_allclose(steps,R.rsm_steps(delta,tau),atol=1e-12,rtol=0)
 spec=R._Spec("RSM",data.shape[1],prep["C"],"rasch")
 v=np.r_[delta,tau[:-1],np.log(sigma)]
 x,obs=prep["x"],prep["obs"];n=len(x);z,lw=R._nodes(61)
 oh=((np.arange(prep["C"])[None,None,:]==x[:,:,None])&obs[:,:,None]).astype(float)
 ge=np.stack([((x>=s)&obs).sum(0) for s in range(1,prep["C"])],1).astype(float)
 args=(oh,obs.astype(float),ge,np.where(obs,x,0).sum(1).astype(float),z,lw,n)
 objective,g=R._negloglik(v,spec,*args);H=R._observed_information(v,args,spec)
 assert np.linalg.eigvalsh(H).min()>0
 V=np.linalg.inv(H);L=np.zeros((spec.k+prep["C"],spec.size))
 L[:spec.k,:spec.k]=np.eye(spec.k)
 for j in range(spec.n_tau):L[spec.k+j,spec.k+j]=1
 L[spec.k+spec.n_tau,spec.k:spec.k+spec.n_tau]=-1
 L[-1,-1]=sigma
 C=L@V@L.T;se=np.sqrt(np.diag(C))
 dump(out/"point.json",dict(delta=delta,tau=tau,sigma=sigma))
 f=dict(x=x,obs=obs,steps=steps,sd=sigma,C=prep["C"])
 theta,person_se=R.wle(f)
 pd.DataFrame(dict(theta=theta,model_information_SE=person_se)).to_csv(out/"Python_persons.csv",index=False,float_format="%.17g")
 pd.DataFrame(C).to_csv(out/"Python_covariance.csv",index=False,float_format="%.17g")
 with (out/"R_stdout.log").open("w") as so,(out/"R_stderr.log").open("w") as er:
  result=subprocess.run(["Rscript",str(HERE/"reference.R"),str(out)],stdout=so,stderr=er,timeout=300)
 assert result.returncode==0,"R failed: "+(out/"R_stderr.log").read_text()[-2000:]
 rr=json.loads((out/"R_report.json").read_text());RC=pd.read_csv(out/"R_covariance.csv").to_numpy()
 rse=np.sqrt(np.diag(RC));standardized=(C-RC)/np.outer(rse,rse)
 rP=np.asarray(rr["probability"]);p=np.exp(R.category_log_probs(np.array([-2.,0.,2.]),steps)).transpose(1,0,2)
 wp=pd.read_csv(out/"R_WLE_expected.csv").to_numpy();wd=pd.read_csv(out/"R_WLE_default.csv").to_numpy()
 checks=dict(item_SE=bool(np.all(np.abs(se-rse)<=1e-5+.001*np.abs(rse))),
  covariance=bool(np.max(abs(standardized))<=.005),probability=bool(np.max(abs(p-rP))<=1e-10),
  logLik=bool(abs(-objective*n-rr["logLik"])<=.001),cached_score=bool(np.max(abs(g))<=1e-6),
  WLE=bool(np.max(abs(theta-wp[:,0]))<=.001),
  WLE_model_information_SE=bool(np.all(abs(person_se-wp[:,1])<=1e-5+.001*abs(wp[:,1]))))
 report=dict(status="PASS / SCOPED NUMERICAL ONLY" if all(checks.values()) else "PARTIAL / FAILED OUTPUTS NOT CERTIFIED",
 checks=checks,N=n,J=spec.k,C=prep["C"],item_SE_max_absolute=float(max(abs(se-rse))),
 item_SE_max_relative=float(max(abs(se-rse)/rse)),standardized_covariance_max=float(np.max(abs(standardized))),
 WLE_max_absolute=float(max(abs(theta-wp[:,0]))),WLE_SE_max_absolute=float(max(abs(person_se-wp[:,1]))),
 default_WLE_SE="NOT COMPARABLE: weighted-objective Hessian versus local expected information",
 default_WLE_SE_difference_descriptive=float(max(abs(person_se-wd[:,1]))),
 probability_max=float(np.max(abs(p-rP))),logLik_difference=float(abs(-objective*n-rr["logLik"])),
 normalized_score=float(max(abs(g))),info_min_eigenvalue=float(np.linalg.eigvalsh(H).min()),
 Python_SE=se,R_SE=rse,R=rr,calibrations=0,Monte_Carlo=0,
 protocol_sha256=digest(HERE/"PROTOCOL.md"),data_sha256=case["data"]["sha256"],
 original_evidence_sha256=digest(ROOT/"validation/evidence/r_rsm.json"),
 head=os.environ.get("GITHUB_SHA"),run=os.environ.get("GITHUB_RUN_ID"),seconds=time.monotonic()-began)
 dump(out/"REPORT.json",report)
 files={str(p.relative_to(out)):p.read_text() for p in sorted(out.rglob("*")) if p.is_file() and p.suffix in (".json",".csv",".log")}
 archive=dict(report=report,files=files,sha256={k:hashlib.sha256(s.encode()).hexdigest() for k,s in files.items()})
 dump(out/"EVIDENCE.json",archive);print("RSM_SE_REPORT="+json.dumps(report,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v,allow_nan=False))
 return 0
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--execute",required=True)
 raise SystemExit(execute(p.parse_args().execute))
