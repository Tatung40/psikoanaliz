"""One prospective additional MAP calibration pair/profile; no other models."""
import hashlib,json,subprocess,sys,time,traceback,inspect
from pathlib import Path
import numpy as np,pandas as pd,mirt
from scipy.special import roots_hermite,logsumexp
from scipy.optimize._numdiff import approx_derivative
from scipy.stats import norm,lognorm
from importlib.metadata import version
from core.irt_binary_item_map import fit_binary_item_map
from validation.binary_methods.compare import native
ROOT=Path(__file__).resolve().parents[2]
def evaluate(x,p,theta,weights):
 z=theta[:,None]*p.a.to_numpy()[None,:]-p.a.to_numpy()[None,:]*p.b.to_numpy()[None,:]
 lp=-np.logaddexp(0,-z);lq=-np.logaddexp(0,z)
 patterns,counts=np.unique(x,axis=0,return_counts=True)
 return float(counts@logsumexp(patterns@lp.T+(1-patterns)@lq.T+np.log(weights),axis=1))
def run(out,cached_reference=None):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 if cached_reference:
  import shutil
  shutil.copytree(cached_reference,out,dirs_exist_ok=True)
  for old in out.glob("*/Python_items.csv"):old.rename(old.with_name("Python_items_attempt1.csv"))
 q,w=roots_hermite(61);theta=q*np.sqrt(2);weights=w/np.sqrt(np.pi)
 pd.DataFrame(dict(theta=theta,weight=weights)).to_csv(out/"integration.csv",index=False)
 manifest=[];report=dict(protocol_sha256=hashlib.sha256(Path(__file__).with_name("ITEM_MAP_PROTOCOL.json").read_bytes()).hexdigest(),versions={p:version(p)for p in("mirt","numpy","scipy","pandas")},cases={},MC=0)
 for case in ("1PL_fixed","1PL_common","2PL"):
  path=ROOT/"tests/fixtures/irt_b10"/("data_irt2pl_ok.csv" if case=="2PL" else "data_irt1pl_ok.csv");x=pd.read_csv(path)
  folder=out/case;folder.mkdir(exist_ok=True);x.to_csv(folder/"data.csv",index=False);manifest.append(dict(id=case))
  rec=dict(data_sha256=hashlib.sha256(path.read_bytes()).hexdigest());report["cases"][case]=rec
  try:
   t=time.perf_counter();fit=fit_binary_item_map(x,model="2PL" if case=="2PL" else "1PL",common_discrimination=case=="1PL_common",n_quadpts=61,max_iter=1000,tol=1e-8)
   coef=fit.fit.coef();p=pd.DataFrame(dict(a=coef.discrimination,b=coef.difficulty));p.to_csv(folder/"Python_items.csv",index=False)
   rec["Python"]=dict(executed=True,converged=bool(fit.fit.converged),logLik=float(fit.fit.log_likelihood),logPosterior=getattr(fit.fit,"log_posterior",None),seconds=time.perf_counter()-t)
  except Exception as e:rec["Python"]=dict(executed=False,error=str(e));(folder/"Python_error.txt").write_text(traceback.format_exc())
 (out/"map_manifest.json").write_text(json.dumps(manifest))
 (out/"Python_checkpoint.json").write_text(json.dumps(report,indent=2))
 if True:
  c=subprocess.run(["Rscript",str(Path(__file__).with_name("item_map.R")),str(out.resolve())],capture_output=True,text=True,timeout=300)
  (out/"R_stdout.txt").write_text(c.stdout);(out/"R_stderr.txt").write_text(c.stderr)
  if c.returncode:raise RuntimeError("R item MAP batch failed; original logs retained")
 analyze(out,report)

def analyze(out,report):
 grid=pd.read_csv(out/"integration.csv");theta=grid.theta.to_numpy();weights=grid.weight.to_numpy()
 for case in report["cases"]:
  folder=out/case;rec=report["cases"][case];rec["R"]=json.loads((folder/"R_report.json").read_text())
  if not rec["Python"]["executed"] or not rec["R"]["executed"]:rec["status"]="BLOCKED";continue
  x=pd.read_csv(folder/"data.csv").to_numpy(int);py=pd.read_csv(folder/"Python_items.csv");r=pd.read_csv(folder/"R_items.csv")
  fixed=case=="1PL_fixed"
  def prior(p):return float(norm.logpdf(p.b,0,2).sum() if fixed else lognorm.logpdf(p.a,.5,scale=1).sum())
  pl=evaluate(x,py,theta,weights);rl=evaluate(x,r,theta,weights)
  pp,rp=prior(py),prior(r);rec["common_objective"]=dict(Python_logLik=pl,R_logLik=rl,Python_logPrior=pp,R_logPrior=rp,Python_logPosterior=pl+pp,R_logPosterior=rl+rp)
  grid=np.linspace(-4,4,81)[:,None]
  objs=[]
  for p in (py,r):
   obj=native("1PL" if fixed else "2PL",p.assign(c=0.,d=1.));sc=mirt.fscores(obj,x,method="EAP",n_quadpts=241)
   objs.append((obj.probability(grid),np.column_stack([obj.information(grid,item_idx=j)for j in range(len(p))]),np.asarray(sc.theta),np.asarray(sc.standard_error)))
  rec["max_diff"]=dict(a=float(max(abs(py.a-r.a))),b=float(max(abs(py.b-r.b))),logLik=abs(pl-rl),logPosterior=abs(pl+pp-rl-rp),native_R_prior=abs(rp-float(rec["R"]["logPrior"])),native_python_objective=abs(pl+pp-float(rec["Python"]["logPosterior"])))
  for idx,key in enumerate(("probability","information","EAP","posterior_SD")):rec["max_diff"][key]=float(np.max(abs(objs[0][idx]-objs[1][idx])))
  # Same free-coordinate objective, both estimates: derivative per respondent.
  rec["normalized_score"]={}
  for engine,p in (("Python",py),("R",r)):
   k=len(p);common=case=="1PL_common"
   v=p.b.to_numpy() if fixed else np.r_[p.a.iloc[0] if common else p.a.to_numpy(),p.b.to_numpy()]
   def unpack(v):
    return pd.DataFrame(dict(a=np.ones(k)if fixed else np.full(k,v[0])if common else v[:k],b=v if fixed else v[1:]if common else v[k:]))
   def f(v):
    p=unpack(v);return evaluate(x,p,theta,weights)+prior(p)
   grad=approx_derivative(lambda v:np.array([f(v)]),v,method="3-point").ravel()/len(x)
   rec["normalized_score"][engine]=float(max(abs(grad)))
  d=rec["max_diff"];rec["gates"]=dict(converged=bool(rec["Python"]["converged"]and rec["R"]["converged"]),parameters=max(d["a"],d["b"])<=.001,objective=max(d["logLik"],d["logPosterior"])<=.001,prior_identity=max(d["native_R_prior"],d["native_python_objective"])<=1e-6,probability=d["probability"]<=1e-4,information=d["information"]<=.001,EAP=d["EAP"]<=.001,posterior_SD=d["posterior_SD"]<=.001,stationarity=max(rec["normalized_score"].values())<=1e-5,feasible=bool(np.all((py.a>=.1)&(py.a<=5)&(abs(py.b)<=6))and np.all((r.a>=.1-1e-10)&(r.a<=5+1e-10)&(abs(r.b)<=6+1e-10))))
  rec["status"]="PASS_NUMERICAL_ONLY"if all(rec["gates"].values())else"FAIL"
 report["scope"]="Numerical fixed design only; no item uncertainty, MAP classical AIC/BIC or Wilks certification"
 (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
 print("ITEM_MAP_REPORT="+json.dumps(report))
 archive={str(p.relative_to(out)):p.read_text()for p in out.rglob("*")if p.is_file()and p.suffix in(".json",".csv",".txt")and p.name!="data.csv"}
 print("ITEM_MAP_ARCHIVE="+json.dumps(archive))
if __name__=="__main__":run(sys.argv[1],sys.argv[2]if len(sys.argv)>2 else None)
