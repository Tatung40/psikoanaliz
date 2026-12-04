"""Prepare archived centers and native information without fitting; persistent raw outputs."""
import base64,hashlib,json,sys,time,zlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd
from scipy.optimize._numdiff import approx_derivative
from scipy.stats import norm,lognorm
from mirt.estimation.standard_errors import estimate_covariance
from mirt.estimation._shared_step import TiedCoordinates
from mirt.results.fit_result import FitResult
from validation.binary_methods.compare import native
from validation.binary_methods.item_map import evaluate
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(sys.argv[1]);OUT.mkdir(parents=True,exist_ok=True)
def save(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False))
e=json.loads((ROOT/"validation/binary_methods/EVIDENCE.json").read_text())
save(OUT/"configuration.json",dict(protocol_sha256=hashlib.sha256(Path(__file__).with_name("PROTOCOL.json").read_bytes()).hexdigest(),new_calibrations=0,Monte_Carlo=0))
for case in ("1PL_fixed","1PL_common","2PL"):
 d=OUT/case;d.mkdir(exist_ok=True)
 try:
  for n in ("integration.csv",case+"/R_items.csv",case+"/R_values.csv",case+"/R_report.json"):
   (OUT/n).write_text(e["item_map_files"][n])
  source=ROOT/"tests/fixtures/irt_b10"/("data_irt2pl_ok.csv" if case=="2PL" else "data_irt1pl_ok.csv")
  x=pd.read_csv(source);x.to_csv(d/"data.csv",index=False)
  assert hashlib.sha256(source.read_bytes()).hexdigest()==e["item_map_report"]["cases"][case]["data_sha256"]
  p=pd.read_csv(d/"R_items.csv");k=len(p);fixed=case=="1PL_fixed";common=case=="1PL_common"
  assert e["item_map_report"]["cases"][case]["R"]["converged"]
  assert np.all((p.a>.1001)&(p.a<4.9999)&(abs(p.b)<5.9999))
  model=native("1PL" if fixed else "2PL",p.assign(c=0.,d=1.))
  prior={"difficulty":np.full_like(model._parameters["difficulty"],.25)} if fixed else {"discrimination":(((1-np.log(p.a.to_numpy()))/.25-1)/p.a.to_numpy()**2).reshape(model._parameters["discrimination"].shape)}
  tied=TiedCoordinates([("discrimination",np.arange(k))],[list(range(k))])if common else None
  grid=pd.read_csv(OUT/"integration.csv");q=SimpleNamespace(nodes=grid.theta.to_numpy()[:,None])
  cv=estimate_covariance(model,x.to_numpy(int),q,grid.weight.to_numpy(),"oakes",prior_information=prior,tied=tied)
  C=np.asarray(cv.covariance,float)
  v=p.b.to_numpy()if fixed else np.r_[p.a.iloc[0]if common else p.a.to_numpy(),p.b.to_numpy()]
  def objective(v):
   pp=pd.DataFrame(dict(a=np.ones(k)if fixed else np.full(k,v[0])if common else v[:k],b=v if fixed else v[1:]if common else v[k:]))
   lp=norm.logpdf(pp.b,0,2).sum()if fixed else lognorm.logpdf(pp.a,.5).sum()
   return evaluate(x.to_numpy(int),pp,grid.theta.to_numpy(),grid.weight.to_numpy())+lp
  score=float(np.max(abs(approx_derivative(lambda v:np.array([objective(v)]),v,method="3-point")))/len(x))
  keep=np.r_[0,np.arange(k,2*k)]if common else np.arange(len(C));Cr=C[np.ix_(keep,keep)];ev=np.linalg.eigvalsh(Cr)
  assert score<=1e-5 and ev[0]>0 and ev[-1]/ev[0]<=1e8
  save(d/"Python_covariance.json",dict(passed=True,center=(p.b.to_numpy()if fixed else np.r_[p.a,p.b]).tolist(),covariance=C.tolist(),SE=np.sqrt(np.diag(C)).tolist(),score_per_person=score,condition=float(ev[-1]/ev[0]),prior_information={n:a.tolist()for n,a in prior.items()},parameter_count=len(v),probability=model.probability(np.array([-3.,0.,3.])[:,None]).tolist(),data_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
 except Exception as ex:save(d/"Python_covariance.json",dict(passed=False,error=type(ex).__name__+": "+str(ex)))
old=json.loads((ROOT/"validation/evidence/r_polytomous.json").read_text())
case=next(c for c in old["cases"]if c["model"]=="NRM");d=OUT/"NRM";d.mkdir(exist_ok=True)
data=zlib.decompress(base64.b64decode(case["data"]["zlib_base64"]));raw=zlib.decompress(base64.b64decode(case["R_raw"]["zlib_base64"]))
assert hashlib.sha256(data).hexdigest()==case["data"]["sha256"]and hashlib.sha256(raw).hexdigest()==case["R_raw"]["sha256"]
original=json.loads(raw);assert original["converged"]
(d/"data.csv").write_bytes(data);pd.DataFrame({"theta":original["eap"]}).to_csv(d/"scores.csv",index=False)
save(d/"input.json",dict(coef=original["coef"],data_sha256=case["data"]["sha256"],frozen_EAP_source=case["R_raw"]["sha256"],parameters=case["R_parameters"]))
print("PREPARED: archived stationary MAP centers and NRM coefficients; zero calibrations/MC",flush=True)
