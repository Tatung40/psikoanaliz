"""One zero-calibration full item-covariance batch at archived stationary R centers."""
import base64,hashlib,json,subprocess,tempfile,time,zlib,sys,copy,importlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import logsumexp
from mirt.results.fit_result import FitResult
from mirt.estimation.standard_errors import estimate_covariance
ROOT=Path(__file__).resolve().parents[2]
def likelihood(model,x,nodes,mass):
 p=model.probability(nodes[:,None])
 if not np.isfinite(p).all()or np.any(p<=0):raise ValueError("Nonfinite/zero native probability; no clipping")
 ll=np.zeros((len(x),len(nodes)))
 for j in range(x.shape[1]):ll+=np.log(p[:,j,:][:,x[:,j]]).T
 return float(logsumexp(ll+np.log(mass),axis=1).sum())
def run():
 start=time.perf_counter();old=json.loads((ROOT/"validation/evidence/r_polytomous.json").read_text())
 report=dict(protocol_commit="a8c7e0d721906f41341f5117666a0fbe14acb2d2",item_calibrations=0,Monte_Carlo=0,models={},reference="Actual R mirt1.48 Richardson and native mirt1.2.0 observed Louis/Oakes; no reestimation")
 with tempfile.TemporaryDirectory()as tmp:
  root=Path(tmp);ready={}
  for case in old["cases"]:
   name=case["model"];target=root/name;target.mkdir()
   try:
    assert case["R_converged"]and case["Python_converged"]
    data=zlib.decompress(base64.b64decode(case["data"]["zlib_base64"]))
    assert hashlib.sha256(data).hexdigest()==case["data"]["sha256"]
    raw=zlib.decompress(base64.b64decode(case["R_raw"]["zlib_base64"]))
    assert hashlib.sha256(raw).hexdigest()==case["R_raw"]["sha256"]
    original=json.loads(raw);assert original["converged"]and original["mirt"]=="1.48"
    (target/"data.csv").write_bytes(data);x=pd.read_csv(target/"data.csv").to_numpy(int)
    assert x.shape==(300,8)and set(np.unique(x))==set(range(4))
    params=case["R_parameters"];masks={}
    for key,value in params.items():
     ar=np.asarray(value,float);mask=np.ones(ar.shape,bool)
     if name=="PCM"and key=="discrimination":mask[:]=False
     if name=="NRM":mask[:,0]=False;assert np.max(abs(ar[:,0]))==0
     if key=="discrimination"and name!="PCM":assert np.min(ar)>.1+1e-4 and np.max(ar)<5-1e-4
     if key in("thresholds","steps"):assert np.max(abs(ar))<6-1e-4
     masks[key]=mask.tolist()
    payload=dict(model=dict(name=name,n_items=8,n_factors=1,item_names=list(pd.read_csv(target/"data.csv").columns),n_categories=[4]*8,free_parameter_masks=masks),
      parameters=params,log_likelihood=float(original["loglik"]),aic=0,bic=0,n_parameters=int(original["nest"]),n_observations=300,converged=False,n_iterations=0)
    model=FitResult.from_dict(payload).model
    module=importlib.import_module(estimate_covariance.__module__)
    vec,layouts=module._flatten_parameters(model)
    vec=np.asarray(vec,float)
    assert len(vec)==int(original["nest"])
    grid=np.linspace(-6,6,101);mass=np.exp(-grid*grid/2);mass/=mass.sum()
    def at(v):
     changed={k:np.asarray(a,float).copy()for k,a in params.items()};offset=0
     for key,layout in layouts.items():
      ar=changed[key];idx=layout.free_indices;n=int(np.count_nonzero(idx))if np.asarray(idx).dtype==bool else len(idx)
      ar.ravel()[idx]=v[offset:offset+n];offset+=n
     assert offset==len(v)
     pp=dict(payload,parameters={k:a.tolist()for k,a in changed.items()})
     return FitResult.from_dict(pp).model
    gradients=[]
    for h0 in(1e-4,5e-5):
     g=[]
     for j in range(len(vec)):
      h=h0*max(1,abs(vec[j]));up=vec.copy();dn=vec.copy();up[j]+=h;dn[j]-=h
      g.append((likelihood(at(up),x,grid,mass)-likelihood(at(dn),x,grid,mass))/(2*h*len(x)))
     gradients.append(np.asarray(g))
    score=max(float(np.max(abs(g)))for g in gradients)
    if score>1e-5:raise ValueError("Archived point not stationary on matched objective; score/person="+str(score))
    # Actual native joint covariance API; density is fixed by the registered model.
    cv=estimate_covariance(model,x,SimpleNamespace(nodes=grid[:,None]),mass,"oakes")
    C=np.asarray(cv.covariance,float);assert C.shape==(len(vec),len(vec))and np.isfinite(C).all()
    eig=np.linalg.eigvalsh(C);assert eig[0]>0 and eig[-1]/eig[0]<=1e8
    z,w=hermegauss(61);w/=w.sum()
    C61=np.asarray(estimate_covariance(model,x,SimpleNamespace(nodes=z[:,None]),w,"oakes").covariance,float)
    s=np.sqrt(np.diag(C));s61=np.sqrt(np.diag(C61))
    sensitivity=float(np.max(abs(C61-C)/(s[:,None]*s[None,:])))
    assert sensitivity<=1e-3 and np.all(abs(s61-s)<=1e-5+.001*s)
    (target/"input.json").write_text(json.dumps(dict(coef=original["coef"])))
    ready[name]=(x,model,vec,C,C61,score,sensitivity)
    report["models"][name]=dict(native_preflight=True,free_coordinates=len(vec),score_per_person=score,GH61_standardized_covariance_sensitivity=sensitivity)
   except Exception as e:report["models"][name]=dict(passed=False,stage="native center/information preflight",error=type(e).__name__+": "+str(e)[:1000])
  if ready:
   ref=subprocess.run(["Rscript",str(Path(__file__).with_name("item_covariance_reference.R")),str(root)],capture_output=True,text=True,timeout=240)
   if ref.returncode:report["R_batch_error"]=ref.stderr[-2000:]
  for name,(x,model,vec,C,C61,score,sensitivity)in ready.items():
   try:
    r=json.loads((root/name/"R_covariance.json").read_text());assert r["passed_preflight"],r
    RC=np.asarray(r["covariance"],float);center=np.asarray(r["center"],float)
    assert center.shape==vec.shape and RC.shape==C.shape
    centererror=float(np.max(abs(center-vec)));assert centererror<=1e-12
    p=np.asarray(r["probability"],float).transpose(1,0,2)
    probability=float(np.max(abs(p-model.probability(np.array([-3.,0.,3.])[:,None]))))
    rs=np.sqrt(np.diag(RC));s=np.sqrt(np.diag(C));s61=np.sqrt(np.diag(C61))
    delta=float(np.max(abs(C-RC)/(rs[:,None]*rs[None,:])));delta61=float(np.max(abs(C61-RC)/(rs[:,None]*rs[None,:])))
    error=float(np.max(abs(s-rs)));error61=float(np.max(abs(s61-rs)))
    gates=dict(center=centererror<=1e-12,probability=probability<=1e-10,covariance=delta<=1e-3,
     SE=bool(np.all(abs(s-rs)<=1e-5+.001*rs)),GH61_covariance=delta61<=1e-3,GH61_SE=bool(np.all(abs(s61-rs)<=1e-5+.001*rs)))
    report["models"][name].update(passed=all(gates.values()),gates=gates,standardized_covariance_max=delta,GH61_covariance_max=delta61,
      SE_max=error,GH61_SE_max=error61,probability_max=probability,R=r,native_covariance=C.tolist(),native_GH61_covariance=C61.tolist())
   except Exception as e:report["models"][name].update(passed=False,stage="independent R information",error=type(e).__name__+": "+str(e)[:1500])
 report.update(passed=all(c.get("passed",False)for c in report["models"].values()),seconds=time.perf_counter()-start)
 return report
if __name__=="__main__":
 try:r=run()
 except Exception as e:r=dict(passed=False,error=type(e).__name__+": "+str(e)[:1500],item_calibrations=0,Monte_Carlo=0)
 print("B3_ITEM_COVARIANCE="+json.dumps(r,allow_nan=False))
