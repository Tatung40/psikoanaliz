"""Saved full-joint calibration reused; conditional scores only, no item fit."""
import json,resource,subprocess,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logsumexp
from core.mfrm_native_person_kernel import warm
def main(root,phase):
 d=Path(root)
 def save(n,v):(d/n).write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda a:a.tolist()if hasattr(a,"tolist")else bool(a))+"\n")
 if phase=="R":
  before=resource.getrusage(resource.RUSAGE_CHILDREN);t=time.perf_counter()
  def cap():resource.setrlimit(resource.RLIMIT_CPU,(30,31))
  with(d/"R_PERSON.log").open("w")as log:p=subprocess.run(["Rscript","validation/global_output_closure/third_mfrm_scoring_reference.R",str(d)],stdout=log,stderr=subprocess.STDOUT,timeout=60,preexec_fn=cap)
  after=resource.getrusage(resource.RUSAGE_CHILDREN);z=dict(returncode=p.returncode,CPU_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,wall_seconds=time.perf_counter()-t)
  save("R_PERSON_EXECUTION.json",z);print("THIRD_MFRM_PERSON_EXECUTION="+json.dumps(z),flush=True)
 else:
  resource.setrlimit(resource.RLIMIT_CPU,(15,16));t=time.process_time()
  x=pd.read_csv(d/"data.csv",header=None).to_numpy();X=np.loadtxt(d/"design.csv",delimiter=",")
  p=json.loads((d/"NATIVE_RAW.json").read_text());v=np.array(p["center"]);D=X.shape[1];eta=X@v[:D];tau=np.r_[v[D:D+2],-v[D:D+2].sum()]
  nodes=np.linspace(-6,6,61);variance=np.exp(v[-1]);lp=(nodes[:,None,None]-eta[None,:,None])*np.arange(4)-np.r_[0,np.cumsum(tau)];lp-=logsumexp(lp,axis=2,keepdims=True)
  obs=np.isfinite(x);y=np.where(obs,x,0).astype(int);logs=np.zeros((len(x),61))
  for j in range(x.shape[1]):logs+=lp[:,j,y[:,j]].T*obs[:,j,None]
  z=logs-.5*(nodes-v[-2])**2/variance;post=np.exp(z-logsumexp(z,axis=1)[:,None]);m=post@nodes;sd=np.sqrt(post@(nodes*nodes)-m*m)
  masks=obs@(2**np.arange(x.shape[1]));wr={int(mask):warm(eta,tau,int(mask))for mask in set(masks)}
  totals=np.nansum(x,axis=1).astype(int);wle=np.array([wr[int(mask)]["theta"][total]for mask,total in zip(masks,totals)]);se=np.array([wr[int(mask)]["SE"][total]for mask,total in zip(masks,totals)])
  save("NATIVE_PERSON_RAW.json",dict(EAP=m,SD=sd,WLE=wle,SE=se,CPU_seconds=time.process_time()-t,new_item_calibrations=0))
  r=json.loads((d/"R_PERSON_RAW.json").read_text())if(d/"R_PERSON_RAW.json").exists()else{}
  diffs={k:float(np.max(abs(a-np.array(r[k]))))for k,a in(("EAP",m),("SD",sd),("WLE",wle),("SE",se))}if "EAP"in r else{}
  gates={k:bool(diffs[k]<=({"EAP":1e-6,"SD":1e-6,"WLE":1e-4,"SE":1e-4}[k]))for k in diffs}
  out=dict(passed=bool(gates and all(gates.values())),gates=gates,max_differences=diffs,N=len(x),masks=len(wr),Native_CPU_seconds=time.process_time()-t,
   maximum_original_coordinate_Warm_score=float(max(max(abs(q["score"]))for q in wr.values())),new_item_calibrations=0,scope="Conditional posterior at fitted items/distribution and Warm expected-Fisher SE; no sampling coverage/p")
  save("PERSON_COMPARISON.json",out);print("THIRD_MFRM_PERSON_COMPARISON="+json.dumps(out),flush=True)
if __name__=="__main__":main(sys.argv[1],sys.argv[2])
