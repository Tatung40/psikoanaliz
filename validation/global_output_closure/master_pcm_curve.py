"""New PCM curve linking outputs using only completed form calibrations."""
import json,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[2];OUT=Path("validation-output/master/pcm_curve")
def probabilities(steps,theta):
 v=np.asarray(steps).reshape(8,3);logits=np.arange(4)[None,None,:]*np.asarray(theta)[None,:,None]-np.c_[np.zeros(8),np.cumsum(v,axis=1)][:,None,:]
 return np.exp(logits-logsumexp(logits,axis=2,keepdims=True))
def objective_gradient(value,method,t,w):
 A,B=value[:2];x=value[2:26];y=value[26:];z=(t-B)/A
 p=probabilities(x,z);q=probabilities(y,t);c=np.arange(4);mu=np.sum(p*c,axis=2)
 dz=p*(c-mu[:,:,None]);der=np.stack([dz*(-z/A)[None,:,None],-dz/A],axis=-1);r=p-q
 if method=="HB":
  objective=np.sum(r*r*w[None,:,None])/32
  g=2*np.sum(r[:,:,:,None]*der*w[None,:,None,None],axis=(0,1,2))/32
 else:
  r=np.sum(r*c,axis=(0,2));der=np.sum(der*c[None,None,:,None],axis=(0,2))
  objective=np.sum(w*r*r);g=2*np.sum(w[:,None]*r[:,None]*der,axis=0)
 return float(objective),g
def derivative(value,method,t,w,h):
 scale=np.maximum(abs(value),.1);cols=[]
 for i in range(len(value)):
  e=np.zeros(len(value));e[i]=h*scale[i]
  cols.append((objective_gradient(value+e,method,t,w)[1]-objective_gradient(value-e,method,t,w)[1])/(2*e[i]))
 return np.array(cols).T
def solve(center,V,method,t,w):
 initial=np.r_[1.,np.mean(center[24:]-center[:24])]
 result=minimize(lambda b:objective_gradient(np.r_[b,center],method,t,w),initial,method="BFGS",jac=True,options=dict(gtol=1e-12,maxiter=100))
 value=np.r_[result.x,center];Q,g=objective_gradient(value,method,t,w);G1=derivative(value,method,t,w,.001);G2=derivative(value,method,t,w,.0005);G=(4*G2-G1)/3
 H=(G[:,:2]+G[:,:2].T)/2;e=np.linalg.eigvalsh(H);D=-np.linalg.solve(H,G[:,2:]);C=D@V@D.T
 stable=float(np.max(abs(G1-G2))/max(np.max(abs(G)),1e-300))
 passed=bool(result.x[0]>0 and max(abs(g))<=1e-8 and e[0]>0 and e[-1]/e[0]<=1e8 and stable<=.001 and np.linalg.eigvalsh(C)[0]>0)
 return dict(passed=passed,AB=result.x.tolist(),objective=Q,gradient_max=float(max(abs(g))),condition=float(e[-1]/e[0]),stability=stable,Jacobian=D.tolist(),covariance=C.tolist(),SE=np.sqrt(np.diag(C)).tolist(),optimizer_success=bool(result.success))
if __name__=="__main__":
 OUT.mkdir(parents=True,exist_ok=True);start=time.process_time()
 proof=json.loads((ROOT/"validation/global_output_closure/MASTER_PCM_LINK_EVIDENCE.json").read_text());assert proof["passed"]
 center=np.r_[proof["forms"]["X"]["center"],proof["forms"]["Y"]["center"]];V=np.zeros((48,48));V[:24,:24]=proof["forms"]["X"]["Native_covariance"];V[24:,24:]=proof["forms"]["Y"]["Native_covariance"]
 t,w=np.polynomial.hermite.hermgauss(30);t*=np.sqrt(2);w/=np.sqrt(np.pi)
 result=dict(methods={m:solve(center,V,m,t,w)for m in ("HB","SL")},theta=t.tolist(),weight=w.tolist(),center=center.tolist(),CPU_seconds=time.process_time()-start,itemfits=0,MC=0)
 (OUT/"PYTHON_RAW.json").write_text(json.dumps(result,indent=2));print("MASTER_PCM_CURVE_NATIVE="+json.dumps({k:v for k,v in result.items()if k not in ("center","theta","weight","methods")},default=float))
 assert all(v["passed"]for v in result["methods"].values()),result["methods"]
