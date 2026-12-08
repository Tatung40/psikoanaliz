"""One fixed-point feasible-direction audit; no calibration or data generation."""
import hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit,logsumexp
from mirt.results.fit_result import FitResult
from validation.mega_scientific_closure.univariate_kernel import vector
from core.irt_binary_patterns import _log_probability
ROOT=Path("validation-output/link3pl_kkt");SAFE=ROOT/"item_raw";SAFE.mkdir(parents=True,exist_ok=True)
def write(n,v):(SAFE/n).write_text(json.dumps(v,indent=2,allow_nan=False)+"\n")
paths=list((ROOT/"archive").rglob("X/CONFIG.json"));assert len(paths)==1
D=paths[0].parent;cfg=json.loads((D/"CONFIG.json").read_text());fit=FitResult.from_dict(json.loads((D/"NATIVE_FIT.json").read_text()))
assert cfg["case"]=="3PL"and cfg["estimation"]=="ML"and cfg["design"]=="link"and cfg["form"]=="X"and cfg["N"]==6000 and cfg["J"]==8
assert cfg["settings"]==dict(max_iter=1000,tol=1e-8,n_quadpts=61)and fit.converged and fit.n_parameters==24
x=pd.read_csv(D/"data.csv").to_numpy(float);assert x.shape==(6000,8)and np.isfinite(x).all()and np.isin(x,[0,1]).all()
grid=pd.read_csv(D/"integration.csv");theta=grid.theta.to_numpy();w=grid.weight.to_numpy();assert len(w)==61
v=vector(cfg,fit.model.parameters);J=8;N=6000
pat,freq=np.unique(x.astype(int),axis=0,return_counts=True)
def quantities(t):
 a,b,c=t[:J],t[J:2*J],t[2*J:]
 lp,lq=_log_probability(theta,dict(a=a,b=b,c=c,d=np.ones(J)))
 L=np.zeros((len(pat),len(w)))
 for j in range(J):L+=np.where(pat[:,j,None]==1,lp[:,j][None,:],lq[:,j][None,:])
 z=L+np.log(w);norm=logsumexp(z,axis=1);post=np.exp(z-norm[:,None])
 es=(post*freq[:,None]).T@pat;eo=(post*freq[:,None]).sum(0)[:,None];ef=eo-es
 eta=(theta[:,None]-b)*a;s=expit(eta);sn=expit(-eta);p=np.exp(lp);dp=(1-c)*s*sn;td=theta[:,None]-b
 g=np.r_[np.sum(es*dp*td/p-ef*s*td,axis=0),np.sum(-es*dp*a/p+ef*a*s,axis=0),np.sum(es*sn/p-ef/(1-c),axis=0)]
 return float(freq@norm),g
f0,g=quantities(v);identity=abs(f0-fit.log_likelihood);assert identity<=1e-6
low=np.r_[np.full(J,.1),np.full(J,-6.),np.zeros(J)];high=np.r_[np.full(J,5.),np.full(J,6.),np.full(J,.5)]
assert np.all(v>=low-1e-12)and np.all(v<=high+1e-12)
active=[];free=[]
for i in range(len(v)):
 if v[i]-low[i]<=1e-4:direction=1
 elif high[i]-v[i]<=1e-4:direction=-1
 else:free.append(i);continue
 values=[]
 for h0 in(1e-4,5e-5):
  h=h0*max(1,abs(v[i]));a=v.copy();b=v.copy();a[i]+=direction*h;b[i]+=direction*2*h
  assert low[i]<=a[i]<=high[i]and low[i]<=b[i]<=high[i]
  values.append((-3*f0+4*quantities(a)[0]-quantities(b)[0])/(2*h*N))
 active.append(dict(parameter=i,kind=("a"if i<J else"b"if i<2*J else"c"),item=i%J+1,value=float(v[i]),inward_direction=direction,analytic_inward_score_per_person=float(direction*g[i]/N),feasible_FD_scores_per_person=values,FD_step_gap=float(abs(values[0]-values[1])),analytic_FD_gap=float(max(abs(direction*g[i]/N-q)for q in values))))
assert active,"Expected archived bound prerequisite"
write("SOURCE_MANIFEST.json",dict(archive_run=47803615450,artifact=16050889335,files={n:hashlib.sha256((D/n).read_bytes()).hexdigest()for n in("CONFIG.json","data.csv","integration.csv","NATIVE_FIT.json")},responses_uploaded=False))
write("KKT_RAW.json",dict(N=N,J=J,center=v.tolist(),logLik=f0,likelihood_identity=identity,active_bounds=active,free_score_max_per_person=float(max(abs(g[free])/N))if free else 0.,new_fits=0,new_R=0,new_MC=0))
