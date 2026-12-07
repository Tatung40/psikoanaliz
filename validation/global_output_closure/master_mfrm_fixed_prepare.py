"""Actual archived MML coefficients; no calibration, no resampling."""
import json,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logsumexp
from validation.global_output_batch5.joint_kernel import hessian
from core import mfrm as M
root=Path("validation-output/master/mfrm_fixed");root.mkdir(parents=True,exist_ok=True);start=time.process_time()
ref=pd.read_csv("validation/mfrm/reference.csv");ref=ref[(ref.fixture=="four_facet")&(ref.engine=="mfrmr")]
raw=pd.read_csv("examples/mfrm/four_facet.csv");d,report=M.prepare(raw,"person_id","item_id","rater_id","score",extra=("task_id",))
d.to_csv(root/"canonical.csv",index=False);contexts=d[["item","rater","facet1"]].drop_duplicates().sort_values(["item","rater","facet1"]).reset_index(drop=True);contexts.to_csv(root/"contexts.csv",index=False)
key=lambda z:z.astype(str).agg("|".join,axis=1)
lookup={k:i for i,k in enumerate(key(contexts))};tmp=d.assign(context=key(d[["item","rater","facet1"]]).map(lookup))
assert tmp.context.notna().all(),"Context-key mapping must not depend on person or response values"
y=tmp.pivot(index="person",columns="context",values="score").reindex(columns=range(24)).to_numpy()
assert y.shape==(250,24)and np.isfinite(y).all()
pd.DataFrame(y,columns=["C%02d"%i for i in range(24)]).to_csv(root/"wide.csv",index=False)
parameters={};levels={}
for canonical,old in(("item","item_id"),("rater","rater_id"),("facet1","task_id")):
 r=ref[(ref.kind=="element")&(ref.facet==old)&(ref.key=="Estimate")];parameters[canonical]=dict(zip(r.level,r.value));levels[canonical]=sorted(parameters[canonical])
parameters["tau"]=ref[ref.kind=="step"].sort_values("level").value.to_numpy()
mean=float(ref[(ref.kind=="model")&(ref.key=="mean")].value.iloc[0]);var=float(ref[(ref.kind=="model")&(ref.key=="variance")].value.iloc[0])
assert all(abs(sum(parameters[k].values()))<=1e-12 for k in levels)and abs(sum(parameters["tau"]))<=1e-12
v=np.r_[*[list(parameters[k][lv]for lv in levels[k][:-1])for k in levels],parameters["tau"][:-1],mean,np.log(var)]
z,w=np.polynomial.hermite.hermgauss(61);z*=np.sqrt(2);w/=np.sqrt(np.pi)
pd.DataFrame(dict(theta=z,weight=w)).to_csv(root/"GH61.csv",index=False)
def unpack(v):
 p={};i=0
 for k,lvs in levels.items():
  vals=list(v[i:i+len(lvs)-1]);i+=len(lvs)-1;p[k]=dict(zip(lvs,vals+[-sum(vals)]))
 p["tau"]=np.r_[v[i:i+2],-sum(v[i:i+2])];return p,v[i+2],np.exp(v[i+3])
def ll(v,mode):
 p,mu,variance=unpack(v)
 if mode=="GH61":nodes=mu+np.sqrt(variance)*z;weights=w
 else:nodes,weights=M.nodes_weights(mu,variance,61)
 eta=M._eta(contexts,p,["rater","facet1"]);lp=M._log_probs(nodes,eta,p["tau"]);logs=np.zeros((250,len(nodes)))
 for j in range(24):logs+=lp[j][:,y[:,j].astype(int)].T
 return float(logsumexp(logs+np.log(weights),axis=1).sum())
cfg=dict(levels=levels,point=v.tolist(),mean=mean,variance=var,old_GH_logLik=float(ref[(ref.kind=="model")&(ref.key=="loglik")].value.iloc[0]),N=250,Jcontexts=24,report=report)
(root/"POINT.json").write_text(json.dumps(cfg,indent=2))
records={}
for mode in("GH61","TAM_uniform61"):
 fun=lambda vv:ll(vv,mode);score=max(abs((fun(v+np.eye(10)[i]*1e-5)-fun(v-np.eye(10)[i]*1e-5))/(2e-5*250))for i in range(10))
 r=dict(score_per_person=float(score),logLik=fun(v),preflight=bool(score<=1e-5))
 if r["preflight"]:
  H1=hessian(fun,v,.01);H2=hessian(fun,v,.005);I=-(4*H2-H1)/3;e=np.linalg.eigvalsh(I);s=np.sqrt(abs(np.diag(I)));st=float(np.max(abs(H1-H2)/np.outer(s,s)))
  r.update(condition=float(e[-1]/e[0])if e[0]>0 else None,stability=st)
  r["preflight"]=bool(e[0]>0 and e[-1]/e[0]<=1e8 and st<=.001)
  if r["preflight"]:
   V=np.linalg.inv(I);Schur=I[:8,:8]-I[:8,8:]@np.linalg.solve(I[8:,8:],I[8:,:8]);r.update(covariance=V.tolist(),SE=np.sqrt(np.diag(V)).tolist(),Schur_gap=float(np.max(abs(V[:8,:8]-np.linalg.inv(Schur)))))
 records[mode]=r
(root/"Native_INFORMATION.json").write_text(json.dumps(records,indent=2))
# Complete canonical design: likelihood terms depending on responses only through total T.
def posterior(q):
 from scipy.special import roots_hermitenorm
 zz,ww=roots_hermitenorm(q);nodes=mean+np.sqrt(var)*zz;ww/=np.sqrt(2*np.pi);lp=M._log_probs(nodes,M._eta(contexts,parameters,["rater","facet1"]),parameters["tau"]);common=lp[:,:,0].sum(0)
 logs=np.arange(73)[:,None]*nodes+common+np.log(ww);post=np.exp(logs-logsumexp(logs,axis=1)[:,None]);m=post@nodes;sd=np.sqrt(post@(nodes*nodes)-m*m);return m,sd
p1=posterior(241);p2=posterior(481)
math=[]
for total in range(73):
 scores=np.minimum(3,np.maximum(0,total-3*np.arange(24)))
 c=contexts.copy();c["person"]="total%02d"%total;c["score"]=scores;math.append(c)
math=pd.concat(math,ignore_index=True);wl=M.wle(math,parameters,["rater","facet1"])
record=dict(total=list(range(73)),EAP=p2[0].tolist(),SD=p2[1].tolist(),quadrature=float(max(np.max(abs(p1[0]-p2[0])),np.max(abs(p1[1]-p2[1])))),WLE=wl.wle.tolist(),WLE_SE=wl.wle_se.tolist())
(root/"Native_TOTALS.json").write_text(json.dumps(record,indent=2))
(root/"NATIVE_TIMING.json").write_text(json.dumps(dict(CPU_seconds=time.process_time()-start,new_itemfits=0,MC=0)))
print("MASTER_MFRM_FIXED_NATIVE="+json.dumps(dict(information=records,posterior_quadrature=record["quadrature"],CPU_seconds=time.process_time()-start),default=lambda x:x.tolist()if hasattr(x,"tolist")else str(x)))
assert records["GH61"]["preflight"],"Original archived GH61 point information prerequisite failed; no R."
