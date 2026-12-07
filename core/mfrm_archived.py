"""Explicit reuse of the independently checked archived four-facet point; never TAM calibration."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from core import mfrm as M
ROOT=Path(__file__).resolve().parents[1]
def fingerprint():
 return tuple(hashlib.sha256(p.read_bytes()).hexdigest()for p in(Path(__file__),ROOT/"validation/global_output_closure/MASTER_MFRM_ARCHIVED_EVIDENCE.json",ROOT/"examples/mfrm/four_facet.csv"))
def archived_point(data, person="person_id",item="item_id",rater="rater_id",score="score",task="task_id",show_ids=False):
 """Only the exact public complete fixture; no automatic engine substitution."""
 d,report=M.prepare(data,person,item,rater,score,extra=(task,))
 reference=pd.read_csv(ROOT/"examples/mfrm/four_facet.csv")
 frozen,_=M.prepare(reference,"person_id","item_id","rater_id","score",extra=("task_id",))
 keys=["person","item","rater","facet1"]
 left=d.sort_values(keys).reset_index(drop=True);right=frozen.sort_values(keys).reset_index(drop=True)
 if not left.equals(right):raise ValueError("Archived point is available only for its exact complete public fixture; no new calibration implied.")
 proof=json.loads((ROOT/"validation/global_output_closure/MASTER_MFRM_ARCHIVED_EVIDENCE.json").read_text())["proof"]
 decision=proof["COMPARISON.json"]
 if not decision["information_passed"]or not decision["conditional_scores_passed"]:raise ValueError("Independent point gates absent")
 cfg=proof["POINT.json"];v=np.asarray(cfg["point"],float);V=np.asarray(proof["Native_INFORMATION.json"]["GH61"]["covariance"],float)
 if V.shape!=(10,10)or np.linalg.eigvalsh(V)[0]<=0:raise ValueError("Invalid full joint covariance")
 pars={};labels=[];rows=[];offset=0
 for f,levels in cfg["levels"].items():
  q=len(levels)-1;block=v[offset:offset+q];pars[f]=dict(zip(levels,np.r_[block,-block.sum()]))
  for j,lv in enumerate(levels):
   a=np.zeros(10)
   if j<q:a[offset+j]=1
   else:a[offset:offset+q]=-1
   rows.append(dict(facet=f,level=lv,estimate=pars[f][lv],curvature_SD=float(np.sqrt(a@V@a))))
  labels.extend(f+":"+str(lv)for lv in levels[:-1]);offset+=q
 tau=np.r_[v[offset:offset+2],-v[offset:offset+2].sum()];pars["tau"]=tau
 for j,t in enumerate(tau):
  a=np.zeros(10)
  if j<2:a[offset+j]=1
  else:a[offset:offset+2]=-1
  rows.append(dict(facet="step",level=str(j+1),estimate=t,curvature_SD=float(np.sqrt(a@V@a))))
 labels+=["step:1","step:2","latent_mean","log_latent_variance"]
 totals=d.groupby("person",sort=False).score.sum().astype(int)
 contexts=d[["item","rater","facet1"]].drop_duplicates().sort_values(["item","rater","facet1"]).reset_index(drop=True)
 from scipy.special import roots_hermitenorm,logsumexp
 z,w=roots_hermitenorm(481);nodes=cfg["mean"]+np.sqrt(cfg["variance"])*z
 common=M._log_probs(nodes,M._eta(contexts,pars,["rater","facet1"]),tau)[:,:,0].sum(0)
 with np.errstate(divide="ignore"):logweights=np.log(w/np.sqrt(2*np.pi))
 logs=np.arange(73)[:,None]*nodes+common+logweights;post=np.exp(logs-logsumexp(logs,axis=1)[:,None])
 mu=post@nodes;sd=np.sqrt(post@(nodes*nodes)-mu*mu)
 mathematical=[]
 for total in range(73):
  c=contexts.copy();c["person"]="total%02d"%total;c["score"]=np.minimum(3,np.maximum(0,total-3*np.arange(24)));mathematical.append(c)
 warm=M.wle(pd.concat(mathematical,ignore_index=True),pars,["rater","facet1"])
 grid=dict(EAP=mu,SD=sd,WLE=warm.wle.to_numpy(),WLE_SE=warm.wle_se.to_numpy());people=pd.DataFrame({"total":totals})
 for name,key in (("EAP","EAP"),("posterior_SD","SD"),("WLE","WLE"),("WLE_expected_Fisher_SE","WLE_SE")):
  people[name]=np.asarray(grid[key],float)[totals.to_numpy()]
 if not show_ids:people.index=["Kişi_%04d"%(i+1)for i in range(len(people))]
 people.index.name="person"
 info=proof["R_INFORMATION.json"]
 contexts=d[["item","rater","facet1"]].drop_duplicates().sort_values(["item","rater","facet1"]).reset_index(drop=True)
 z,w=np.polynomial.hermite.hermgauss(61);nodes=cfg["mean"]+np.sqrt(2*cfg["variance"])*z
 probabilities=np.exp(M._log_probs(nodes,M._eta(contexts,pars,["rater","facet1"]),tau))
 if not np.isfinite(probabilities).all()or np.max(abs(probabilities.sum(axis=2)-1))>1e-12:raise ValueError("Probability validity gate")
 probrows=[dict(item=contexts.item.iloc[j],rater=contexts.rater.iloc[j],task=contexts.facet1.iloc[j],theta=nodes[k],category=c,probability=probabilities[j,k,c])for j in range(24)for k in range(61)for c in range(4)]
 tables={"Parameters":pd.DataFrame(rows),"Joint_covariance":pd.DataFrame(V,index=labels,columns=labels),"Persons":people.reset_index(),
  "Model":pd.DataFrame([{"logLik":cfg["old_GH_logLik"],"latent_mean":cfg["mean"],"latent_variance":cfg["variance"],"N":250,"converged_archived":True,"new_item_fits":0}]),
  "Category_probabilities":pd.DataFrame(probrows),
  "Scope":pd.DataFrame([{"status":"LIMITED numerical / exact archived point","CI":"WITHHELD","sampling_coverage":"WITHHELD","TAM_compatibility":"WITHHELD","interaction":"WITHHELD"}])}
 return dict(tables=tables,metadata=dict(status="LIMITED numerical",profile="archived_mfrmr_four_facet_complete",new_item_fits=0,source_sha256=hashlib.sha256(reference.to_csv(index=False).encode()).hexdigest(),evidence="MASTER_MFRM_ARCHIVED_EVIDENCE.json",
  notes=["Yalnız bu örneğin önceden kestirilmiş parametre noktasıdır; yeni veri kalibrasyonu değildir.","SH ve kovaryans sayısal doğrulamadır; güven aralığı, kapsama veya etkileşim sertifikası değildir.","TAM dört yüzeyli uyumluluğu doğrulanmadı; varsayılan kestirici değiştirilmedi."]))
