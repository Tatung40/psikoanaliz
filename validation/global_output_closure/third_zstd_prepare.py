"""New no-fit conditional statistic reference; archived calibs/person measures reused."""
import hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd
from core import mfrm as M
from core.mfrm_residual_standardization import statistics
OUT=Path("validation-output/master/third_zstd");OUT.mkdir(parents=True,exist_ok=True)
def write(name,d):(OUT/name).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
def run():
 start=time.process_time();groups=[];native={};hashes={};fixture_summary={}
 for case in("balanced_3facet","interaction_bias"):
  base=Path("validation/mfrm/tam_output")/case
  for p in [Path("examples/mfrm")/(case+".csv"),base/"parameters.csv",base/"persons.csv",base/"summary.csv"]:
   hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
  raw=pd.read_csv(Path("examples/mfrm")/(case+".csv"));d,report=M.prepare(raw,"person_id","item_id","rater_id","score")
  params=M.unpack(pd.read_csv(base/"parameters.csv"),["rater"]);persons=pd.read_csv(base/"persons.csv",dtype={"person":str}).set_index("person")
  theta=persons.eap
  assert set(d.person)==set(theta.index)
  fixture_summary[case]=dict(calibration_reused=True,new_itemfits=0,person_scores_reused=True,connected=report["connected"]if"connected"in report else True)
  consume(case,d,params,theta,groups,native)
 for missing in(False,True):
  case="unseen_missing"if missing else"unseen_complete";N=24
  rows=[dict(person="s"+str(n),item="i"+str(i),rater="r"+str(r),score=(n+2*i+r)%4)for n in range(N)for i in range(3)for r in range(2)if not missing or(n+i+2*r)%5!=0]
  d=pd.DataFrame(rows);params={"item":{"i0":-.4,"i1":.1,"i2":.3},"rater":{"r0":-.25,"r1":.25},"tau":np.array([-.8,.1,.7])}
  theta=pd.Series(np.linspace(-2,2,N),index=["s"+str(n)for n in range(N)])
  consume(case,d,params,theta,groups,native);fixture_summary[case]=dict(mathematical_fixture=True,new_itemfits=0,person_scores_estimated=False)
 # Additional deterministic arithmetic stress; not Monte Carlo or coverage data.
 for q,tau in enumerate(([-.8,.1,.7],[-1.2,.3,.9])):
  for endpoint in(3,6,12):
   t=np.linspace(-endpoint,endpoint,97);y=(np.arange(len(t))%4).astype(float)
   name="stress_%d_%d"%(q,endpoint);z=statistics(t,y,tau)
   groups.append(dict(id=name,theta=t.tolist(),score=y.tolist(),tau=list(tau)));native[name]=z
 write("INPUTS.json",dict(groups=groups,source_hashes=hashes,scope="Fixed supplied person measures; pooled response residuals, no inference",fixtures=fixture_summary))
 write("NATIVE_RAW.json",dict(groups=native,new_item_calibrations=0,new_person_scores=0,MC=0,CPU_seconds=time.process_time()-start))
 print("THIRD_ZSTD_NATIVE="+json.dumps(dict(groups=len(groups),CPU_seconds=time.process_time()-start,new_fits=0)),flush=True)
def consume(case,d,params,theta,groups,native):
 adjusted=d.person.map(theta).to_numpy(float)+M._eta(d,params,["rater"])
 original=M.residual_fit(d,params,["rater"],theta).set_index(["facet","level"])
 for facet in("item","rater"):
  for level,indices in d.groupby(facet,sort=True).indices.items():
   z=statistics(adjusted[indices],d.score.to_numpy(float)[indices],params["tau"]);row=original.loc[(facet,level)]
   assert abs(z["infit"]-row.infit)<=1e-10 and abs(z["outfit"]-row.outfit)<=1e-10
   name=case+"|"+facet+"|"+str(level)
   groups.append(dict(id=name,theta=adjusted[indices].tolist(),score=d.score.to_numpy(float)[indices].tolist(),tau=params["tau"].tolist()))
   native[name]=z
if __name__=="__main__":run()
